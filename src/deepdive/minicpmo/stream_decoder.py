"""MLX incremental KV-cache stream decoder with unit-level RoPE sliding-window eviction.

Ports OpenBMB MiniCPM-o 4.5's StreamDecoder & RoPE-realigned KV eviction onto
Apple Silicon MLX, operating directly on mlx-vlm's Qwen3VL LanguageModel and KVCache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import mlx.core as mx
import numpy as np
from mlx_vlm.models.cache import KVCache


@dataclass
class DuplexWindowConfig:
    """KV-cache sliding-window eviction policy for long-running duplex streams."""

    sliding_window_mode: Literal["off", "basic"] = "basic"
    basic_window_high_tokens: int = 8000
    basic_window_low_tokens: int = 6000
    max_units: int = 24


@dataclass
class UnitRecord:
    """Tracks one <unit>...</unit> (or incremental turn) span inside the KV cache."""

    unit_id: int
    length: int
    unit_type: str
    is_listen: bool = False
    generated_tokens: list[int] = field(default_factory=list)
    generated_text: str = ""


def _rotate_half(x: mx.array) -> mx.array:
    """Half-split rotary pairing used by Qwen3 / MiniCPM-o 4.5 (traditional=False)."""
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _rotary_cos_sin(
    head_dim: int,
    positions: mx.array,
    rope_theta: float,
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Compute half-split RoPE cos/sin with shape [1, 1, seq_len, head_dim]."""
    inv_freq = 1.0 / (
        mx.array(rope_theta, dtype=mx.float32)
        ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim))
    )
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    emb = mx.concatenate([angles, angles], axis=-1)
    cos = mx.cos(emb).astype(dtype)[None, None, :, :]
    sin = mx.sin(emb).astype(dtype)[None, None, :, :]
    return cos, sin


def realign_rotary_suffix_mlx(
    suffix_keys: mx.array,
    old_positions: mx.array,
    new_positions: mx.array,
    rope_theta: float = 1_000_000.0,
) -> mx.array:
    """Re-rotate cached keys from old_positions to new_positions via delta angle.

    Because RoPE is a 2D rotation group R(pos), R(new) @ R(old)^(-1) = R(new - old).
    Computing the single delta rotation in float32 preserves precision and halves ops
    relative to separate inverse + forward passes.
    """
    if suffix_keys.size == 0 or suffix_keys.shape[-2] == 0:
        return suffix_keys

    head_dim = int(suffix_keys.shape[-1])
    orig_dtype = suffix_keys.dtype
    delta_pos = (new_positions.astype(mx.float32) - old_positions.astype(mx.float32))
    cos_d, sin_d = _rotary_cos_sin(head_dim, delta_pos, rope_theta, mx.float32)
    k_f32 = suffix_keys.astype(mx.float32)
    rotated = k_f32 * cos_d + _rotate_half(k_f32) * sin_d
    return rotated.astype(orig_dtype)


def drop_tokens_from_kv_cache_mlx(
    cache: list[KVCache],
    length: int,
    preserve: int,
    rope_theta: float = 1_000_000.0,
) -> bool:
    """Evict tokens in [preserve, preserve + length) across all layers and realign RoPE.

    Modifies each KVCache in place so physical length and offset stay compact:
    [0 : preserve] || R(-length)(keys[preserve + length : total_len]).
    """
    if not cache or length <= 0:
        return False

    total_len = int(cache[0].offset)
    if total_len <= 0:
        return False

    preserve = max(0, min(preserve, total_len))
    available = total_len - preserve
    if available < length:
        return False

    suffix_len = total_len - preserve - length
    keep_len = total_len - length

    old_positions: Optional[mx.array] = None
    new_positions: Optional[mx.array] = None
    if suffix_len > 0:
        old_positions = mx.arange(preserve + length, preserve + length + suffix_len, dtype=mx.int32)
        new_positions = mx.arange(preserve, preserve + suffix_len, dtype=mx.int32)

    to_eval: list[mx.array] = []
    for layer_cache in cache:
        if layer_cache.keys is None or layer_cache.values is None:
            continue
        k = layer_cache.keys[..., :total_len, :]
        v = layer_cache.values[..., :total_len, :]

        prefix_k = k[..., :preserve, :]
        prefix_v = v[..., :preserve, :]

        if suffix_len > 0 and old_positions is not None and new_positions is not None:
            suffix_k = realign_rotary_suffix_mlx(
                k[..., preserve + length : total_len, :],
                old_positions,
                new_positions,
                rope_theta=rope_theta,
            )
            suffix_v = v[..., preserve + length : total_len, :]
            new_k = mx.concatenate([prefix_k, suffix_k], axis=-2)
            new_v = mx.concatenate([prefix_v, suffix_v], axis=-2)
        else:
            new_k = prefix_k
            new_v = prefix_v

        layer_cache.keys = new_k
        layer_cache.values = new_v
        layer_cache.offset = keep_len
        to_eval.append(new_k)
        to_eval.append(new_v)

    if to_eval:
        mx.eval(*to_eval)
    return True


class MLXStreamDecoder:
    """Embedding-level incremental LLM decoder with persistent KVCache and RoPE eviction."""

    def __init__(
        self,
        language_model: Any,
        tokenizer: Any,
        *,
        window_config: Optional[DuplexWindowConfig] = None,
        forbidden_token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.llm = language_model
        self.tokenizer = tokenizer
        self.window_config = window_config or DuplexWindowConfig()

        self.listen_id = self._resolve_token_id("<|listen|>")
        self.speak_id = self._resolve_token_id("<|speak|>")
        self.chunk_eos_id = self._resolve_token_id("<|chunk_eos|>")
        self.chunk_tts_eos_id = self._resolve_token_id("<|chunk_tts_eos|>")
        self.turn_eos_id = self._resolve_token_id("<|turn_eos|>")
        self.tts_bos_id = self._resolve_token_id("<|tts_bos|>")
        self.tts_pad_id = self._resolve_token_id("<|tts_pad|>")

        base_forbidden: list[int] = []
        if self.tts_pad_id is not None:
            base_forbidden.append(self.tts_pad_id)
        if forbidden_token_ids:
            base_forbidden.extend(int(t) for t in forbidden_token_ids if t is not None and t >= 0)
        self.forbidden_token_ids: list[int] = sorted(set(base_forbidden))

        self.cache: list[KVCache] = []
        self.unit_history: list[UnitRecord] = []
        self.generated_tokens: list[int] = []
        self._turn_generated_tokens: list[int] = []
        self._system_preserve_length: int = 0
        self._pending_unit_id: Optional[int] = None
        self._pending_unit_start_len: int = 0
        self._next_unit_id: int = 0

        # Telemetry
        self.sliding_event_count: int = 0
        self.total_dropped_tokens: int = 0
        self.total_dropped_units: int = 0

        self.reset()

    def _resolve_token_id(self, token: str) -> Optional[int]:
        if self.tokenizer is None:
            return None
        tid = self.tokenizer.convert_tokens_to_ids(token)
        if tid is None or int(tid) < 0:
            return None
        return int(tid)

    @property
    def rope_theta(self) -> float:
        args = getattr(self.llm, "args", None)
        return float(getattr(args, "rope_theta", 1_000_000.0))

    @property
    def num_layers(self) -> int:
        return len(self.llm.model.layers)

    @property
    def hidden_dtype(self) -> mx.Dtype:
        # Derive float activation dtype from layer norm (safe even when embed_tokens is 4-bit quantized)
        norm = getattr(self.llm.model, "norm", None)
        if norm is not None and hasattr(norm, "weight"):
            return norm.weight.dtype
        return mx.bfloat16

    def reset(self) -> None:
        self.cache = [KVCache() for _ in range(self.num_layers)]
        self.unit_history.clear()
        self.generated_tokens.clear()
        self._turn_generated_tokens.clear()
        self._system_preserve_length = 0
        self._pending_unit_id = None
        self._pending_unit_start_len = 0
        self._next_unit_id = 0
        self.sliding_event_count = 0
        self.total_dropped_tokens = 0
        self.total_dropped_units = 0

    def reset_turn_tokens(self) -> None:
        """Reset per-turn repetition-penalty window so JSON schema keys aren't penalized across steps."""
        self._turn_generated_tokens.clear()

    def record_generated_token(self, token_id: int) -> None:
        self.generated_tokens.append(token_id)
        self._turn_generated_tokens.append(token_id)

    def get_cache_length(self) -> int:
        if not self.cache:
            return 0
        return int(self.cache[0].offset)

    def register_system_prompt(self) -> int:
        """Lock [0, current_cache_len) so sliding-window eviction never drops system prompt."""
        self._system_preserve_length = self.get_cache_length()
        return self._system_preserve_length

    def register_unit_start(self) -> int:
        self._pending_unit_id = self._next_unit_id
        self._pending_unit_start_len = self.get_cache_length()
        return self._pending_unit_id

    def register_unit_end(
        self,
        unit_type: str,
        *,
        is_listen: bool = False,
        generated_tokens: Optional[list[int]] = None,
        generated_text: str = "",
    ) -> Optional[UnitRecord]:
        if self._pending_unit_id is None:
            return None
        end_len = self.get_cache_length()
        unit_len = max(0, end_len - self._pending_unit_start_len)
        rec: Optional[UnitRecord] = None
        if unit_len > 0:
            rec = UnitRecord(
                unit_id=self._pending_unit_id,
                length=unit_len,
                unit_type=unit_type,
                is_listen=is_listen,
                generated_tokens=list(generated_tokens or []),
                generated_text=generated_text,
            )
            self.unit_history.append(rec)
        self._pending_unit_id = None
        self._pending_unit_start_len = 0
        self._next_unit_id += 1
        return rec

    def enforce_window(self) -> int:
        """Drop oldest units when cache exceeds high-water mark or max_units.

        Returns number of dropped units.
        """
        cfg = self.window_config
        if cfg.sliding_window_mode == "off":
            return 0

        cache_len = self.get_cache_length()
        over_tokens = cache_len > cfg.basic_window_high_tokens
        over_units = cfg.max_units > 0 and len(self.unit_history) > cfg.max_units
        if not over_tokens and not over_units:
            return 0

        dropped_units = 0
        dropped_tokens = 0
        while self.unit_history:
            still_over_tokens = cache_len > cfg.basic_window_low_tokens if over_tokens else False
            still_over_units = cfg.max_units > 0 and len(self.unit_history) > cfg.max_units
            if not still_over_tokens and not still_over_units:
                break
            # Always keep at least the latest unit so current context stays intact
            if len(self.unit_history) <= 1:
                break
            oldest = self.unit_history[0]
            ok = drop_tokens_from_kv_cache_mlx(
                self.cache,
                length=oldest.length,
                preserve=self._system_preserve_length,
                rope_theta=self.rope_theta,
            )
            if not ok:
                break
            self.unit_history.pop(0)
            dropped_units += 1
            dropped_tokens += oldest.length
            cache_len = self.get_cache_length()

        if dropped_units > 0:
            self.sliding_event_count += 1
            self.total_dropped_units += dropped_units
            self.total_dropped_tokens += dropped_tokens
        return dropped_units

    def embed_tokens(self, token_ids: Sequence[int] | int) -> mx.array:
        """Look up token embeddings as [L, H] in model activation dtype."""
        if isinstance(token_ids, int):
            arr = mx.array([token_ids], dtype=mx.int32)
        else:
            if len(token_ids) == 0:
                hidden = int(self.llm.args.hidden_size)
                return mx.zeros((0, hidden), dtype=self.hidden_dtype)
            arr = mx.array(list(token_ids), dtype=mx.int32)
        embeds = self.llm.model.embed_tokens(arr)
        return embeds.astype(self.hidden_dtype)

    def feed(
        self,
        embeds: mx.array,
        *,
        return_logits: bool = False,
    ) -> tuple[Optional[mx.array], Optional[mx.array]]:
        """Incrementally prefill an embedding sequence into the persistent KVCache.

        Args:
            embeds: Shape [L, H] or [1, L, H].
            return_logits: When True, projects only the final hidden state through lm_head.

        Returns:
            (logits [1, vocab] or None, last_hidden [1, 1, H] or None)
        """
        if embeds.ndim == 2:
            embeds_3d = embeds[None, :, :]
        elif embeds.ndim == 3:
            embeds_3d = embeds
        else:
            raise ValueError(f"Expected embeds with 2 or 3 dims, got {embeds.shape}")

        seq_len = int(embeds_3d.shape[1])
        if seq_len == 0:
            return None, None

        embeds_3d = embeds_3d.astype(self.hidden_dtype)
        past_len = self.get_cache_length()

        # 1D contiguous RoPE positions broadcast to Qwen3VL mRoPE shape (3, 1, L).
        # Identical across all 3 axes => reduces identically to standard 1D RoPE.
        pos_1d = mx.arange(past_len, past_len + seq_len, dtype=mx.int32)
        position_ids = mx.broadcast_to(pos_1d[None, None, :], (3, 1, seq_len))
        dummy_inputs = mx.zeros((1, seq_len), dtype=mx.int32)

        hidden = self.llm.model(
            dummy_inputs,
            inputs_embeds=embeds_3d,
            mask=None,
            cache=self.cache,
            position_ids=position_ids,
        )

        if not return_logits:
            # Materialize KV cache updates so MLX compute graph stays shallow.
            mx.eval(hidden, *[c.keys for c in self.cache if c.keys is not None])
            return None, None

        last_hidden = hidden[:, -1:, :]
        if getattr(self.llm.args, "tie_word_embeddings", False):
            logits_3d = self.llm.model.embed_tokens.as_linear(last_hidden)
        else:
            logits_3d = self.llm.lm_head(last_hidden)
        logits = logits_3d[:, -1, :]
        mx.eval(logits, last_hidden)
        return logits, last_hidden

    def feed_token_ids(
        self,
        token_ids: Sequence[int] | int,
        *,
        return_logits: bool = False,
    ) -> tuple[Optional[mx.array], Optional[mx.array]]:
        return self.feed(self.embed_tokens(token_ids), return_logits=return_logits)

    def sample_next_token(
        self,
        logits: mx.array,
        *,
        mode: Literal["greedy", "sampling"] = "greedy",
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        repetition_window: int = 256,
        listen_prob_scale: float = 1.0,
        listen_top_k: Optional[int] = None,
        allow_chunk_eos_early: bool = False,
        extra_forbidden_ids: Optional[Sequence[int]] = None,
    ) -> int:
        """Sample next token ID from [1, vocab] logits with MiniCPM-o duplex semantics."""
        logits_np = np.array(logits[0].astype(mx.float32), copy=True)

        # Native duplex: check natural chunk_eos before forbidding it for body text
        if allow_chunk_eos_early and self.chunk_eos_id is not None:
            if mode == "greedy" or temperature <= 0.0:
                raw_pick = int(np.argmax(logits_np))
            else:
                shifted = logits_np - np.max(logits_np)
                probs = np.exp(shifted)
                probs /= np.sum(probs)
                raw_pick = int(np.random.choice(len(probs), p=probs))
            if raw_pick == self.chunk_eos_id:
                return self.chunk_eos_id

        # Apply forbidden token mask
        for tid in self.forbidden_token_ids:
            if 0 <= tid < logits_np.shape[0]:
                logits_np[tid] = -np.inf
        if allow_chunk_eos_early and self.chunk_eos_id is not None:
            logits_np[self.chunk_eos_id] = -np.inf
        if extra_forbidden_ids:
            for tid in extra_forbidden_ids:
                if 0 <= tid < logits_np.shape[0]:
                    logits_np[tid] = -np.inf

        # Apply repetition penalty over current turn's generated tokens (avoid cross-turn JSON key suppression)
        rep_source = self._turn_generated_tokens
        if repetition_penalty != 1.0 and rep_source:
            recent = set(rep_source[-repetition_window:])
            for tid in recent:
                if 0 <= tid < logits_np.shape[0] and np.isfinite(logits_np[tid]):
                    if logits_np[tid] > 0:
                        logits_np[tid] /= repetition_penalty
                    else:
                        logits_np[tid] *= repetition_penalty

        # Optional listen-token bias for tuning silence vs action sensitivity
        if self.listen_id is not None and 0 <= self.listen_id < logits_np.shape[0]:
            if listen_prob_scale != 1.0 and np.isfinite(logits_np[self.listen_id]):
                # Shift in log-probability space: log(scale * p) = logit + log(scale)
                logits_np[self.listen_id] += float(np.log(max(listen_prob_scale, 1e-6)))
            if listen_top_k is not None:
                listen_rank = int(np.sum(logits_np > logits_np[self.listen_id]))
                if listen_rank < listen_top_k:
                    return self.listen_id

        if mode == "greedy" or temperature <= 0.0:
            next_id = int(np.argmax(logits_np))
        else:
            scaled = logits_np / max(temperature, 1e-5)
            if top_k > 0 and top_k < scaled.shape[0]:
                top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                mask = np.ones_like(scaled, dtype=bool)
                mask[top_idx] = False
                scaled[mask] = -np.inf
            finite_max = float(np.max(scaled))
            probs = np.exp(scaled - finite_max)
            probs = np.where(np.isfinite(probs), probs, 0.0)
            total = float(np.sum(probs))
            if total <= 0.0:
                next_id = int(np.argmax(logits_np))
            else:
                probs /= total
                if 0.0 < top_p < 1.0:
                    order = np.argsort(probs)[::-1]
                    sorted_probs = probs[order]
                    cumsum = np.cumsum(sorted_probs)
                    cutoff = int(np.searchsorted(cumsum, top_p)) + 1
                    keep = order[: max(1, cutoff)]
                    p_keep = probs[keep]
                    p_keep /= np.sum(p_keep)
                    next_id = int(np.random.choice(keep, p=p_keep))
                else:
                    next_id = int(np.random.choice(len(probs), p=probs))

        return next_id

    def listen_vs_speak_probs(self, logits: mx.array) -> tuple[float, float]:
        """Return softmax probabilities (p_listen, p_speak) from [1, vocab] logits."""
        logits_f32 = logits[0].astype(mx.float32)
        shifted = logits_f32 - mx.max(logits_f32)
        exp_l = mx.exp(shifted)
        denom = float(mx.sum(exp_l).item())
        if denom <= 0.0:
            return 0.0, 0.0
        p_listen = (
            float(exp_l[self.listen_id].item()) / denom
            if self.listen_id is not None
            else 0.0
        )
        p_speak = (
            float(exp_l[self.speak_id].item()) / denom
            if self.speak_id is not None
            else 0.0
        )
        return p_listen, p_speak
