"""FlashCUA-style Incremental Multimodal KV Cache + Background Small-Image Downscaling + Idle AOT Shrink/Prime.

Implements the four Apple Silicon MLX runtime optimizations learned from FlashCUA:
1. True incremental multimodal KV cache append (constant ~200ms prefill per frame on Qwen4-35B-A3B)
   with exact 3D MRoPE position_ids & rope_deltas tracking so multi-turn coordinates never drift.
2. Token-by-token streaming decode directly into RILReader so actions & typed text stream out
   before generation even completes, with `<tool_call>` token banning.
3. Non-blocking background downscaling of historical screenshots (`small_size`) while GPU runs.
4. Ahead-of-time (AOT) history compaction (`shrink_ahead` / `prepare_compacted_cache`) and
   idle-frame prefill (`prime_frame`) during inter-turn gaps to avoid compaction stutter.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Optional

import mlx.core as mx
from mlx_vlm import VisionFeatureCache, stream_generate
from mlx_vlm.models import cache as cache_mod
from mlx_vlm.utils import prepare_inputs
from PIL import Image

from ..vlm import MLX_GPU_LOCK, LocalVLMEngine, _resize_for_vlm
from .profiles import CoordMode, ModelProfile, ReasoningEffort, get_profile
from .ril import RILReader, normalize_ril_program


@dataclass
class HistoryTurn:
    """One recorded screenshot + user text/timing + normalized assistant reply."""

    frame_id: int
    full_image: Image.Image
    small_image: Optional[Image.Image]
    user_text: str
    command_text: str
    thought: str = ""
    shrink_future: Optional[concurrent.futures.Future[Image.Image]] = None

    def resolve_small(self) -> Image.Image:
        if self.small_image is not None:
            return self.small_image
        if self.shrink_future is not None:
            self.small_image = self.shrink_future.result()
            self.shrink_future = None
            return self.small_image
        return self.full_image


@dataclass
class StreamDelta:
    """Incremental streaming event yielded while the model decodes a single turn."""

    raw_chunk: str = ""
    normalized_so_far: str = ""
    steps: list[tuple[Any, ...]] = field(default_factory=list)
    finished: bool = False
    prompt_tokens: int = 0
    generated_tokens: int = 0
    vision_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    ttft_ms: float = 0.0
    used_incremental_kv: bool = False
    thought: str = ""


@dataclass
class _PreparedCache:
    """Ahead-of-time rebuilt KV cache covering turns[cut : upto] with small/collapsed history."""

    key: tuple[int, int, int]  # (cut, full_from, upto)
    kv_cache: list[Any]
    next_pos: int
    total_tokens: int
    build_ms: float


class FlashCUASessionEngine:
    """Stateful multi-turn FlashCUA streaming session over a persistent LocalVLMEngine."""

    def __init__(
        self,
        vlm: LocalVLMEngine,
        *,
        max_width: int = 800,
        effort: ReasoningEffort | None = None,
        coord_override: CoordMode | None = None,
        full_keep: int = 14,
        keep_images: int = 24,
        one_event_per_turn: bool = True,
        enable_incremental_kv: bool = True,
        enable_aot_shrink: bool = True,
    ) -> None:
        self.vlm = vlm
        self.vlm.ensure_loaded()
        self.profile: ModelProfile = get_profile(vlm.family, coord_override=coord_override)
        self.effort: ReasoningEffort = effort or self.profile.default_effort
        self.max_width = max_width
        self.full_keep = max(2, full_keep)
        self.keep_images = max(self.full_keep + 2, keep_images)
        self.one_event_per_turn = one_event_per_turn
        self.enable_incremental_kv = (
            enable_incremental_kv
            and self.profile.supports_incremental_mrope
            and self.vlm._draft_model is None  # speculative path uses stream_generate
        )
        self.enable_aot_shrink = enable_aot_shrink and self.enable_incremental_kv

        self._lock = MLX_GPU_LOCK
        self._shrink_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="ril-shrink")
        self._vision_cache = VisionFeatureCache()

        # Conversation & KV state
        self._frame_size: tuple[int, int] = (max_width, int(round(max_width * 800 / 1280)))
        self._system_prompt: str = ""
        self._turns: list[HistoryTurn] = []
        self._cut: int = 0
        self._full_from: int = 0

        # Active incremental KV state (tracks exact history up to len(self._turns))
        self._kv_cache: Optional[list[Any]] = None
        self._next_pos: int = 0
        self._kv_tokens: int = 0
        self._kv_synced_turns: int = 0

        # Ahead-of-time compacted cache prepared in idle gaps
        self._prepared: Optional[_PreparedCache] = None
        self._primed_frame_id: int = -1
        self._primed_kv: Optional[tuple[int, list[Any], int, int]] = None  # (frame_id, kv, next_pos, kv_tokens)

        # Idle-gap telemetry (FlashCUA `gaps` / `prime_ms` adaptive AOT scheduling)
        self.inter_turn_gaps_ms: list[float] = []
        self.aot_build_ms_ema: float = 180.0
        self.aot_swaps: int = 0
        self.aot_prepares: int = 0
        self.prime_hits: int = 0
        self._last_turn_end_ts: float = 0.0

        # Special tokens & logit bias
        self._eos_ids: set[int] = set()
        self._banned_ids: set[int] = set()
        self._image_placeholder: Optional[str] = None
        self._init_tokens()

    def close(self) -> None:
        self._shrink_pool.shutdown(wait=False)

    def _init_tokens(self) -> None:
        tok = self.vlm.tokenizer
        if tok is None:
            return
        eos = getattr(tok, "eos_token_id", None)
        if isinstance(eos, int):
            self._eos_ids.add(eos)
        elif isinstance(eos, (list, tuple, set)):
            self._eos_ids.update(int(x) for x in eos if x is not None)

        eot_str = self.profile.end_of_turn_token()
        eot_id = tok.convert_tokens_to_ids(eot_str)
        if isinstance(eot_id, int) and eot_id >= 0:
            self._eos_ids.add(eot_id)

        if self.profile.family == "inkling":
            end_msg = tok.convert_tokens_to_ids("<|end_message|>")
            if isinstance(end_msg, int) and end_msg >= 0:
                self._eos_ids.add(end_msg)

        if self.profile.ban_tool_call:
            for tok_str in ("<tool_call>", "</tool_call>"):
                ids = tok.encode(tok_str, add_special_tokens=False)
                if len(ids) == 1:
                    self._banned_ids.add(int(ids[0]))

        # Detect model's exact image placeholder for Glimmer / MiniCPM-V
        if self.profile.family == "glimmer":
            self._image_placeholder = "<|patch|>"
        elif self.profile.family == "minicpmv4_7":
            self._image_placeholder = "(<image>./</image>)"

    @property
    def coord_units(self) -> tuple[int, int]:
        return self.profile.coord_units(*self._frame_size)

    @property
    def kv_tokens(self) -> int:
        return self._kv_tokens

    def reset(self, frame_w: int, frame_h: int) -> None:
        """Reset conversation history and KV caches for a new session or viewport size."""
        with self._lock:
            self._frame_size = (frame_w, frame_h)
            self._system_prompt = self.profile.build_system_prompt(frame_w, frame_h, self.effort)
            self._turns.clear()
            self._cut = 0
            self._full_from = 0
            self._kv_cache = None
            self._next_pos = 0
            self._kv_tokens = 0
            self._kv_synced_turns = 0
            self._prepared = None
            self._primed_frame_id = -1
            self._primed_kv = None
            self.inter_turn_gaps_ms.clear()
            self._last_turn_end_ts = 0.0
            mx.clear_cache()

    def _schedule_shrink(self, img: Image.Image) -> concurrent.futures.Future[Image.Image]:
        sw, sh = self.profile.small_size
        return self._shrink_pool.submit(
            lambda im=img, size=(sw, sh): im.resize(size, Image.Resampling.BILINEAR)
        )

    def _build_full_prompt_and_images(
        self,
        *,
        upto: int,
        cut: int,
        full_from: int,
        new_image: Optional[Image.Image] = None,
        new_user_text: str = "",
        include_assistant_prefix: bool = True,
    ) -> tuple[str, list[Image.Image]]:
        parts: list[str] = [
            self.profile.format_system_prefix(self._system_prompt, self.effort, self.vlm.tokenizer)
        ]
        images: list[Image.Image] = []

        for idx in range(upto):
            t = self._turns[idx]
            collapsed = idx < cut
            if not collapsed:
                im = t.full_image if idx >= full_from else t.resolve_small()
                images.append(im)
            parts.append(
                self.profile.format_user_turn(
                    has_image=True,
                    collapsed=collapsed,
                    text=t.user_text,
                    is_first_turn=(idx == 0),
                    image_placeholder=self._image_placeholder,
                )
            )
            parts.append(
                self.profile.format_assistant_history_turn(
                    command_text=t.command_text,
                    thought=t.thought,
                    effort=self.effort,
                )
            )

        if new_image is not None or new_user_text:
            if new_image is not None:
                images.append(new_image)
            parts.append(
                self.profile.format_user_turn(
                    has_image=(new_image is not None),
                    collapsed=False,
                    text=new_user_text,
                    is_first_turn=(upto == 0),
                    image_placeholder=self._image_placeholder,
                )
            )
        if include_assistant_prefix:
            parts.append(self.profile.format_assistant_prefix(self.effort))
        return "".join(parts), images

    def _fa_idx(self) -> int:
        lm = self.vlm._model.language_model
        inner = getattr(lm, "model", lm)
        return int(getattr(inner, "fa_idx", 0))

    def _prefill_chunk_mrope(
        self,
        prompt_str: str,
        images: list[Image.Image],
        kv_cache: list[Any],
        next_pos: int,
    ) -> tuple[mx.array, int, int, float, float]:
        """Run vision encoding + MRoPE-aligned KV prefill for a prompt chunk.

        Returns ``(last_logits, new_next_pos, num_tokens, vision_ms, prefill_ms)``.
        """
        model = self.vlm._model
        lm = model.language_model
        fa_idx = self._fa_idx()

        t_vis0 = time.perf_counter()
        inputs = prepare_inputs(
            self.vlm._processor,
            images=images if images else None,
            prompts=prompt_str,
        )
        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        mask = inputs.get("attention_mask")
        extra = {
            k: v
            for k, v in inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        emb = model.get_input_embeddings(input_ids, pixel_values, **extra)
        mx.eval(emb.inputs_embeds)
        vis_ms = (time.perf_counter() - t_vis0) * 1000.0

        t_pre0 = time.perf_counter()
        L = int(input_ids.shape[1])
        prev_off = int(kv_cache[fa_idx].offset)
        pos_ids = getattr(emb, "position_ids", None)
        if pos_ids is not None:
            shifted_pos = pos_ids + next_pos
            max_pos = int(mx.max(shifted_pos).item())
            new_next_pos = max_pos + 1
            lm._position_ids = shifted_pos
            lm._rope_deltas = mx.array([[new_next_pos - (prev_off + L)]], dtype=mx.int64)
            out = lm(
                input_ids,
                inputs_embeds=emb.inputs_embeds,
                mask=mask,
                cache=kv_cache,
                position_ids=shifted_pos,
            )
        else:
            new_next_pos = next_pos + L
            out = lm(
                input_ids,
                inputs_embeds=emb.inputs_embeds,
                mask=mask,
                cache=kv_cache,
            )
        last_logits = out.logits[:, -1, :]
        mx.eval(last_logits)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0
        return last_logits, new_next_pos, L, vis_ms, pre_ms

    def _compute_compaction_targets(self, n_turns: int) -> tuple[int, int]:
        """Compute target (cut, full_from) boundaries mirroring FlashCUA's keep/full_keep windows."""
        target_cut = max(self._cut, n_turns - self.keep_images) if n_turns > self.keep_images else self._cut
        # Shrink older full-res turns in batches once > full_keep full frames accumulate
        full_count = n_turns - self._full_from
        target_full_from = (
            max(self._full_from, n_turns - (self.full_keep // 2))
            if full_count >= self.full_keep
            else self._full_from
        )
        return target_cut, target_full_from

    def maybe_prepare_aot_compaction(self, *, force_if_due: bool = False) -> bool:
        """FlashCUA `shrink_ahead` / `prepare`: rebuild shrunk/collapsed prefix during idle time."""
        if not self.enable_aot_shrink:
            return False
        with self._lock:
            n = len(self._turns)
            full_count = n - self._full_from
            if full_count < self.full_keep - 1:
                return False
            # Only gate on inter-turn idle gap when not explicitly overlapped with browser settle
            if not force_if_due and len(self.inter_turn_gaps_ms) >= 3:
                med_gap = sorted(self.inter_turn_gaps_ms)[len(self.inter_turn_gaps_ms) // 2]
                if med_gap < self.aot_build_ms_ema * 0.45:
                    return False

            target_cut = max(self._cut, n - self.keep_images) if n >= self.keep_images - 1 else self._cut
            target_full_from = max(self._full_from, n - max(1, self.full_keep // 2))
            if target_cut == self._cut and target_full_from == self._full_from:
                return False

            key = (target_cut, target_full_from, n)
            if self._prepared is not None and self._prepared.key == key:
                return False

            t0 = time.perf_counter()
            prompt_str, images = self._build_full_prompt_and_images(
                upto=n,
                cut=target_cut,
                full_from=target_full_from,
                include_assistant_prefix=False,
            )
            kv = cache_mod.make_prompt_cache(self.vlm._model.language_model)
            _, new_next_pos, ntok, _, _ = self._prefill_chunk_mrope(prompt_str, images, kv, 0)
            build_ms = (time.perf_counter() - t0) * 1000.0
            self.aot_build_ms_ema = 0.7 * self.aot_build_ms_ema + 0.3 * build_ms
            self.aot_prepares += 1
            self._prepared = _PreparedCache(
                key=key,
                kv_cache=kv,
                next_pos=new_next_pos,
                total_tokens=ntok,
                build_ms=build_ms,
            )
            return True

    def prime_frame(self, frame_id: int, img: Image.Image) -> float:
        """FlashCUA `prime()`: prefill the newest frame's vision tokens while idle so instructions hit warm KV."""
        if not self.enable_incremental_kv or frame_id == self._primed_frame_id:
            return 0.0
        with self._lock:
            model_img = _resize_for_vlm(img, self.max_width)
            if self._frame_size != model_img.size:
                self._frame_size = model_img.size
                self._system_prompt = self.profile.build_system_prompt(*self._frame_size, self.effort)
            t0 = time.perf_counter()
            # Prime up to </vision_end> on a clean system prefix (zero turns yet)
            if not self._turns:
                sys_part = self.profile.format_system_prefix(self._system_prompt, self.effort, self.vlm.tokenizer)
                ph = self._image_placeholder or "<|vision_start|><|image_pad|><|vision_end|>"
                prefix = f"{sys_part}<|im_start|>user\n{ph}"
                kv = cache_mod.make_prompt_cache(self.vlm._model.language_model)
                _, next_pos, ntok, _, _ = self._prefill_chunk_mrope(prefix, [model_img], kv, 0)
                self._primed_frame_id = frame_id
                self._primed_kv = (frame_id, kv, next_pos, ntok)
                return (time.perf_counter() - t0) * 1000.0
            return 0.0

    def _apply_logit_bias(self, logits: mx.array) -> mx.array:
        if not self._banned_ids:
            return logits
        # Subtract large penalty from banned token IDs (e.g. <tool_call>)
        bias = mx.zeros_like(logits)
        for tid in self._banned_ids:
            if 0 <= tid < logits.shape[-1]:
                bias[..., tid] = -100.0
        return logits + bias

    def _sample_token(self, logits: mx.array, temperature: float) -> int:
        logits = self._apply_logit_bias(logits)
        if temperature <= 1e-4:
            y = mx.argmax(logits, axis=-1)
        else:
            y = mx.random.categorical(logits / float(temperature))
        mx.eval(y)
        return int(y.item())

    def _commit_eot_to_kv(self, kv_cache: list[Any], next_pos: int, last_token_id: int) -> tuple[int, int]:
        """Ensure assistant turn ends cleanly in KV cache with EOT + optional newline."""
        lm = self.vlm._model.language_model
        tok = self.vlm.tokenizer
        eot_id = tok.convert_tokens_to_ids(self.profile.end_of_turn_token())
        tail_ids: list[int] = []
        if last_token_id not in self._eos_ids:
            tail_ids.append(last_token_id)
            if isinstance(eot_id, int) and eot_id >= 0:
                tail_ids.append(eot_id)
        else:
            tail_ids.append(last_token_id)
        nl = self.profile.end_of_turn_newline()
        if nl:
            tail_ids.extend(int(t) for t in tok.encode(nl, add_special_tokens=False))
        if not tail_ids:
            return next_pos, 0
        arr = mx.array([tail_ids], dtype=mx.int32)
        _ = lm(arr, cache=kv_cache)
        mx.eval([c.state for c in kv_cache if hasattr(c, "state")])
        return next_pos + len(tail_ids), len(tail_ids)

    def stream_turn(
        self,
        *,
        frame_id: int,
        image: Image.Image,
        user_text: str,
        max_tokens: int = 48,
        temperature: Optional[float] = None,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> Generator[StreamDelta, None, tuple[str, str]]:
        """Run one streaming RIL turn, yielding incremental RILReader steps as tokens decode.

        Returns ``(canonical_ril_command, thought)``.
        """
        t_start = time.perf_counter()
        if self._last_turn_end_ts > 0.0:
            gap_ms = (t_start - self._last_turn_end_ts) * 1000.0
            self.inter_turn_gaps_ms = (self.inter_turn_gaps_ms + [gap_ms])[-8:]

        model_img = _resize_for_vlm(image, self.max_width)
        if not self._system_prompt or self._frame_size != model_img.size:
            self.reset(*model_img.size)

        # Start non-blocking background small-image resize immediately
        shrink_fut = self._schedule_shrink(model_img)
        temp = self.profile.default_temperature if temperature is None else temperature

        with self._lock:
            if self.enable_incremental_kv:
                cmd, thought = yield from self._stream_turn_incremental(
                    frame_id=frame_id,
                    model_img=model_img,
                    shrink_fut=shrink_fut,
                    user_text=user_text,
                    max_tokens=max_tokens,
                    temperature=temp,
                    t_start=t_start,
                    should_abort=should_abort,
                )
            else:
                cmd, thought = yield from self._stream_turn_stateless_or_speculative(
                    frame_id=frame_id,
                    model_img=model_img,
                    shrink_fut=shrink_fut,
                    user_text=user_text,
                    max_tokens=max_tokens,
                    temperature=temp,
                    t_start=t_start,
                    should_abort=should_abort,
                )
            self._last_turn_end_ts = time.perf_counter()
            return cmd, thought

    def _stream_turn_incremental(
        self,
        *,
        frame_id: int,
        model_img: Image.Image,
        shrink_fut: concurrent.futures.Future[Image.Image],
        user_text: str,
        max_tokens: int,
        temperature: float,
        t_start: float,
        should_abort: Optional[Callable[[], bool]],
    ) -> Generator[StreamDelta, None, tuple[str, str]]:
        lm = self.vlm._model.language_model
        tok = self.vlm.tokenizer
        n_turns = len(self._turns)

        # Check if an AOT compacted cache is ready for current history length, or compaction is due
        target_cut, target_full_from = self._compute_compaction_targets(n_turns)
        used_inc = False

        if self._prepared is not None and self._prepared.key[2] == n_turns:
            self._cut, self._full_from, _ = self._prepared.key
            self._kv_cache = self._prepared.kv_cache
            self._next_pos = self._prepared.next_pos
            self._kv_tokens = self._prepared.total_tokens
            self._kv_synced_turns = n_turns
            self._prepared = None
            self.aot_swaps += 1
            used_inc = True
        elif (
            self._kv_cache is not None
            and self._kv_synced_turns == n_turns
            and target_cut == self._cut
            and target_full_from == self._full_from
        ):
            used_inc = True
        elif n_turns == 0 and self._primed_kv is not None and self._primed_kv[0] == frame_id:
            # Hit primed idle frame! Only prefill the text instruction + assistant lead!
            _, kv, next_pos, ntok = self._primed_kv
            self._primed_kv = None
            self._kv_cache = kv
            self._next_pos = next_pos
            self._kv_tokens = ntok
            self._kv_synced_turns = 0
            self.prime_hits += 1
            delta_str = f"\n{user_text}<|im_end|>\n{self.profile.format_assistant_prefix(self.effort)}"
            logits, self._next_pos, added_tok, vis_ms, pre_ms = self._prefill_chunk_mrope(
                delta_str, [], self._kv_cache, self._next_pos
            )
            self._kv_tokens += added_tok
            used_inc = True
            return (
                yield from self._decode_and_commit_incremental(
                    frame_id=frame_id,
                    model_img=model_img,
                    shrink_fut=shrink_fut,
                    user_text=user_text,
                    first_logits=logits,
                    prompt_tokens=added_tok,
                    vis_ms=vis_ms,
                    pre_ms=pre_ms,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    t_start=t_start,
                    used_inc=True,
                    should_abort=should_abort,
                )
            )
        else:
            # Fresh build or synchronous compaction fallback
            self._cut = target_cut
            self._full_from = target_full_from
            self._kv_cache = cache_mod.make_prompt_cache(lm)
            self._next_pos = 0
            self._kv_tokens = 0
            self._kv_synced_turns = n_turns
            full_prompt, all_images = self._build_full_prompt_and_images(
                upto=n_turns,
                cut=self._cut,
                full_from=self._full_from,
                new_image=model_img,
                new_user_text=user_text,
                include_assistant_prefix=True,
            )
            logits, self._next_pos, added_tok, vis_ms, pre_ms = self._prefill_chunk_mrope(
                full_prompt, all_images, self._kv_cache, 0
            )
            self._kv_tokens = added_tok
            return (
                yield from self._decode_and_commit_incremental(
                    frame_id=frame_id,
                    model_img=model_img,
                    shrink_fut=shrink_fut,
                    user_text=user_text,
                    first_logits=logits,
                    prompt_tokens=added_tok,
                    vis_ms=vis_ms,
                    pre_ms=pre_ms,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    t_start=t_start,
                    used_inc=False,
                    should_abort=should_abort,
                )
            )

        # True incremental append: ONLY prefill the single new image + text delta!
        assert self._kv_cache is not None
        delta_prompt = (
            self.profile.format_user_turn(
                has_image=True,
                collapsed=False,
                text=user_text,
                is_first_turn=(n_turns == 0),
                image_placeholder=self._image_placeholder,
            )
            + self.profile.format_assistant_prefix(self.effort)
        )
        logits, self._next_pos, added_tok, vis_ms, pre_ms = self._prefill_chunk_mrope(
            delta_prompt, [model_img], self._kv_cache, self._next_pos
        )
        self._kv_tokens += added_tok

        return (
            yield from self._decode_and_commit_incremental(
                frame_id=frame_id,
                model_img=model_img,
                shrink_fut=shrink_fut,
                user_text=user_text,
                first_logits=logits,
                prompt_tokens=added_tok,
                vis_ms=vis_ms,
                pre_ms=pre_ms,
                max_tokens=max_tokens,
                temperature=temperature,
                t_start=t_start,
                used_inc=used_inc,
                should_abort=should_abort,
            )
        )

    def _decode_and_commit_incremental(
        self,
        *,
        frame_id: int,
        model_img: Image.Image,
        shrink_fut: concurrent.futures.Future[Image.Image],
        user_text: str,
        first_logits: mx.array,
        prompt_tokens: int,
        vis_ms: float,
        pre_ms: float,
        max_tokens: int,
        temperature: float,
        t_start: float,
        used_inc: bool,
        should_abort: Optional[Callable[[], bool]],
    ) -> Generator[StreamDelta, None, tuple[str, str]]:
        assert self._kv_cache is not None
        lm = self.vlm._model.language_model
        tok = self.vlm.tokenizer
        reader = RILReader()

        # Check abort right after prefill before emitting any token (FlashCUA preemption!)
        if should_abort is not None and should_abort():
            self._kv_cache = None
            return "", ""

        t_dec0 = time.perf_counter()
        ttft_ms = (t_dec0 - t_start) * 1000.0
        raw_text = ""
        emitted_norm = ""
        gen_tok_ids: list[int] = []
        program_done = False

        next_tid = self._sample_token(first_logits, temperature)
        for step_idx in range(max_tokens):
            gen_tok_ids.append(next_tid)
            is_eos = next_tid in self._eos_ids
            piece = "" if is_eos else tok.decode([next_tid], skip_special_tokens=False)
            raw_text += piece

            is_done_step = is_eos or step_idx + 1 >= max_tokens
            thought, ans = self.profile.extract_thought_and_answer(
                raw_text, self.effort, finished=is_done_step
            )
            if ans:
                norm, ends = normalize_ril_program(
                    ans, finished=is_done_step, one=self.one_event_per_turn
                )
                new_norm_slice = norm[len(emitted_norm) :] if norm.startswith(emitted_norm) else ""
                steps = reader.feed(new_norm_slice) if new_norm_slice else []
                if new_norm_slice:
                    emitted_norm = norm
            else:
                norm, ends, steps = emitted_norm, False, []

            if steps or is_eos or ends or step_idx + 1 >= max_tokens:
                yield StreamDelta(
                    raw_chunk=piece,
                    normalized_so_far=emitted_norm,
                    steps=steps,
                    finished=(is_eos or ends or step_idx + 1 >= max_tokens),
                    prompt_tokens=prompt_tokens,
                    generated_tokens=len(gen_tok_ids),
                    vision_ms=vis_ms,
                    prefill_ms=pre_ms,
                    decode_ms=(time.perf_counter() - t_dec0) * 1000.0,
                    ttft_ms=ttft_ms,
                    used_incremental_kv=used_inc,
                    thought=thought,
                )

            if is_eos or ends:
                program_done = True
                break
            if should_abort is not None and should_abort():
                self._kv_cache = None
                return emitted_norm, thought
            if step_idx + 1 >= max_tokens:
                break

            o = lm(mx.array([[next_tid]], dtype=mx.int32), cache=self._kv_cache)
            self._next_pos += 1
            self._kv_tokens += 1
            next_tid = self._sample_token(o.logits[:, -1, :], temperature)

        thought, ans = self.profile.extract_thought_and_answer(raw_text, self.effort, finished=True)
        final_cmd, _ = normalize_ril_program(ans, finished=True, one=self.one_event_per_turn) if ans else ("", True)
        if not program_done and len(final_cmd) > len(emitted_norm):
            tail_steps = reader.feed(final_cmd[len(emitted_norm) :])
            if tail_steps:
                yield StreamDelta(
                    normalized_so_far=final_cmd,
                    steps=tail_steps,
                    finished=True,
                    prompt_tokens=prompt_tokens,
                    generated_tokens=len(gen_tok_ids),
                    vision_ms=vis_ms,
                    prefill_ms=pre_ms,
                    decode_ms=(time.perf_counter() - t_dec0) * 1000.0,
                    ttft_ms=ttft_ms,
                    used_incremental_kv=used_inc,
                    thought=thought,
                )

        # Align KV cache tail with EOT + newline so the next turn appends seamlessly
        if gen_tok_ids:
            self._next_pos, added_eot = self._commit_eot_to_kv(
                self._kv_cache, self._next_pos, gen_tok_ids[-1]
            )
            self._kv_tokens += added_eot

        clean_cmd = final_cmd[final_cmd.index("«") :] if "«" in final_cmd else (final_cmd or "«noop!»")
        self._turns.append(
            HistoryTurn(
                frame_id=frame_id,
                full_image=model_img,
                small_image=None,
                user_text=user_text,
                command_text=clean_cmd,
                thought=thought,
                shrink_future=shrink_fut,
            )
        )
        self._kv_synced_turns = len(self._turns)
        return final_cmd, thought

    def _stream_turn_stateless_or_speculative(
        self,
        *,
        frame_id: int,
        model_img: Image.Image,
        shrink_fut: concurrent.futures.Future[Image.Image],
        user_text: str,
        max_tokens: int,
        temperature: float,
        t_start: float,
        should_abort: Optional[Callable[[], bool]],
    ) -> Generator[StreamDelta, None, tuple[str, str]]:
        """Multi-turn streaming path using mlx_vlm.stream_generate (supports DFlash2, Inkling, Glimmer, MiniCPM-V 4.7)."""
        n_turns = len(self._turns)
        # Without incremental KV cache, bound retained history images tightly so prefill stays O(1)
        stateless_keep = min(self.keep_images, 4)
        self._cut = max(0, n_turns - stateless_keep)
        self._full_from = n_turns  # all historical frames use pre-shrunk small thumbnails; newest frame is full-res
        full_prompt, all_images = self._build_full_prompt_and_images(
            upto=n_turns,
            cut=self._cut,
            full_from=self._full_from,
            new_image=model_img,
            new_user_text=user_text,
            include_assistant_prefix=True,
        )

        reader = RILReader()
        raw_text = ""
        emitted_norm = ""
        ttft_ms = 0.0
        prompt_tokens = 0
        gen_tokens = 0
        thought = ""
        t_first_tok: Optional[float] = None

        logit_bias = {tid: -100.0 for tid in self._banned_ids} if self._banned_ids else None
        spec_kw = self.vlm.speculative_kwargs()
        gen = stream_generate(
            self.vlm._model,
            self.vlm._processor,
            full_prompt,
            image=all_images,
            max_tokens=max_tokens,
            temperature=temperature,
            logit_bias=logit_bias,
            vision_cache=self._vision_cache,
            verbose=False,
            **spec_kw,
        )
        try:
            for chunk in gen:
                now_t = time.perf_counter()
                if t_first_tok is None:
                    t_first_tok = now_t
                    ttft_ms = (now_t - t_start) * 1000.0
                    if should_abort is not None and should_abort():
                        return "", ""
                raw_text += chunk.text
                prompt_tokens = chunk.prompt_tokens
                gen_tokens = chunk.generation_tokens

                thought, ans = self.profile.extract_thought_and_answer(raw_text, self.effort, finished=False)
                if ans:
                    norm, ends = normalize_ril_program(ans, finished=False, one=self.one_event_per_turn)
                    new_slice = norm[len(emitted_norm) :] if norm.startswith(emitted_norm) else ""
                    steps = reader.feed(new_slice) if new_slice else []
                    if new_slice:
                        emitted_norm = norm
                else:
                    norm, ends, steps = emitted_norm, False, []

                if steps or ends:
                    yield StreamDelta(
                        raw_chunk=chunk.text,
                        normalized_so_far=emitted_norm,
                        steps=steps,
                        finished=ends,
                        prompt_tokens=prompt_tokens,
                        generated_tokens=gen_tokens,
                        prefill_ms=ttft_ms,
                        decode_ms=(now_t - t_first_tok) * 1000.0,
                        ttft_ms=ttft_ms,
                        used_incremental_kv=False,
                        thought=thought,
                    )
                if ends or (should_abort is not None and should_abort()):
                    break
        finally:
            gen.close()

        mx.clear_cache()
        thought, ans = self.profile.extract_thought_and_answer(raw_text, self.effort, finished=True)
        final_cmd, _ = normalize_ril_program(ans, finished=True, one=self.one_event_per_turn) if ans else ("", True)
        if len(final_cmd) > len(emitted_norm):
            tail_steps = reader.feed(final_cmd[len(emitted_norm) :])
            yield StreamDelta(
                normalized_so_far=final_cmd,
                steps=tail_steps,
                finished=True,
                prompt_tokens=prompt_tokens,
                generated_tokens=gen_tokens,
                prefill_ms=ttft_ms,
                decode_ms=((time.perf_counter() - t_first_tok) * 1000.0) if t_first_tok else 0.0,
                ttft_ms=ttft_ms,
                used_incremental_kv=False,
                thought=thought,
            )

        self._kv_tokens = prompt_tokens + gen_tokens
        clean_cmd = final_cmd[final_cmd.index("«") :] if "«" in final_cmd else (final_cmd or "«noop!»")
        self._turns.append(
            HistoryTurn(
                frame_id=frame_id,
                full_image=model_img,
                small_image=None,
                user_text=user_text,
                command_text=clean_cmd,
                thought=thought,
                shrink_future=shrink_fut,
            )
        )
        return final_cmd, thought
