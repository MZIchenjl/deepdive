"""Streaming 16kHz audio chunk processor and Whisper KV-cached encoder for MiniCPM-o 4.5 on MLX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass
class AudioChunkResult:
    """Result from pushing or encoding an audio segment."""

    embeddings: mx.array  # [num_audio_tokens, hidden_size]
    duration_ms: float
    rms: float
    has_speech: bool


class StreamingAudioEncoder:
    """Incremental 16kHz Whisper + AudioProjector + AvgPool(5) encoder with persistent KV cache.

    Mirrors MiniCPM-o 4.5's streaming audio pipeline (1s chunks at 16kHz -> 100 mel frames
    -> 50 Whisper frames -> 10 LLM audio tokens/sec) while running natively on MLX.
    """

    def __init__(
        self,
        model: Any,
        audio_processor: Any,
        *,
        sample_rate: int = 16000,
        chunk_ms: int = 1000,
        first_chunk_ms: int = 1035,
        cnn_redundancy_ms: int = 20,
        speech_rms_threshold: float = 0.012,
    ) -> None:
        self.model = model
        self.audio_processor = audio_processor
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.first_chunk_ms = first_chunk_ms
        self.cnn_redundancy_ms = cnn_redundancy_ms
        self.speech_rms_threshold = speech_rms_threshold

        self.pool_step = max(int(getattr(model.config, "audio_pool_step", 5)), 1)
        self._chunk_samples = int(round(chunk_ms * sample_rate / 1000.0))
        self._first_chunk_samples = int(round(first_chunk_ms * sample_rate / 1000.0))
        self._redundancy_samples = int(round(cnn_redundancy_ms * sample_rate / 1000.0))

        self._pcm_buffer = np.zeros(0, dtype=np.float32)
        self._prev_tail_pcm = np.zeros(0, dtype=np.float32)
        self._chunk_idx = 0
        self._audio_kv_cache: Optional[list[tuple[mx.array, mx.array]]] = None

    @property
    def available(self) -> bool:
        return (
            getattr(self.model, "audio_tower", None) is not None
            and getattr(self.model, "audio_projection_layer", None) is not None
            and self.audio_processor is not None
        )

    @property
    def buffered_ms(self) -> float:
        return (len(self._pcm_buffer) / float(self.sample_rate)) * 1000.0

    @property
    def audio_cache_frames(self) -> int:
        if not self._audio_kv_cache:
            return 0
        return int(self._audio_kv_cache[0][0].shape[2])

    def reset(self) -> None:
        self._pcm_buffer = np.zeros(0, dtype=np.float32)
        self._prev_tail_pcm = np.zeros(0, dtype=np.float32)
        self._chunk_idx = 0
        self._audio_kv_cache = None

    def push_pcm(self, pcm_f32: np.ndarray) -> None:
        """Append mono float32 [-1, 1] 16kHz PCM samples to the streaming buffer."""
        arr = np.asarray(pcm_f32, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.size > 0:
            self._pcm_buffer = np.concatenate([self._pcm_buffer, arr])

    def has_ready_chunk(self) -> bool:
        needed = self._first_chunk_samples if self._chunk_idx == 0 else self._chunk_samples
        return len(self._pcm_buffer) >= needed

    def pop_and_encode_chunk(self, *, pad_if_short: bool = False) -> Optional[AudioChunkResult]:
        """Consume one streaming chunk (1s) and return its incremental LLM audio embeddings."""
        if not self.available:
            return None

        needed = self._first_chunk_samples if self._chunk_idx == 0 else self._chunk_samples
        if len(self._pcm_buffer) < needed:
            if not pad_if_short or len(self._pcm_buffer) == 0:
                return None
            pad = np.zeros(needed - len(self._pcm_buffer), dtype=np.float32)
            chunk = np.concatenate([self._pcm_buffer, pad])
            self._pcm_buffer = np.zeros(0, dtype=np.float32)
        else:
            chunk = self._pcm_buffer[:needed]
            self._pcm_buffer = self._pcm_buffer[needed:]

        rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size > 0 else 0.0
        has_speech = rms >= self.speech_rms_threshold

        # Prepend short tail from previous chunk to reduce CNN boundary distortion
        prefix_extra_conv = 0
        if self._chunk_idx > 0 and len(self._prev_tail_pcm) > 0:
            wav_in = np.concatenate([self._prev_tail_pcm, chunk])
            prefix_mel_frames = len(self._prev_tail_pcm) // 160
            prefix_extra_conv = (prefix_mel_frames + 1) // 2
        else:
            wav_in = chunk

        if self._redundancy_samples > 0 and len(chunk) >= self._redundancy_samples:
            self._prev_tail_pcm = chunk[-self._redundancy_samples :].copy()

        embeds = self._encode_mel_streaming(wav_in, trim_prefix_conv=prefix_extra_conv)
        self._chunk_idx += 1
        return AudioChunkResult(
            embeddings=embeds,
            duration_ms=(len(chunk) / float(self.sample_rate)) * 1000.0,
            rms=rms,
            has_speech=has_speech,
        )

    def pop_all_and_encode(self, *, pad_tail: bool = True) -> Optional[AudioChunkResult]:
        """Drain all queued audio in 1s Whisper-cached chunks and concatenate embeddings."""
        if not self.available or len(self._pcm_buffer) == 0:
            return None
        chunks: list[AudioChunkResult] = []
        while len(self._pcm_buffer) > 0:
            if not self.has_ready_chunk() and not pad_tail:
                break
            res = self.pop_and_encode_chunk(pad_if_short=pad_tail)
            if res is None:
                break
            chunks.append(res)
            if not self.has_ready_chunk() and not pad_tail:
                break
        if not chunks:
            return None
        if len(chunks) == 1:
            return chunks[0]
        combined = mx.concatenate([c.embeddings for c in chunks], axis=0)
        mx.eval(combined)
        return AudioChunkResult(
            embeddings=combined,
            duration_ms=sum(c.duration_ms for c in chunks),
            rms=max(c.rms for c in chunks),
            has_speech=any(c.has_speech for c in chunks),
        )

    def encode_utterance(self, pcm_f32: np.ndarray) -> Optional[AudioChunkResult]:
        """Encode a standalone utterance offline (without disturbing streaming Whisper cache)."""
        if not self.available:
            return None
        arr = np.asarray(pcm_f32, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(arr))))
        feats_out = self.audio_processor(
            [arr],
            sampling_rate=self.sample_rate,
            return_attention_mask=True,
            padding=True,
            return_tensors="np",
        )
        features = feats_out["input_features"].astype(np.float32)
        lens = [int(np.sum(feats_out["attention_mask"][0]))]
        nested = self.model.get_audio_embedding(features, [lens])
        if not nested or not nested[0]:
            return None
        embeds = nested[0][0]
        mx.eval(embeds)
        return AudioChunkResult(
            embeddings=embeds,
            duration_ms=(len(arr) / float(self.sample_rate)) * 1000.0,
            rms=rms,
            has_speech=rms >= self.speech_rms_threshold,
        )

    def _encode_mel_streaming(
        self,
        wav_in: np.ndarray,
        *,
        trim_prefix_conv: int = 0,
    ) -> mx.array:
        """Run Whisper Conv1d + KV-cached encoder layers + AudioProjector + AvgPool(5)."""
        feats_out = self.audio_processor(
            [wav_in],
            sampling_rate=self.sample_rate,
            return_attention_mask=True,
            padding=False,
            return_tensors="np",
        )
        mel_np = feats_out["input_features"].astype(np.float32)  # [1, 80, T_mel]
        valid_mel_len = int(np.sum(feats_out["attention_mask"][0]))
        mel_np = mel_np[:, :, :valid_mel_len]

        tower = self.model.audio_tower
        dtype = tower.conv1.weight.dtype
        mel = mx.array(mel_np, dtype=dtype)

        # Conv frontend: [B, 80, T] -> [B, T, 80] -> conv1 -> conv2 (stride 2)
        h = mel.transpose(0, 2, 1)
        h = nn.gelu(tower.conv1(h))
        h = nn.gelu(tower.conv2(h))

        if trim_prefix_conv > 0 and h.shape[1] > trim_prefix_conv:
            h = h[:, trim_prefix_conv:, :]

        cur_len = int(h.shape[1])
        max_pos = int(tower.embed_positions.weight.shape[0])
        past_len = self.audio_cache_frames
        if past_len + cur_len >= max_pos:
            # Mirror official MiniCPMO: reset Whisper cache at 30s (1500 frames) boundary
            self._audio_kv_cache = None
            past_len = 0

        pos_ids = mx.arange(past_len, past_len + cur_len, dtype=mx.int32)[None, :]
        h = h + tower.embed_positions(pos_ids)

        new_cache: list[tuple[mx.array, mx.array]] = []
        for idx, layer in enumerate(tower.layers):
            prev_kv = self._audio_kv_cache[idx] if self._audio_kv_cache is not None else None
            h, layer_kv = self._run_cached_whisper_layer(layer, h, prev_kv)
            new_cache.append(layer_kv)

        self._audio_kv_cache = new_cache
        h = tower.layer_norm(h)
        projected = self.model.audio_projection_layer(h)  # [1, cur_len, hidden]

        # Average pool with kernel=stride=pool_step (5), matching MiniCPM-o HF path
        pooled_count = max((int(projected.shape[1]) - self.pool_step) // self.pool_step + 1, 0)
        if pooled_count == 0:
            pooled = mx.mean(projected, axis=1, keepdims=True)
        else:
            trimmed = projected[:, : pooled_count * self.pool_step, :]
            pooled = mx.mean(
                trimmed.reshape(1, pooled_count, self.pool_step, projected.shape[-1]),
                axis=2,
            )

        out = pooled[0]  # [num_audio_tokens, hidden_size]
        mx.eval(out, *[kv[0] for kv in new_cache], *[kv[1] for kv in new_cache])
        return out

    @staticmethod
    def _run_cached_whisper_layer(
        layer: Any,
        hidden_states: mx.array,
        prev_kv: Optional[tuple[mx.array, mx.array]],
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        residual = hidden_states
        x = layer.self_attn_layer_norm(hidden_states)

        attn = layer.self_attn
        bsz, seq_len, _ = x.shape
        q = attn.q_proj(x).reshape(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
        k = attn.k_proj(x).reshape(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
        v = attn.v_proj(x).reshape(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)

        if prev_kv is not None:
            k = mx.concatenate([prev_kv[0], k], axis=2)
            v = mx.concatenate([prev_kv[1], v], axis=2)

        # Full bidirectional attention over current + cached history (matches MiniCPMO streaming APM)
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=None)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, attn.embed_dim)
        hidden_states = residual + attn.out_proj(attn_out)

        residual = hidden_states
        x = layer.final_layer_norm(hidden_states)
        x = layer.activation_fn(layer.fc1(x))
        x = layer.fc2(x)
        hidden_states = residual + x
        return hidden_states, (k, v)
