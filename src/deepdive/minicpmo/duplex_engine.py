"""Dual-track native MLX streaming engine for MiniCPM-o 4.5.

Supports two streaming tracks on top of the exact same MLXStreamDecoder
(persistent incremental KV cache + unit-level RoPE sliding window + dynamic HD
vision slicing + streaming 16kHz Whisper audio encoder):

1. ``native_duplex``:
   Official MiniCPM-o 4.5 TDM <unit>...</unit> stream with explicit
   <|listen|> / <|speak|> / <|chunk_eos|> / <|turn_eos|> control tokens.

2. ``kv_stream``:
   Incremental multi-turn persistent KV stream using standard Chat boundaries
   (<|im_start|>user ... <|im_end|><|im_start|>assistant<think>\n\n</think>\n\n)
   with 64-token overview frames, dynamic HD slicing, and RoPE eviction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import mlx.core as mx
import numpy as np
from mlx_vlm import load as mlx_vlm_load
from PIL import Image

from ..vlm import resolve_local_model_path
from .audio_stream import AudioChunkResult, StreamingAudioEncoder
from .stream_decoder import DuplexWindowConfig, MLXStreamDecoder
from .vision_slice import EncodedVisionFrame, build_vision_embed_sequence, encode_image_slices

DEFAULT_MINICPMO_MODEL_ID = "mlx-community/MiniCPM-o-4_5-4bit"

DuplexTrackMode = Literal["native_duplex", "kv_stream"]


@dataclass
class DuplexTickResult:
    """Telemetry and output from one streaming unit tick."""

    mode: DuplexTrackMode
    decision: Literal["listen", "speak", "observe"]
    text: str
    raw_token_ids: list[int] = field(default_factory=list)
    end_of_turn: bool = True
    listen_prob: float = 0.0
    speak_prob: float = 0.0
    prefill_tokens: int = 0
    generated_tokens: int = 0
    num_slices: int = 0
    had_audio: bool = False
    vision_ms: float = 0.0
    audio_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    total_ms: float = 0.0
    kv_tokens: int = 0
    evicted_units: int = 0


def _is_balanced_json_object(text: str) -> bool:
    """Return True once text contains a complete top-level {...} JSON object."""
    start = text.find("{")
    if start == -1:
        return False
    depth = 0
    in_str = False
    escaped = False
    for ch in text[start:]:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


class MiniCPMOStreamEngine:
    """Persistent in-memory MLX MiniCPM-o 4.5 dual-track full-duplex runtime."""

    def __init__(
        self,
        model_id: str = DEFAULT_MINICPMO_MODEL_ID,
        *,
        duplex_mode: DuplexTrackMode = "kv_stream",
        window_config: Optional[DuplexWindowConfig] = None,
        listen_prob_scale: float = 1.0,
        json_prefix_guide: bool = False,
        scale_resolution: int = 448,
    ) -> None:
        self.model_id = model_id
        self.duplex_mode: DuplexTrackMode = duplex_mode
        self.window_config = window_config or DuplexWindowConfig()
        self.listen_prob_scale = listen_prob_scale
        self.json_prefix_guide = json_prefix_guide
        self.scale_resolution = scale_resolution

        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self.decoder: Optional[MLXStreamDecoder] = None
        self.audio_encoder: Optional[StreamingAudioEncoder] = None

        self.load_ms: float = 0.0
        self._prepared: bool = False
        self._current_turn_ended: bool = True

        # Cached special token IDs populated after load
        self._tid: dict[str, int] = {}

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        t0 = time.perf_counter()
        self._model, self._processor = mlx_vlm_load(resolve_local_model_path(self.model_id))
        self._tokenizer = getattr(self._processor, "tokenizer", self._processor)
        self.decoder = MLXStreamDecoder(
            self._model.language_model,
            self._tokenizer,
            window_config=self.window_config,
        )
        audio_proc = getattr(self._processor, "audio_processor", None) or getattr(
            self._processor, "feature_extractor", None
        )
        self.audio_encoder = StreamingAudioEncoder(self._model, audio_proc)
        self._resolve_special_tokens()
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def _resolve_special_tokens(self) -> None:
        assert self._tokenizer is not None
        names = [
            "<unit>",
            "</unit>",
            "<image>",
            "</image>",
            "<slice>",
            "</slice>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|listen|>",
            "<|speak|>",
            "<|chunk_eos|>",
            "<|chunk_tts_eos|>",
            "<|turn_eos|>",
            "<|tts_bos|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
        ]
        for tok in names:
            tid = self._tokenizer.convert_tokens_to_ids(tok)
            if tid is not None and int(tid) >= 0:
                self._tid[tok] = int(tid)
        nl_ids = self._tokenizer.encode("\n", add_special_tokens=False)
        if nl_ids:
            self._tid["\n"] = int(nl_ids[0])

    def _encode_text(self, text: str) -> list[int]:
        assert self._tokenizer is not None
        if not text:
            return []
        return [int(t) for t in self._tokenizer.encode(text, add_special_tokens=False)]

    def warmup(self) -> float:
        """Compile Metal shaders for vision, resampler, LLM prefill, and decode."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        tiny = Image.new("RGB", (448, 280), color=(235, 235, 235))
        self.prepare("Warmup system prompt. Output compact JSON.")
        self.step(
            image=tiny,
            text_hint="Reply with {\"ok\":true}",
            max_slice_nums=1,
            max_new_tokens=6,
            force_speak=True,
        )
        self.reset_session()
        return (time.perf_counter() - t0) * 1000.0

    def reset_session(self) -> None:
        if self.decoder is not None:
            self.decoder.reset()
        if self.audio_encoder is not None:
            self.audio_encoder.reset()
        self._prepared = False
        self._current_turn_ended = True

    def prepare(self, system_prompt: str) -> int:
        """Prefill and lock the system prompt at KV cache prefix [0, preserve)."""
        self.ensure_loaded()
        assert self.decoder is not None
        self.reset_session()

        if self.duplex_mode == "native_duplex":
            sys_text = f"<|im_start|>system\n{system_prompt}<|im_end|>"
        else:
            sys_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"

        token_ids = self._encode_text(sys_text)
        self.decoder.feed_token_ids(token_ids, return_logits=False)
        preserve_len = self.decoder.register_system_prompt()
        self._prepared = True
        self._current_turn_ended = True
        return preserve_len

    def push_audio_pcm(self, pcm_f32: np.ndarray) -> None:
        """Append mono 16kHz float32 PCM samples into the streaming audio buffer."""
        self.ensure_loaded()
        assert self.audio_encoder is not None
        self.audio_encoder.push_pcm(pcm_f32)

    def _encode_visual(
        self,
        image: Optional[Image.Image],
        *,
        max_slice_nums: int,
        include_grid_newlines: bool,
    ) -> tuple[Optional[mx.array], Optional[EncodedVisionFrame], float]:
        if image is None:
            return None, None, 0.0
        assert self.decoder is not None
        t0 = time.perf_counter()
        encoded = encode_image_slices(
            self._model,
            image,
            max_slice_nums=max_slice_nums,
            scale_resolution=self.scale_resolution,
        )
        vis_embeds = build_vision_embed_sequence(
            encoded,
            self.decoder.embed_tokens,
            im_start_id=self._tid["<image>"],
            im_end_id=self._tid["</image>"],
            slice_start_id=self._tid["<slice>"],
            slice_end_id=self._tid["</slice>"],
            newline_id=self._tid.get("\n"),
            include_grid_newlines=include_grid_newlines,
        )
        return vis_embeds, encoded, (time.perf_counter() - t0) * 1000.0

    def _encode_audio(
        self,
        audio_pcm: Optional[np.ndarray],
        *,
        consume_buffer: bool,
        drain_all: bool = False,
    ) -> tuple[Optional[AudioChunkResult], float]:
        if self.audio_encoder is None or not self.audio_encoder.available:
            return None, 0.0
        t0 = time.perf_counter()
        if audio_pcm is not None and len(audio_pcm) > 0:
            self.audio_encoder.push_pcm(audio_pcm)
            res = (
                self.audio_encoder.pop_all_and_encode(pad_tail=True)
                if drain_all
                else self.audio_encoder.pop_and_encode_chunk(pad_if_short=True)
            )
            return res, (time.perf_counter() - t0) * 1000.0
        if consume_buffer and self.audio_encoder.has_ready_chunk():
            res = (
                self.audio_encoder.pop_all_and_encode(pad_tail=False)
                if drain_all
                else self.audio_encoder.pop_and_encode_chunk(pad_if_short=False)
            )
            return res, (time.perf_counter() - t0) * 1000.0
        return None, 0.0

    def step(
        self,
        *,
        image: Optional[Image.Image] = None,
        audio_pcm: Optional[np.ndarray] = None,
        consume_audio_buffer: bool = True,
        text_hint: str = "",
        max_slice_nums: int = 1,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
        repetition_penalty: float = 1.05,
        force_listen: bool = False,
        force_speak: bool = False,
        observe_only: bool = False,
        stop_on_json: bool = True,
    ) -> DuplexTickResult:
        """Execute one incremental streaming tick on the active duplex track."""
        self.ensure_loaded()
        if not self._prepared:
            self.prepare("You are an autonomous visual Web browser agent.")

        if self.duplex_mode == "native_duplex":
            return self._step_native_duplex(
                image=image,
                audio_pcm=audio_pcm,
                consume_audio_buffer=consume_audio_buffer,
                text_hint=text_hint,
                max_slice_nums=max_slice_nums,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                force_listen=force_listen,
                force_speak=force_speak,
                stop_on_json=stop_on_json,
            )
        return self._step_kv_stream(
            image=image,
            audio_pcm=audio_pcm,
            consume_audio_buffer=consume_audio_buffer,
            text_hint=text_hint,
            max_slice_nums=max_slice_nums,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            observe_only=observe_only or force_listen,
            stop_on_json=stop_on_json,
        )

    def _step_native_duplex(
        self,
        *,
        image: Optional[Image.Image],
        audio_pcm: Optional[np.ndarray],
        consume_audio_buffer: bool,
        text_hint: str,
        max_slice_nums: int,
        max_new_tokens: int,
        temperature: float,
        repetition_penalty: float,
        force_listen: bool,
        force_speak: bool,
        stop_on_json: bool,
    ) -> DuplexTickResult:
        """Official <unit><image>...</image>[audio][text]<|listen|>|<|speak|>...</unit> tick."""
        assert self.decoder is not None
        assert self._tokenizer is not None
        t_all = time.perf_counter()

        vis_embeds, encoded_vis, vision_ms = self._encode_visual(
            image,
            max_slice_nums=max_slice_nums,
            include_grid_newlines=False,
        )
        audio_res, audio_ms = self._encode_audio(
            audio_pcm, consume_buffer=consume_audio_buffer, drain_all=False
        )
        self.decoder.reset_turn_tokens()

        parts: list[mx.array] = [self.decoder.embed_tokens(self._tid["<unit>"])]
        if vis_embeds is not None:
            parts.append(vis_embeds)
        if audio_res is not None and audio_res.embeddings.shape[0] > 0:
            parts.append(audio_res.embeddings.astype(self.decoder.hidden_dtype))
        if text_hint:
            hint_ids = self._encode_text(text_hint)
            if hint_ids:
                parts.append(self.decoder.embed_tokens(hint_ids))

        prefill_embeds = mx.concatenate(parts, axis=0)
        prefill_tokens = int(prefill_embeds.shape[0])

        self.decoder.register_unit_start()
        t_pre = time.perf_counter()
        logits, _ = self.decoder.feed(prefill_embeds, return_logits=True)
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0
        assert logits is not None

        p_listen, p_speak = self.decoder.listen_vs_speak_probs(logits)

        listen_id = self._tid["<|listen|>"]
        speak_id = self._tid["<|speak|>"]
        unit_end_id = self._tid["</unit>"]
        chunk_terminators = {
            tid
            for tok in ("<|listen|>", "<|chunk_eos|>", "<|chunk_tts_eos|>", "</unit>", "<|im_end|>", "<|endoftext|>")
            if (tid := self._tid.get(tok)) is not None
        }
        turn_terminators = {
            tid
            for tok in ("<|turn_eos|>", "<|im_end|>", "<|endoftext|>")
            if (tid := self._tid.get(tok)) is not None
        }

        t_dec = time.perf_counter()
        generated_ids: list[int] = []
        decision: Literal["listen", "speak"] = "listen"
        end_of_turn = False

        if force_listen:
            self.decoder.feed_token_ids([listen_id, unit_end_id], return_logits=False)
            decision = "listen"
        else:
            if force_speak:
                first_id = speak_id
            else:
                first_id = self.decoder.sample_next_token(
                    logits,
                    mode="greedy" if temperature <= 0.0 else "sampling",
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    listen_prob_scale=self.listen_prob_scale,
                    allow_chunk_eos_early=True,
                )
                if first_id == listen_id and not self._current_turn_ended:
                    first_id = speak_id

            if first_id == listen_id:
                self.decoder.feed_token_ids([listen_id, unit_end_id], return_logits=False)
                decision = "listen"
            else:
                decision = "speak"
                self._current_turn_ended = False
                if first_id == speak_id:
                    logits, _ = self.decoder.feed_token_ids(speak_id, return_logits=True)
                    if self.json_prefix_guide and stop_on_json:
                        brace_ids = self._encode_text('{"m":"')
                        if brace_ids:
                            generated_ids.extend(brace_ids)
                            logits, _ = self.decoder.feed_token_ids(brace_ids, return_logits=True)
                elif first_id in chunk_terminators:
                    self.decoder.feed_token_ids([first_id, unit_end_id], return_logits=False)
                    end_of_turn = first_id in turn_terminators
                    logits = None
                else:
                    generated_ids.append(first_id)
                    self.decoder.record_generated_token(first_id)
                    logits, _ = self.decoder.feed_token_ids(first_id, return_logits=True)

                decoded_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True) if generated_ids else ""
                closed_unit_already = logits is None

                while logits is not None and len(generated_ids) < max_new_tokens:
                    next_id = self.decoder.sample_next_token(
                        logits,
                        mode="greedy" if temperature <= 0.0 else "sampling",
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        listen_prob_scale=1.0,
                        allow_chunk_eos_early=True,
                        extra_forbidden_ids=[listen_id, speak_id],
                    )
                    if next_id in turn_terminators:
                        end_of_turn = True
                        self._current_turn_ended = True
                        self.decoder.feed_token_ids(next_id, return_logits=False)
                        break
                    if next_id in chunk_terminators:
                        if next_id == unit_end_id:
                            self.decoder.feed_token_ids(unit_end_id, return_logits=False)
                            closed_unit_already = True
                        else:
                            self.decoder.feed_token_ids(next_id, return_logits=False)
                        break

                    generated_ids.append(next_id)
                    self.decoder.record_generated_token(next_id)
                    logits, _ = self.decoder.feed_token_ids(next_id, return_logits=True)

                    if stop_on_json and len(generated_ids) >= 8:
                        decoded_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
                        if _is_balanced_json_object(decoded_text):
                            end_of_turn = True
                            self._current_turn_ended = True
                            break

                if not closed_unit_already:
                    tail_ids: list[int] = []
                    if not end_of_turn and (ce := self._tid.get("<|chunk_eos|>")) is not None:
                        tail_ids.append(ce)
                    elif end_of_turn and (te := self._tid.get("<|turn_eos|>")) is not None:
                        tail_ids.append(te)
                    tail_ids.append(unit_end_id)
                    self.decoder.feed_token_ids(tail_ids, return_logits=False)

        decode_ms = (time.perf_counter() - t_dec) * 1000.0
        final_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip() if generated_ids else ""

        unit_type = "omni" if (vis_embeds is not None and audio_res is not None) else (
            "vision" if vis_embeds is not None else ("audio" if audio_res is not None else "text")
        )
        self.decoder.register_unit_end(
            unit_type,
            is_listen=(decision == "listen"),
            generated_tokens=generated_ids,
            generated_text=final_text,
        )
        evicted = self.decoder.enforce_window()

        return DuplexTickResult(
            mode="native_duplex",
            decision=decision,
            text=final_text,
            raw_token_ids=generated_ids,
            end_of_turn=end_of_turn,
            listen_prob=round(p_listen, 4),
            speak_prob=round(p_speak, 4),
            prefill_tokens=prefill_tokens,
            generated_tokens=len(generated_ids),
            num_slices=encoded_vis.num_slices if encoded_vis is not None else 0,
            had_audio=audio_res is not None,
            vision_ms=round(vision_ms, 1),
            audio_ms=round(audio_ms, 1),
            prefill_ms=round(prefill_ms, 1),
            decode_ms=round(decode_ms, 1),
            total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
            kv_tokens=self.decoder.get_cache_length(),
            evicted_units=evicted,
        )

    def _step_kv_stream(
        self,
        *,
        image: Optional[Image.Image],
        audio_pcm: Optional[np.ndarray],
        consume_audio_buffer: bool,
        text_hint: str,
        max_slice_nums: int,
        max_new_tokens: int,
        temperature: float,
        repetition_penalty: float,
        observe_only: bool,
        stop_on_json: bool,
    ) -> DuplexTickResult:
        """Persistent incremental KV Chat-boundary tick with 64-token overview & HD slices."""
        assert self.decoder is not None
        assert self._tokenizer is not None
        t_all = time.perf_counter()

        vis_embeds, encoded_vis, vision_ms = self._encode_visual(
            image,
            max_slice_nums=max_slice_nums,
            include_grid_newlines=True,
        )
        audio_res, audio_ms = self._encode_audio(
            audio_pcm, consume_buffer=consume_audio_buffer, drain_all=True
        )
        self.decoder.reset_turn_tokens()

        parts: list[mx.array] = [self.decoder.embed_tokens(self._encode_text("<|im_start|>user\n"))]
        if vis_embeds is not None:
            parts.append(vis_embeds)
            parts.append(self.decoder.embed_tokens(self._encode_text("\n")))
        if audio_res is not None and audio_res.embeddings.shape[0] > 0:
            parts.append(self.decoder.embed_tokens(self._tid["<|audio_start|>"]))
            parts.append(audio_res.embeddings.astype(self.decoder.hidden_dtype))
            parts.append(self.decoder.embed_tokens(self._tid["<|audio_end|>"]))
            parts.append(self.decoder.embed_tokens(self._encode_text("\n")))
        if text_hint:
            parts.append(self.decoder.embed_tokens(self._encode_text(text_hint)))

        if observe_only:
            # Absorb visual/audio observation into persistent KV cache without decoding
            parts.append(self.decoder.embed_tokens(self._encode_text("<|im_end|>\n")))
            prefill_embeds = mx.concatenate(parts, axis=0)
            prefill_tokens = int(prefill_embeds.shape[0])

            self.decoder.register_unit_start()
            t_pre = time.perf_counter()
            self.decoder.feed(prefill_embeds, return_logits=False)
            prefill_ms = (time.perf_counter() - t_pre) * 1000.0

            self.decoder.register_unit_end("observe", is_listen=True)
            evicted = self.decoder.enforce_window()
            return DuplexTickResult(
                mode="kv_stream",
                decision="observe",
                text="",
                prefill_tokens=prefill_tokens,
                generated_tokens=0,
                num_slices=encoded_vis.num_slices if encoded_vis is not None else 0,
                had_audio=audio_res is not None,
                vision_ms=round(vision_ms, 1),
                audio_ms=round(audio_ms, 1),
                prefill_ms=round(prefill_ms, 1),
                decode_ms=0.0,
                total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
                kv_tokens=self.decoder.get_cache_length(),
                evicted_units=evicted,
            )

        # Standard enable_thinking=False assistant turn prefix from chat_template.jinja
        prefix_tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        guide_ids: list[int] = []
        if self.json_prefix_guide and stop_on_json:
            guide_ids = self._encode_text('{"m":"')
            prefix_tail = prefix_tail + '{"m":"'
        parts.append(self.decoder.embed_tokens(self._encode_text(prefix_tail)))
        prefill_embeds = mx.concatenate(parts, axis=0)
        prefill_tokens = int(prefill_embeds.shape[0])

        self.decoder.register_unit_start()
        t_pre = time.perf_counter()
        logits, _ = self.decoder.feed(prefill_embeds, return_logits=True)
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0
        assert logits is not None

        stop_ids = {
            tid
            for tok in ("<|im_end|>", "<|endoftext|>", "</unit>")
            if (tid := self._tid.get(tok)) is not None
        }
        extra_forbidden = [
            tid
            for tok in ("<|listen|>", "<|speak|>", "<|chunk_eos|>", "<|chunk_tts_eos|>", "<|turn_eos|>")
            if (tid := self._tid.get(tok)) is not None
        ]

        t_dec = time.perf_counter()
        generated_ids: list[int] = list(guide_ids)

        for _ in range(max_new_tokens):
            next_id = self.decoder.sample_next_token(
                logits,
                mode="greedy" if temperature <= 0.0 else "sampling",
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                allow_chunk_eos_early=False,
                extra_forbidden_ids=extra_forbidden,
            )
            if next_id in stop_ids:
                break
            generated_ids.append(next_id)
            self.decoder.record_generated_token(next_id)
            logits, _ = self.decoder.feed_token_ids(next_id, return_logits=True)

            if stop_on_json and len(generated_ids) >= 8:
                partial = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
                if _is_balanced_json_object(partial):
                    break

        # Stop tokens are never fed inside the loop, so always close assistant turn cleanly.
        self.decoder.feed_token_ids(self._encode_text("<|im_end|>\n"), return_logits=False)
        decode_ms = (time.perf_counter() - t_dec) * 1000.0

        final_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip() if generated_ids else ""
        unit_type = "omni" if (vis_embeds is not None and audio_res is not None) else (
            "vision" if vis_embeds is not None else ("audio" if audio_res is not None else "text")
        )
        self.decoder.register_unit_end(
            unit_type,
            is_listen=False,
            generated_tokens=generated_ids,
            generated_text=final_text,
        )
        evicted = self.decoder.enforce_window()

        return DuplexTickResult(
            mode="kv_stream",
            decision="speak",
            text=final_text,
            raw_token_ids=generated_ids,
            end_of_turn=True,
            prefill_tokens=prefill_tokens,
            generated_tokens=len(generated_ids),
            num_slices=encoded_vis.num_slices if encoded_vis is not None else 0,
            had_audio=audio_res is not None,
            vision_ms=round(vision_ms, 1),
            audio_ms=round(audio_ms, 1),
            prefill_ms=round(prefill_ms, 1),
            decode_ms=round(decode_ms, 1),
            total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
            kv_tokens=self.decoder.get_cache_length(),
            evicted_units=evicted,
        )
