"""LivePilot-style Dual-Layer Full-Duplex AgentBus Server.

Combines OpenBMB's CPM-o-Desktop / LivePilot foreground-background separation with
DeepDive's FlashCUA visual control stack:

- **Foreground Omni Layer** (`MiniCPM-o 5.5` via `llama-omni-server`, OR local Apple Silicon
  `MiniCPM-o 4.5` MLX Whisper+Duplex): Continuously monitors incoming 16kHz PCM audio chunks
  and screen frames without blocking visual actions, detecting voice commands & barge-ins.
- **Asynchronous AgentBus**: Carries structured foreground directives (`delegate`, `redirect`,
  `stop`) to the background visual CUA engine and status updates back.
- **Background Visual CUA Layer**: Runs `FlashCUAAgentServer` (`Qwen4-35B-A3B-MLX-6bit` RIL +
  incremental 3D MRoPE KV + AOT compaction) for high-precision, sub-second browser execution.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol

import numpy as np
import websockets
from PIL import Image

from ..flashcua.agent_server import FlashCUAAgentServer
from ..minicpmo.duplex_engine import DEFAULT_MINICPMO_MODEL_ID, MiniCPMOStreamEngine
from ..minicpmo.o55_client import MiniCPMO55Client
from ..minicpmo.stream_decoder import DuplexWindowConfig
from ..vlm import MLX_GPU_LOCK
from .protocol import AudioChunkMessage, FrameMessage, UserDirectiveMessage

BusEventKind = Literal["delegate", "redirect", "stop"]

_STOP_PATTERNS = re.compile(r"(停止|暂停|取消|别点了|stop|cancel|abort)", re.IGNORECASE)


@dataclass
class AgentBusEvent:
    kind: BusEventKind
    text: str
    source: str
    ts: float = field(default_factory=time.perf_counter)
    latency_ms: float = 0.0


class ForegroundOmniListener(Protocol):
    """Pluggable foreground full-duplex audio+vision perception adapter."""

    name: str

    def ensure_ready(self) -> None: ...

    def process_audio_unit(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        latest_frame: Optional[Image.Image],
        *,
        is_speech: bool,
    ) -> Optional[AgentBusEvent]: ...

    def close(self) -> None: ...


class MiniCPMO55ForegroundListener:
    """Foreground listener powered by MiniCPM-o 5.5 (`llama-omni-server`)."""

    def __init__(
        self,
        omni_url: str = "http://127.0.0.1:19095",
        *,
        system_prompt: str = (
            "You are a foreground voice command listener for a browser agent. "
            "When the user speaks a command or correction, repeat ONLY their concise actionable "
            "instruction in plain Chinese or English. Stay silent (<|listen|>) when there is no speech."
        ),
    ) -> None:
        self.name = "MiniCPM-o-5.5(llama.cpp-omni)"
        self.client = MiniCPMO55Client(base_url=omni_url)
        self.system_prompt = system_prompt
        self._unit_idx = 0
        self._speech_buf: list[np.ndarray] = []

    def ensure_ready(self) -> None:
        if not self.client.is_reachable():
            raise RuntimeError(
                f"MiniCPM-o 5.5 llama-omni-server is not reachable at {self.client.base_url}. "
                "Start llama-omni-server first (see OpenBMB/llama.cpp-omni docs/SKILL.md)."
            )
        self.client.omni_init(media_type=2, duplex_mode=True, use_tts=False, fc_mode=False)

    def process_audio_unit(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        latest_frame: Optional[Image.Image],
        *,
        is_speech: bool,
    ) -> Optional[AgentBusEvent]:
        if is_speech:
            self._speech_buf.append(pcm_f32)
        if not self._speech_buf:
            return None
        # Flush once speech chunk completes or after >= 1.5s buffered
        total_samples = sum(len(x) for x in self._speech_buf)
        if is_speech and total_samples < int(sample_rate * 1.5):
            return None

        merged = np.concatenate(self._speech_buf)
        self._speech_buf.clear()

        t0 = time.perf_counter()
        text_hdr = self.system_prompt if self._unit_idx == 0 else ""
        self.client.prefill_unit(
            audio_pcm_f32=merged,
            sample_rate=sample_rate,
            image=latest_frame,
            text=text_hdr,
            cnt=self._unit_idx,
        )
        self._unit_idx += 1
        res = self.client.decode_turn(round_idx=self._unit_idx - 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if res.decision != "speak" or not res.text:
            return None
        kind: BusEventKind = "stop" if _STOP_PATTERNS.search(res.text) else "redirect"
        return AgentBusEvent(
            kind=kind,
            text=res.text,
            source=self.name,
            latency_ms=round(elapsed_ms, 1),
        )

    def close(self) -> None:
        self.client.close()


class MiniCPMO45ForegroundListener:
    """Local Apple Silicon MLX foreground voice listener powered by MiniCPM-o 4.5."""

    def __init__(
        self,
        model_id: str = DEFAULT_MINICPMO_MODEL_ID,
    ) -> None:
        self.name = "MiniCPM-o-4.5(MLX-fg)"
        self.engine = MiniCPMOStreamEngine(
            model_id=model_id,
            duplex_mode="kv_stream",
            window_config=DuplexWindowConfig(
                sliding_window_mode="basic",
                basic_window_high_tokens=2048,
                basic_window_low_tokens=1024,
                max_units=8,
            ),
            scale_resolution=448,
        )
        self._speech_buf: list[np.ndarray] = []
        self._ready = False

    def ensure_ready(self) -> None:
        if self._ready:
            return
        with MLX_GPU_LOCK:
            self.engine.ensure_loaded()
            self.engine.prepare(
                "你是一个语音指令转写监听器。收到用户语音后，只用一句简洁的中文复述用户的核心操作指令，不要解释。"
            )
            self._ready = True

    def process_audio_unit(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        latest_frame: Optional[Image.Image],
        *,
        is_speech: bool,
    ) -> Optional[AgentBusEvent]:
        del latest_frame
        if is_speech:
            self._speech_buf.append(pcm_f32)
        if not self._speech_buf:
            return None
        total_samples = sum(len(x) for x in self._speech_buf)
        # Flush on trailing silence, end-of-file short chunk (< 0.9s), or >= 2.5s accumulated speech
        is_short_final = len(pcm_f32) < int(sample_rate * 0.9)
        if is_speech and not is_short_final and total_samples < int(sample_rate * 2.5):
            return None

        merged = np.concatenate(self._speech_buf)
        self._speech_buf.clear()

        t0 = time.perf_counter()
        with MLX_GPU_LOCK:
            self.ensure_ready()
            tick = self.engine.step(
                image=None,
                audio_pcm=merged,
                consume_audio_buffer=False,
                text_hint="请准确转写刚才语音中的操作指令（仅输出指令文本）：",
                max_new_tokens=48,
                force_speak=True,
                stop_on_json=False,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        txt = tick.text.strip().strip('"').strip("'")
        if not txt:
            return None
        kind: BusEventKind = "stop" if _STOP_PATTERNS.search(txt) else "redirect"
        return AgentBusEvent(
            kind=kind,
            text=txt,
            source=self.name,
            latency_ms=round(elapsed_ms, 1),
        )

    def close(self) -> None:
        return


class LivePilotDuplexServer:
    """Dual-layer WebSocket proxy unifying a Foreground Omni Listener + Background FlashCUA Server.

    Exposes the exact same DeepDive WebSocket interface so `DuplexBrowserNode` connects to
    `livepilot.ws_url` transparently while audio chunks are processed asynchronously by the
    foreground omni model and turned into instant mid-flight directives for the background CUA.
    """

    def __init__(
        self,
        *,
        foreground: ForegroundOmniListener,
        background: FlashCUAAgentServer,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.foreground = foreground
        self.background = background
        self.host = host
        self.port = port
        self._server: Any = None
        self._actual_port: int = port
        self.bus_events: list[AgentBusEvent] = []
        self.audio_chunks_rx: int = 0

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self._actual_port}"

    @property
    def last_session_stats(self) -> dict[str, Any]:
        stats = dict(self.background.last_session_stats)
        stats["livepilot_foreground"] = self.foreground.name
        stats["livepilot_audio_chunks"] = self.audio_chunks_rx
        stats["livepilot_bus_events"] = len(self.bus_events)
        return stats

    async def start(self) -> "LivePilotDuplexServer":
        await self.background.start()
        await asyncio.to_thread(self.foreground.ensure_ready)
        self._server = await websockets.serve(
            self._handle_client,
            self.host,
            self.port,
            max_size=16 * 1024 * 1024,
        )
        sock = self._server.sockets[0]
        self._actual_port = sock.getsockname()[1]
        return self

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        await self.background.stop()
        self.foreground.close()

    async def _handle_client(self, browser_ws: Any) -> None:
        latest_frame_img: dict[str, Optional[Image.Image]] = {"img": None}
        directive_seq = 1000
        bg_send_lock = asyncio.Lock()

        async with websockets.connect(self.background.ws_url, max_size=16 * 1024 * 1024) as bg_ws:

            async def send_bg(raw_json: str) -> None:
                async with bg_send_lock:
                    await bg_ws.send(raw_json)

            async def browser_to_bg() -> None:
                nonlocal directive_seq
                try:
                    async for raw in browser_ws:
                        data = json.loads(raw)
                        mtype = data.get("type")
                        if mtype == "frame":
                            fm = FrameMessage(**data)
                            try:
                                latest_frame_img["img"] = Image.open(
                                    io.BytesIO(base64.b64decode(fm.jpeg_b64))
                                ).convert("RGB")
                            except Exception:
                                pass
                            await send_bg(raw)
                        elif mtype == "audio_chunk":
                            self.audio_chunks_rx += 1
                            ac = AudioChunkMessage(**data)
                            pcm = np.frombuffer(
                                base64.b64decode(ac.pcm_f32_b64), dtype=np.float32
                            ).copy()
                            ev = await asyncio.to_thread(
                                self.foreground.process_audio_unit,
                                pcm,
                                ac.sample_rate,
                                latest_frame_img["img"],
                                is_speech=ac.is_speech,
                            )
                            if ev is not None:
                                self.bus_events.append(ev)
                                directive_seq += 1
                                ud = UserDirectiveMessage(
                                    directive_id=directive_seq,
                                    text=ev.text,
                                    is_initial_goal=False,
                                )
                                await send_bg(ud.model_dump_json())
                        else:
                            await send_bg(raw)
                except websockets.ConnectionClosed:
                    pass

            async def bg_to_browser() -> None:
                try:
                    async for raw in bg_ws:
                        await browser_ws.send(raw)
                except websockets.ConnectionClosed:
                    pass

            t1 = asyncio.create_task(browser_to_bg())
            t2 = asyncio.create_task(bg_to_browser())
            try:
                _, pending = await asyncio.wait([t1, t2], return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            finally:
                t1.cancel()
                t2.cancel()
