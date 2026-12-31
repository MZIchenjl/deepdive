"""Offline tests for MiniCPM-o 5.5 llama.cpp-omni client and LivePilot dual-layer AgentBus."""

from __future__ import annotations

import asyncio
import base64
import http.server
import json
import threading
import unittest
from typing import Any, Optional

import numpy as np
import websockets
from PIL import Image

from deepdive.duplex.livepilot_bus import (
    AgentBusEvent,
    LivePilotDuplexServer,
    MiniCPMO55ForegroundListener,
)
from deepdive.duplex.protocol import AudioChunkMessage, CommandMessage, FrameMessage, UserDirectiveMessage
from deepdive.minicpmo.o55_client import MiniCPMO55Client


class _MockLlamaOmniHandler(http.server.BaseHTTPRequestHandler):
    """Minimal mock reproducing OpenBMB/llama.cpp-omni `server-omni.cpp` routes & SSE format."""

    calls: list[tuple[str, Any]] = []
    decode_mode: str = "speak"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json({"status": "ok", "engine": "comni"})
        elif self.path == "/live":
            self._send_json({"status": "ok", "stalled": False})
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        payload = json.loads(raw)
        self.calls.append((self.path, payload))

        if self.path == "/v1/stream/omni_init":
            self._send_json({"success": True})
        elif self.path == "/v1/stream/prefill":
            self._send_json({"success": True, "cnt": payload.get("cnt", 0)})
        elif self.path == "/v1/stream/decode":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if self.decode_mode == "listen":
                events = [{"content": "", "stop": False, "is_listen": True, "end_of_turn": True}]
            else:
                events = [
                    {"content": "停止当前任务，", "stop": False, "is_listen": False, "end_of_turn": False},
                    {"content": "直接打开购物车", "stop": False, "is_listen": False, "end_of_turn": False},
                    {"content": "", "stop": True, "is_listen": False, "end_of_turn": True},
                ]
            for ev in events:
                line = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
        else:
            self._send_json({"error": "unknown"}, status=404)


class TestMiniCPMO55Client(unittest.TestCase):
    def setUp(self) -> None:
        _MockLlamaOmniHandler.calls = []
        _MockLlamaOmniHandler.decode_mode = "speak"
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaOmniHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_omni_init_prefill_and_sse_decode_speak_and_listen(self) -> None:
        client = MiniCPMO55Client(self.base_url)
        try:
            self.assertTrue(client.is_reachable())
            live_ok, live_body = client.live()
            self.assertTrue(live_ok)
            self.assertFalse(live_body["stalled"])

            init_res = client.omni_init(media_type=2, duplex_mode=True, use_tts=False)
            self.assertTrue(init_res["success"])

            pcm = np.zeros((16000,), dtype=np.float32)
            img = Image.new("RGB", (128, 80), color=(30, 60, 90))
            pre_res = client.prefill_unit(audio_pcm_f32=pcm, image=img, text="Watch screen")
            self.assertTrue(pre_res["success"])
            self.assertEqual(pre_res["cnt"], 0)

            # Speak SSE turn
            _MockLlamaOmniHandler.decode_mode = "speak"
            res_speak = client.decode_turn(round_idx=0)
            self.assertEqual(res_speak.decision, "speak")
            self.assertEqual(res_speak.text, "停止当前任务，直接打开购物车")
            self.assertTrue(res_speak.end_of_turn)

            # Listen SSE turn
            _MockLlamaOmniHandler.decode_mode = "listen"
            res_listen = client.decode_turn(round_idx=1)
            self.assertEqual(res_listen.decision, "listen")
            self.assertEqual(res_listen.text, "")
            self.assertTrue(res_listen.end_of_turn)
        finally:
            client.close()

    def test_o55_foreground_listener_emits_stop_bus_event(self) -> None:
        listener = MiniCPMO55ForegroundListener(omni_url=self.base_url)
        try:
            listener.ensure_ready()
            # Send 2 seconds of speech audio so buffer flushes immediately
            pcm = np.ones((32000,), dtype=np.float32) * 0.1
            ev = listener.process_audio_unit(pcm, 16000, None, is_speech=True)
            self.assertIsNotNone(ev)
            assert ev is not None
            self.assertEqual(ev.kind, "stop")
            self.assertIn("打开购物车", ev.text)
        finally:
            listener.close()


class _StubForeground:
    name = "stub-o55"

    def ensure_ready(self) -> None:
        return

    def process_audio_unit(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        latest_frame: Optional[Image.Image],
        *,
        is_speech: bool,
    ) -> Optional[AgentBusEvent]:
        del pcm_f32, sample_rate, latest_frame
        if not is_speech:
            return None
        return AgentBusEvent(kind="stop", text="停止购物，打开购物车", source=self.name, latency_ms=12.0)

    def close(self) -> None:
        return


class _StubBackgroundWS:
    """Minimal WS server mimicking FlashCUAAgentServer to verify LivePilot bus injection."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        self._server: Any = None
        self.port: int = 0
        self.last_session_stats: dict[str, Any] = {"turns": 1}

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    async def start(self) -> "_StubBackgroundWS":
        async def _handler(ws: Any) -> None:
            async for raw in ws:
                msg = json.loads(raw)
                self.received.append(msg)
                if msg.get("type") == "user_directive" and not msg.get("is_initial_goal", False):
                    reply = CommandMessage(
                        cmd_id=99,
                        based_on_frame_id=1,
                        action="done",
                        params={"summary": f"redirected: {msg['text']}"},
                    )
                    await ws.send(reply.model_dump_json())

        self._server = await websockets.serve(_handler, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()


class TestLivePilotDuplexBus(unittest.TestCase):
    def test_audio_chunk_triggers_foreground_and_preempts_background(self) -> None:
        async def _run() -> None:
            bg = _StubBackgroundWS()
            fg = _StubForeground()
            proxy = await LivePilotDuplexServer(foreground=fg, background=bg).start()  # type: ignore[arg-type]
            try:
                async with websockets.connect(proxy.ws_url) as ws:
                    # Send initial goal + audio speech chunk
                    init_dir = UserDirectiveMessage(directive_id=1, text="Buy 3 items", is_initial_goal=True)
                    await ws.send(init_dir.model_dump_json())

                    pcm = (np.ones((16000,), dtype=np.float32) * 0.2).tobytes()
                    ac = AudioChunkMessage(
                        chunk_id=1,
                        sample_rate=16000,
                        pcm_f32_b64=base64.b64encode(pcm).decode("ascii"),
                        rms=0.2,
                        is_speech=True,
                    )
                    await ws.send(ac.model_dump_json())

                    # Proxy should inject bus directive -> bg responds with redirected done command
                    raw_reply = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    cmd = json.loads(raw_reply)
                    self.assertEqual(cmd["type"], "command")
                    self.assertEqual(cmd["action"], "done")
                    self.assertIn("打开购物车", cmd["params"]["summary"])
                    self.assertEqual(proxy.audio_chunks_rx, 1)
                    self.assertEqual(len(proxy.bus_events), 1)
            finally:
                await proxy.stop()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
