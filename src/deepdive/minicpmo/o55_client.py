"""HTTP + SSE client adapter for OpenBMB MiniCPM-o 5.5 via llama.cpp-omni (`llama-omni-server`).

Implements the exact wire contract from `OpenBMB/llama.cpp-omni/tools/server/server-omni.cpp`:
- GET  /health
- GET  /live
- POST /v1/stream/omni_init
- POST /v1/stream/prefill  (audio_path_prefix, img_path_prefix, text, cnt)
- POST /v1/stream/decode   (SSE stream emitting is_listen / content / end_of_turn)
"""

from __future__ import annotations

import http.client
import json
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

import numpy as np
from PIL import Image


@dataclass
class O55DecodeEvent:
    content: str = ""
    is_listen: bool = False
    end_of_turn: bool = False
    stop: bool = False


@dataclass
class O55DecodeResult:
    decision: Literal["listen", "speak"]
    text: str
    end_of_turn: bool
    elapsed_ms: float
    events: int = 0


def _write_pcm16_wav(path: Path, pcm_f32: np.ndarray, sample_rate: int = 16000) -> None:
    arr = np.asarray(pcm_f32, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


class MiniCPMO55Client:
    """Zero-dependency client for local or remote `llama-omni-server` (MiniCPM-o 5.5)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:19095",
        *,
        work_dir: Optional[str | Path] = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._tmp_obj: Optional[tempfile.TemporaryDirectory[str]] = None
        if work_dir is not None:
            self.work_dir = Path(work_dir)
            self.work_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._tmp_obj = tempfile.TemporaryDirectory(prefix="deepdive_o55_")
            self.work_dir = Path(self._tmp_obj.name)
        self._initialized = False
        self._chunk_cnt = 0

    def close(self) -> None:
        if self._tmp_obj is not None:
            self._tmp_obj.cleanup()
            self._tmp_obj = None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def health(self) -> dict[str, Any]:
        """Query GET /health (returns {'status': 'ok', 'engine': 'comni'} when reachable)."""
        return self._request_json("GET", "/health", timeout=3.0)

    def is_reachable(self) -> bool:
        try:
            data = self.health()
            return data.get("status") == "ok"
        except Exception:
            return False

    def live(self) -> tuple[bool, dict[str, Any]]:
        """Query GET /live stall-aware liveness probe."""
        try:
            return True, self._request_json("GET", "/live", timeout=3.0)
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
            except Exception:
                body = {"error": str(exc)}
            return False, body

    def omni_init(
        self,
        *,
        media_type: int = 2,
        duplex_mode: bool = True,
        use_tts: bool = False,
        fc_mode: bool = False,
        vision_backend: str = "metal",
        output_dir: Optional[str] = None,
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        """Initialize the MiniCPM-o 5.5 inference context via POST /v1/stream/omni_init."""
        out_dir = output_dir or str(self.work_dir / "out")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        payload = {
            "media_type": media_type,
            "duplex_mode": duplex_mode,
            "use_tts": use_tts,
            "fc_mode": fc_mode,
            "vision_backend": vision_backend,
            "vision_coreml_model_path": "",
            "output_dir": out_dir,
        }
        res = self._request_json("POST", "/v1/stream/omni_init", payload, timeout=timeout_sec)
        self._initialized = bool(res.get("success", False))
        self._chunk_cnt = 0
        return res

    def prefill_unit(
        self,
        *,
        audio_pcm_f32: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        image: Optional[Image.Image] = None,
        text: str = "",
        cnt: Optional[int] = None,
    ) -> dict[str, Any]:
        """Prefill one TDM unit (1s 16kHz WAV + optional frame JPEG + optional text)."""
        idx = self._chunk_cnt if cnt is None else cnt
        self._chunk_cnt = idx + 1

        # server-omni.cpp requires audio_path_prefix string; synthesize 1s silence if omitted
        pcm = (
            audio_pcm_f32
            if audio_pcm_f32 is not None and audio_pcm_f32.size > 0
            else np.zeros((sample_rate,), dtype=np.float32)
        )
        audio_path = self.work_dir / f"unit_{idx:05d}.wav"
        _write_pcm16_wav(audio_path, pcm, sample_rate=sample_rate)

        img_path_str = ""
        if image is not None:
            img_path = self.work_dir / f"unit_{idx:05d}.jpg"
            image.convert("RGB").save(img_path, format="JPEG", quality=85)
            img_path_str = str(img_path)

        payload = {
            "audio_path_prefix": str(audio_path),
            "img_path_prefix": img_path_str,
            "text": text,
            "cnt": idx,
        }
        return self._request_json("POST", "/v1/stream/prefill", payload)

    def stream_decode_events(
        self,
        *,
        round_idx: int = -1,
        debug_dir: Optional[str] = None,
        length_penalty: Optional[float] = None,
    ) -> Iterator[O55DecodeEvent]:
        """Stream SSE decode events from POST /v1/stream/decode."""
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn_cls = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        payload: dict[str, Any] = {
            "stream": True,
            "round_idx": round_idx,
            "debug_dir": debug_dir or str(self.work_dir),
        }
        if length_penalty is not None:
            payload["length_penalty"] = float(length_penalty)

        conn = conn_cls(host, port, timeout=self.timeout_sec)
        try:
            conn.request(
                "POST",
                "/v1/stream/decode",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                body = resp.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"llama-omni-server decode HTTP {resp.status}: {body}")

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                yield O55DecodeEvent(
                    content=str(ev.get("content", "")),
                    is_listen=bool(ev.get("is_listen", False)),
                    end_of_turn=bool(ev.get("end_of_turn", False)),
                    stop=bool(ev.get("stop", False)),
                )
        finally:
            conn.close()

    def decode_turn(self, *, round_idx: int = -1) -> O55DecodeResult:
        """Consume one full SSE decode cycle into a structured listen/speak decision."""
        t0 = time.perf_counter()
        parts: list[str] = []
        is_listen = False
        eot = False
        ev_count = 0
        for ev in self.stream_decode_events(round_idx=round_idx):
            ev_count += 1
            if ev.is_listen:
                is_listen = True
            if ev.content:
                parts.append(ev.content)
            if ev.end_of_turn or ev.stop:
                eot = True
        text = "".join(parts).strip()
        decision: Literal["listen", "speak"] = "listen" if (is_listen and not text) else ("speak" if text else "listen")
        return O55DecodeResult(
            decision=decision,
            text=text,
            end_of_turn=eot,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            events=ev_count,
        )
