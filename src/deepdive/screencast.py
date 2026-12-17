"""Real-time CDP Screencast stream, ring buffer, and hybrid visual stability detector."""

from __future__ import annotations

import asyncio
import base64
import io
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from PIL import Image
from playwright.async_api import CDPSession, Page

THUMB_W = 160
THUMB_H = 100


@dataclass
class FrameRecord:
    """Single in-memory video frame from Chrome CDP Screencast."""

    seq: int
    ts: float
    jpeg_bytes: bytes
    thumb: np.ndarray  # float32 (THUMB_H, THUMB_W) grayscale [0..255]
    diff_from_prev: float
    changed_ratio: float
    width: int
    height: int
    _image_cache: Optional[Image.Image] = field(default=None, repr=False)

    @property
    def image(self) -> Image.Image:
        if self._image_cache is None:
            self._image_cache = Image.open(io.BytesIO(self.jpeg_bytes)).convert("RGB")
        return self._image_cache


@dataclass
class SettleMetrics:
    """Timing & activity metrics from hybrid visual + network settle detection."""

    waited_ms: float
    frames_received: int
    significant_frames: int
    saw_visual_change: bool
    inflight_network_at_end: int
    reason: str


def _decode_thumb(jpeg_bytes: bytes) -> tuple[np.ndarray, int, int]:
    img = Image.open(io.BytesIO(jpeg_bytes))
    w, h = img.size
    thumb = np.asarray(
        img.convert("L").resize((THUMB_W, THUMB_H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    return thumb, w, h


def frame_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (mean_abs_diff [0..255], changed_pixel_ratio [0..1])."""
    delta = np.abs(a - b)
    mean_diff = float(np.mean(delta))
    changed_ratio = float(np.mean(delta > 10.0))
    return mean_diff, changed_ratio


class ScreencastEngine:
    """Manages Chrome CDP Screencast streaming, network tracking, and ring buffer."""

    def __init__(
        self,
        page: Page,
        *,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        quality: int = 85,
        ring_buffer_size: int = 240,
        change_threshold: float = 0.35,
    ) -> None:
        self.page = page
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.quality = quality
        self.change_threshold = change_threshold

        self._cdp: Optional[CDPSession] = None
        self._buffer: deque[FrameRecord] = deque(maxlen=ring_buffer_size)
        self._seq = 0
        self._running = False
        self._frame_event = asyncio.Event()
        self._frame_listeners: list[Callable[[FrameRecord], None]] = []

        # Network activity tracking (only XHR/Fetch/Document matter for SPA settle)
        self._inflight_requests: dict[str, float] = {}
        self._tracked_resource_types = {"XHR", "Fetch", "Document"}
        self._last_significant_change_ts: float = 0.0
        self._last_network_end_ts: float = 0.0

    def add_frame_listener(self, fn: Callable[[FrameRecord], None]) -> None:
        if fn not in self._frame_listeners:
            self._frame_listeners.append(fn)

    def remove_frame_listener(self, fn: Callable[[FrameRecord], None]) -> None:
        if fn in self._frame_listeners:
            self._frame_listeners.remove(fn)

    @property
    def cdp(self) -> CDPSession:
        if self._cdp is None:
            raise RuntimeError("ScreencastEngine has not been started.")
        return self._cdp

    @property
    def latest_frame(self) -> Optional[FrameRecord]:
        return self._buffer[-1] if self._buffer else None

    @property
    def frame_count(self) -> int:
        return self._seq

    async def start(self) -> None:
        if self._running:
            return
        self._cdp = await self.page.context.new_cdp_session(self.page)
        await self._cdp.send("Page.enable")
        await self._cdp.send("Network.enable")

        self._cdp.on("Network.requestWillBeSent", self._on_request_start)
        self._cdp.on("Network.loadingFinished", self._on_request_end)
        self._cdp.on("Network.loadingFailed", self._on_request_end)
        self._cdp.on("Page.screencastFrame", self._on_screencast_frame)

        self._running = True
        try:
            await self._cdp.send(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": self.quality,
                    "maxWidth": self.viewport_width,
                    "maxHeight": self.viewport_height,
                    "everyNthFrame": 1,
                },
            )
        except Exception:
            self._running = False
            raise

    async def stop(self) -> None:
        if not self._running or self._cdp is None:
            return
        self._running = False
        try:
            await self._cdp.send("Page.stopScreencast")
        except Exception:
            pass
        try:
            await self._cdp.detach()
        except Exception:
            pass
        self._cdp = None

    def _on_request_start(self, params: dict) -> None:
        rtype = params.get("type", "")
        if rtype in self._tracked_resource_types:
            req_id = params.get("requestId")
            if req_id:
                self._inflight_requests[req_id] = time.perf_counter()

    def _on_request_end(self, params: dict) -> None:
        req_id = params.get("requestId")
        if req_id and req_id in self._inflight_requests:
            self._inflight_requests.pop(req_id, None)
            self._last_network_end_ts = time.perf_counter()

    def _active_network_count(self) -> int:
        now = time.perf_counter()
        # Ignore stale streaming/long-polling connections older than 8s
        stale = [k for k, ts in self._inflight_requests.items() if now - ts > 8.0]
        for k in stale:
            self._inflight_requests.pop(k, None)
        return len(self._inflight_requests)

    def _on_screencast_frame(self, params: dict) -> None:
        if not self._running or self._cdp is None:
            return
        session_id = params["sessionId"]
        # Immediately acknowledge so Chrome keeps streaming frames without backpressure stall
        asyncio.create_task(self._ack_frame(session_id))

        jpeg_bytes = base64.b64decode(params["data"])
        now = time.perf_counter()
        thumb, w, h = _decode_thumb(jpeg_bytes)

        prev = self._buffer[-1] if self._buffer else None
        if prev is not None:
            diff_val, ratio = frame_diff(thumb, prev.thumb)
        else:
            diff_val, ratio = 255.0, 1.0

        self._seq += 1
        rec = FrameRecord(
            seq=self._seq,
            ts=now,
            jpeg_bytes=jpeg_bytes,
            thumb=thumb,
            diff_from_prev=diff_val,
            changed_ratio=ratio,
            width=w,
            height=h,
        )
        self._buffer.append(rec)
        if diff_val >= self.change_threshold:
            self._last_significant_change_ts = now
        for fn in list(self._frame_listeners):
            try:
                fn(rec)
            except Exception:
                pass
        self._frame_event.set()

    async def _ack_frame(self, session_id: int) -> None:
        if self._cdp is None or not self._running:
            return
        try:
            await self._cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
        except Exception:
            pass

    async def capture_frame(self, force_fresh: bool = False) -> FrameRecord:
        """Return latest screencast frame, or grab one directly over CDP if buffer is empty."""
        if not force_fresh and self._buffer:
            return self._buffer[-1]

        res = await self.cdp.send(
            "Page.captureScreenshot",
            {"format": "jpeg", "quality": self.quality},
        )
        jpeg_bytes = base64.b64decode(res["data"])
        now = time.perf_counter()
        thumb, w, h = _decode_thumb(jpeg_bytes)
        prev = self._buffer[-1] if self._buffer else None
        diff_val, ratio = frame_diff(thumb, prev.thumb) if prev else (255.0, 1.0)
        self._seq += 1
        rec = FrameRecord(
            seq=self._seq,
            ts=now,
            jpeg_bytes=jpeg_bytes,
            thumb=thumb,
            diff_from_prev=diff_val,
            changed_ratio=ratio,
            width=w,
            height=h,
        )
        self._buffer.append(rec)
        return rec

    async def wait_for_settle(
        self,
        *,
        since_ts: Optional[float] = None,
        min_wait_ms: float = 70.0,
        quiet_ms: float = 200.0,
        max_wait_ms: float = 4000.0,
        wait_for_network: bool = True,
    ) -> SettleMetrics:
        """Wait until visual stream stops mutating AND tracked XHR/Fetch requests finish.

        Replaces fixed sleeps: settles immediately once animations/spinners finish.
        """
        start = since_ts if since_ts is not None else time.perf_counter()
        start_seq = self._seq
        baseline_change_ts = self._last_significant_change_ts

        # Allow action event to propagate into DOM/network/compositor
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if elapsed_ms < min_wait_ms:
            await asyncio.sleep((min_wait_ms - elapsed_ms) / 1000.0)

        deadline = start + max_wait_ms / 1000.0
        reason = "quiet_settled"

        while True:
            now = time.perf_counter()
            inflight = self._active_network_count() if wait_for_network else 0
            last_activity = max(
                start,
                self._last_significant_change_ts,
                self._last_network_end_ts if wait_for_network else 0.0,
            )
            quiet_elapsed_ms = (now - last_activity) * 1000.0

            if inflight == 0 and quiet_elapsed_ms >= quiet_ms:
                reason = "visual_and_network_settled"
                break

            if now >= deadline:
                reason = "max_wait_timeout"
                break

            await asyncio.sleep(0.025)

        waited_ms = (time.perf_counter() - start) * 1000.0
        recent = [f for f in self._buffer if f.seq > start_seq]
        sig_count = sum(1 for f in recent if f.diff_from_prev >= self.change_threshold)
        saw_change = (self._last_significant_change_ts > baseline_change_ts) or sig_count > 0

        return SettleMetrics(
            waited_ms=waited_ms,
            frames_received=len(recent),
            significant_frames=sig_count,
            saw_visual_change=saw_change,
            inflight_network_at_end=self._active_network_count(),
            reason=reason,
        )

    def get_transient_keyframes(
        self,
        *,
        baseline_frame: Optional[FrameRecord] = None,
        lookback_sec: float = 3.5,
        max_frames: int = 3,
        min_transient_diff: float = 0.25,
    ) -> list[tuple[str, FrameRecord]]:
        """Extract key frames from the in-memory ring buffer, pinpointing transient states.

        Any transient UI element (e.g., an auto-dismissing Toast) differs from BOTH the
        pre-action baseline frame AND the current settled frame. Ranking by
        min(diff(f, baseline), diff(f, latest)) isolates the exact peak transient frame
        without running any model inference.
        """
        if not self._buffer:
            return []

        now = time.perf_counter()
        cutoff = now - lookback_sec
        if baseline_frame is not None:
            cutoff = max(cutoff, baseline_frame.ts)
        window = [f for f in self._buffer if f.ts >= cutoff]
        if not window:
            window = [self._buffer[-1]]

        latest = window[-1]
        base = baseline_frame if baseline_frame is not None else window[0]

        scored: list[tuple[float, FrameRecord]] = []
        for f in window[:-1]:
            d_base, _ = frame_diff(f.thumb, base.thumb)
            d_latest, _ = frame_diff(f.thumb, latest.thumb)
            transient_score = min(d_base, d_latest)
            if transient_score >= min_transient_diff:
                scored.append((transient_score, f))

        scored.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, FrameRecord]] = []
        chosen_ts: list[float] = []
        for score, f in scored:
            if len(selected) >= max(0, max_frames - 1):
                break
            # Keep distinct moments at least 180ms apart
            if all(abs(f.ts - t) >= 0.18 for t in chosen_ts):
                selected.append((f"transient_peak(score={score:.2f}, t=-{now - f.ts:.2f}s)", f))
                chosen_ts.append(f.ts)

        selected.sort(key=lambda item: item[1].ts)
        selected.append(("latest_settled", latest))
        return selected
