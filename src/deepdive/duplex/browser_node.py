"""Domain-agnostic Browser CDP I/O Node with single & dual-model live HUD comparison."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import websockets
from PIL import Image
from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from ..recorder import COLOR_MODEL_A, COLOR_MODEL_B, DualPanelInfo, VideoRecorder
from ..screencast import FrameRecord, ScreencastEngine, frame_diff
from .protocol import (
    ActionAckMessage,
    AgentStateMessage,
    AudioChunkMessage,
    CancelMessage,
    CommandMessage,
    FrameMessage,
    HelloMessage,
    ModelPrediction,
    StreamOpMessage,
    UserDirectiveMessage,
)


@dataclass
class DuplexStepTrace:
    cmd_id: int
    action: str
    params: dict[str, Any]
    thought: str
    memory: str
    based_on_frame_id: int
    executed_at_frame_id: int
    vlm_ms: float
    action_ms: float
    status: str
    error: str = ""
    driver_name: str = ""
    model_a: Optional[ModelPrediction] = None
    model_b: Optional[ModelPrediction] = None
    agreed: Optional[bool] = None


@dataclass
class DuplexSessionResult:
    outcome: str
    summary: str
    total_ms: float
    steps: list[DuplexStepTrace] = field(default_factory=list)
    frames_pushed: int = 0
    stale_frame_events: int = 0


def _format_pred_action(pred: ModelPrediction) -> str:
    if pred.error:
        return f"error: {pred.error[:40]}"
    if pred.action == "click":
        bbox = pred.params.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            return f"click bbox={bbox}"
        return f"click ({pred.params.get('x', '?')}, {pred.params.get('y', '?')})"
    if pred.action == "scroll":
        return f"scroll dy={pred.params.get('delta_y', 0):+}"
    if pred.action == "type":
        return f"type {pred.params.get('text', '')!r}"
    if pred.action == "done":
        return f"done: {str(pred.params.get('summary', ''))[:36]}"
    if pred.action == "fail":
        return f"fail: {str(pred.params.get('reason', ''))[:36]}"
    return f"{pred.action} {json.dumps(pred.params, ensure_ascii=False)}"


def _check_agreement(
    a: ModelPrediction,
    b: ModelPrediction,
    vw: int,
    vh: int,
) -> bool:
    """Return True if Model A and Model B agree on action type and spatial direction/target."""
    if a.action != b.action:
        return False
    if a.action == "scroll":
        da = float(a.params.get("delta_y", 0))
        db = float(b.params.get("delta_y", 0))
        return (da > 0 and db > 0) or (da < 0 and db < 0) or (da == db)
    if a.action in ("click", "type"):
        pa = _resolve_norm_center(a.params, vw, vh)
        pb = _resolve_norm_center(b.params, vw, vh)
        if pa is None or pb is None:
            return False
        dist = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        return dist <= 75.0
    return True


def _resolve_norm_center(params: dict[str, Any], vw: int, vh: int) -> Optional[tuple[float, float]]:
    bbox = params.get("bbox") or params.get("bbox_2d")
    if isinstance(bbox, list) and len(bbox) == 4:
        x1, y1, x2, y2 = (max(0.0, min(1000.0, float(v))) for v in bbox)
        return ((x1 + x2) / 2000.0) * vw, ((y1 + y2) / 2000.0) * vh
    if "x" in params and "y" in params:
        nx = max(0.0, min(1000.0, float(params["x"])))
        ny = max(0.0, min(1000.0, float(params["y"])))
        return (nx / 1000.0) * vw, (ny / 1000.0) * vh
    return None


def _local_roi_diff(
    img_a: Image.Image,
    img_b: Image.Image,
    px: float,
    py: float,
    *,
    half_w: int = 80,
    half_h: int = 60,
    pixel_threshold: float = 18.0,
) -> tuple[float, int]:
    """Full-res grayscale pixel delta in a local ROI around (px, py)."""
    w, h = img_a.size
    if img_b.size != (w, h):
        img_b = img_b.resize((w, h), Image.Resampling.BILINEAR)
    x1 = max(0, int(round(px)) - half_w)
    y1 = max(0, int(round(py)) - half_h)
    x2 = min(w, int(round(px)) + half_w)
    y2 = min(h, int(round(py)) + half_h)
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0
    a = np.asarray(img_a.crop((x1, y1, x2, y2)).convert("L"), dtype=np.float32)
    b = np.asarray(img_b.crop((x1, y1, x2, y2)).convert("L"), dtype=np.float32)
    delta = np.abs(a - b)
    return float(np.mean(delta)), int(np.sum(delta > pixel_threshold))


class DuplexBrowserNode:
    """Pure I/O browser worker: streams CDP frames up, executes atomic commands down."""

    def __init__(
        self,
        *,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        headless: bool = True,
        min_frame_push_interval_ms: float = 90.0,
        dual_hud: bool = False,
    ) -> None:
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.headless = headless
        self.min_frame_push_interval_ms = min_frame_push_interval_ms
        self.dual_hud = dual_hud

        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._screencast: Optional[ScreencastEngine] = None
        self._recorder: Optional[VideoRecorder] = None

        self._ws: Any = None
        self._ws_send_lock = asyncio.Lock()
        self._frame_queue: asyncio.Queue[FrameRecord] = asyncio.Queue(maxsize=4)
        self._last_pushed_frame_id = 0
        self._last_push_ts = 0.0
        self._frames_pushed = 0
        self._directive_seq = 0
        self._audio_chunk_seq = 0

        self._current_action_task: Optional[asyncio.Task] = None
        self._done_event = asyncio.Event()
        self._outcome = "disconnected"
        self._summary = ""
        self._steps: list[DuplexStepTrace] = []
        self._stale_frame_events = 0
        self._last_dual_panel: Optional[DualPanelInfo] = None
        self._initial_url: str = ""
        # FlashCUA client-side clock, pointer, held keys, and last acted cmd tracking
        self._clock_origin: float = time.perf_counter()
        self._pointer_px: tuple[float, float] = (viewport_width / 2.0, viewport_height / 2.0)
        self._held_keys: set[str] = set()
        self._last_acted_cmd_id: int = 0

    @property
    def page(self) -> Page:
        assert self._page is not None
        return self._page

    async def start_browser(
        self,
        initial_url: str,
        *,
        record_video: bool = True,
        pinned_goal: str = "",
    ) -> None:
        self._pw = await async_playwright().start()
        try:
            self._browser = await self._pw.chromium.launch(channel="chrome", headless=self.headless)
        except Exception:
            self._browser = await self._pw.chromium.launch(headless=self.headless)

        self._context = await self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
            device_scale_factor=1,
        )
        self._page = await self._context.new_page()
        self._screencast = ScreencastEngine(
            self._page,
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
        )
        await self._screencast.start()

        if record_video:
            self._recorder = VideoRecorder(
                width=self.viewport_width,
                height=self.viewport_height,
                pinned_goal=pinned_goal,
                dual_mode=self.dual_hud,
            )
            self._recorder.start()
            self._screencast.add_frame_listener(self._recorder.on_frame)

        self._initial_url = initial_url
        self._screencast.add_frame_listener(self._enqueue_frame)
        self._set_hud("GOTO", f"打开初始页面：{initial_url}", "建立 CDP Screencast 与 WebSocket 双工流...")
        await self._page.goto(initial_url, wait_until="domcontentloaded")
        await self._screencast.wait_for_settle(min_wait_ms=100, quiet_ms=220, max_wait_ms=4000)
        f = await self._screencast.capture_frame()
        self._enqueue_frame(f)

    async def close_browser(self, output_mp4: Optional[Path | str] = None) -> Optional[Path]:
        saved: Optional[Path] = None
        if self._recorder is not None:
            if self._screencast is not None:
                self._screencast.remove_frame_listener(self._recorder.on_frame)
            if output_mp4 is not None:
                saved = self._recorder.export_mp4(output_mp4, fps=15)
            else:
                self._recorder.stop()
            self._recorder = None
        if self._screencast is not None:
            self._screencast.remove_frame_listener(self._enqueue_frame)
            await self._screencast.stop()
            self._screencast = None
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None
        return saved

    def _enqueue_frame(self, rec: FrameRecord) -> None:
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self._frame_queue.put_nowait(rec)
        except asyncio.QueueFull:
            pass

    def _set_hud(
        self,
        badge: str,
        instruction: str,
        explanation: str = "",
        *,
        boxes: list[tuple] | None = None,
        clicks: list[tuple] | None = None,
        scroll_arrow: bool = False,
        ephemeral_ttl_sec: float = 0.0,
        dual: Optional[DualPanelInfo] = None,
    ) -> None:
        if self._recorder is not None:
            self._recorder.set_overlay(
                badge=badge,
                instruction=instruction,
                explanation=explanation,
                boxes=boxes,
                clicks=clicks,
                scroll_arrow=scroll_arrow,
                ephemeral_ttl_sec=ephemeral_ttl_sec,
                dual=dual,
            )

    async def _ws_send(self, msg_json: str) -> None:
        if self._ws is None:
            return
        async with self._ws_send_lock:
            await self._ws.send(msg_json)

    async def send_directive(self, text: str, *, is_initial_goal: bool = False) -> None:
        self._directive_seq += 1
        msg = UserDirectiveMessage(
            directive_id=self._directive_seq,
            text=text,
            is_initial_goal=is_initial_goal,
        )
        if self._recorder is not None and not is_initial_goal:
            self._recorder.set_pinned_goal(f"[干预] {text}")
        if not is_initial_goal:
            self._set_hud("SELF HEAL", f"中途干预：{text}", "")
        await self._ws_send(msg.model_dump_json())

    async def send_audio_chunk(
        self,
        pcm_f32: np.ndarray,
        *,
        sample_rate: int = 16000,
        speech_rms_threshold: float = 0.012,
        force_speech: bool = False,
    ) -> None:
        arr = np.asarray(pcm_f32, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.size == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(arr))))
        is_speech = force_speech or (rms >= speech_rms_threshold)
        self._audio_chunk_seq += 1
        msg = AudioChunkMessage(
            chunk_id=self._audio_chunk_seq,
            sample_rate=sample_rate,
            pcm_f32_b64=base64.b64encode(arr.tobytes()).decode("ascii"),
            rms=round(rms, 5),
            is_speech=is_speech,
        )
        if is_speech:
            self._set_hud("SELF HEAL", f"实时语音输入 chunk #{self._audio_chunk_seq}", f"rms={rms:.3f}")
        await self._ws_send(msg.model_dump_json())

    async def send_audio_file(self, wav_path: str | Path) -> None:
        from scipy.io import wavfile
        from scipy.signal import resample_poly

        sr, data = wavfile.read(str(wav_path))
        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            pcm = data.astype(np.float32) / max_val
        else:
            pcm = data.astype(np.float32)
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=-1)
        if sr != 16000:
            g = math.gcd(int(sr), 16000)
            pcm = resample_poly(pcm, 16000 // g, int(sr) // g).astype(np.float32)

        # Stream in 1-second chunks matching MiniCPM-o 4.5 TDM cadence
        chunk_samples = 16000
        for start in range(0, len(pcm), chunk_samples):
            if self._done_event.is_set():
                break
            seg = pcm[start : start + chunk_samples]
            await self.send_audio_chunk(seg, sample_rate=16000, force_speech=True)
            if start + chunk_samples < len(pcm):
                await asyncio.sleep(0.25)

    async def _upstream_mic_loop(self) -> None:
        import sounddevice as sd

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=8)

        def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            chunk = indata[:, 0].copy()
            loop.call_soon_threadsafe(lambda: q.put_nowait(chunk) if not q.full() else None)

        stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=16000,
            callback=_cb,
        )
        with stream:
            while not self._done_event.is_set():
                try:
                    chunk = await asyncio.wait_for(q.get(), timeout=0.5)
                    await self.send_audio_chunk(chunk, sample_rate=16000)
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break

    async def _query_viewport_meta(self) -> tuple[float, float]:
        try:
            meta = await self.page.evaluate(
                "() => [window.scrollY || 0, Math.max(0, document.documentElement.scrollHeight - window.innerHeight)]"
            )
            return float(meta[0]), float(meta[1])
        except Exception:
            return 0.0, 0.0

    async def _push_frame_msg(self, rec: FrameRecord) -> None:
        assert self._screencast is not None
        scroll_y, max_scroll_y = await self._query_viewport_meta()
        ptr_norm = [
            round((self._pointer_px[0] / max(1, self.viewport_width)) * 1000.0, 1),
            round((self._pointer_px[1] / max(1, self.viewport_height)) * 1000.0, 1),
        ]
        msg = FrameMessage(
            frame_id=rec.seq,
            ts=rec.ts,
            diff=round(rec.diff_from_prev, 3),
            inflight_network=self._screencast._active_network_count(),
            url=self.page.url,
            scroll_y=round(scroll_y, 1),
            max_scroll_y=round(max_scroll_y, 1),
            viewport_height=self.viewport_height,
            jpeg_b64=base64.b64encode(rec.jpeg_bytes).decode("ascii"),
            t_cap_ms=round((time.perf_counter() - self._clock_origin) * 1000.0, 2),
            last_acted_cmd_id=self._last_acted_cmd_id,
            pointer_norm=ptr_norm,
            held_keys=sorted(self._held_keys),
        )
        await self._ws_send(msg.model_dump_json())
        self._last_pushed_frame_id = rec.seq
        self._last_push_ts = time.perf_counter()
        self._frames_pushed += 1

    async def _upstream_frame_loop(self) -> None:
        assert self._screencast is not None
        last_inflight = -1
        while not self._done_event.is_set():
            try:
                rec = await asyncio.wait_for(self._frame_queue.get(), timeout=0.15)
                now = time.perf_counter()
                elapsed_ms = (now - self._last_push_ts) * 1000.0
                if elapsed_ms < self.min_frame_push_interval_ms and rec.diff_from_prev < 5.0:
                    continue
                await self._push_frame_msg(rec)
                last_inflight = self._screencast._active_network_count()
            except asyncio.TimeoutError:
                cur_inflight = self._screencast._active_network_count()
                latest = self._screencast.latest_frame
                if latest is not None and (
                    latest.seq > self._last_pushed_frame_id or (last_inflight > 0 and cur_inflight == 0)
                ):
                    await self._push_frame_msg(latest)
                last_inflight = cur_inflight
            except asyncio.CancelledError:
                break
            except Exception:
                break

    def _build_dual_overlays(
        self,
        cmd: CommandMessage,
        exec_frame_id: int,
    ) -> tuple[Optional[DualPanelInfo], list[tuple], list[tuple], Optional[bool]]:
        if cmd.model_a is None or cmd.model_b is None:
            return None, [], [], None

        a, b = cmd.model_a, cmd.model_b
        agreed = _check_agreement(a, b, self.viewport_width, self.viewport_height)

        boxes: list[tuple] = []
        clicks: list[tuple] = []
        for pred, color in ((a, COLOR_MODEL_A), (b, COLOR_MODEL_B)):
            if pred.action in ("click", "type"):
                px, py, box = self._resolve_point_and_box(pred.params)
                tag = f"[{pred.slot}:{pred.model_name}{'*' if pred.role == 'driver' else ''}]"
                if box:
                    boxes.append((*box, tag, color))
                clicks.append((px, py, tag, color))

        dual = DualPanelInfo(
            step_label=f"Step #{cmd.cmd_id:02d}  |  frame #{cmd.based_on_frame_id}→#{exec_frame_id}  |  主控={cmd.driver_name}",
            agreed=agreed,
            a_title=f"[A] {a.model_name} ({'主控' if a.role == 'driver' else '影子对比'})",
            a_latency=f"{a.vlm_ms:.0f} ms",
            a_action=_format_pred_action(a),
            a_thought=a.thought,
            b_title=f"[B] {b.model_name} ({'主控' if b.role == 'driver' else '影子对比'})",
            b_latency=f"{b.vlm_ms:.0f} ms",
            b_action=_format_pred_action(b),
            b_thought=b.thought,
        )
        self._last_dual_panel = dual
        return dual, boxes, clicks, agreed

    async def _execute_command(self, cmd: CommandMessage) -> None:
        assert self._screencast is not None
        t0 = time.perf_counter()
        exec_frame_id = self._screencast.frame_count
        if exec_frame_id > cmd.based_on_frame_id:
            self._stale_frame_events += 1

        pre_frame = self._screencast.latest_frame
        scroll_y_before, _ = await self._query_viewport_meta()

        dual_panel, dual_boxes, dual_clicks, agreed = self._build_dual_overlays(cmd, exec_frame_id)

        status = "ok"
        err = ""
        params = cmd.params or {}
        last_click_px: Optional[tuple[float, float]] = None
        last_click_norm: Optional[list[float]] = None
        batch_aborted_no_chg = False

        try:
            if cmd.action == "done":
                self._outcome = "done"
                self._summary = str(params.get("summary", cmd.thought))
                self._set_hud(
                    "ASSERT PASS",
                    f"AI 自主宣告完成：{self._summary}",
                    f"Memory: {cmd.memory}",
                    dual=dual_panel,
                )
                self._done_event.set()
            elif cmd.action == "fail":
                self._outcome = "fail"
                self._summary = str(params.get("reason", cmd.thought))
                self._set_hud(
                    "ASSERT FAIL",
                    f"AI 自主宣告失败：{self._summary}",
                    f"Memory: {cmd.memory}",
                    dual=dual_panel,
                )
                self._done_event.set()
            elif cmd.action == "click":
                px, py, box = self._resolve_point_and_box(params)
                last_click_px = (px, py)
                last_click_norm = [
                    round((px / self.viewport_width) * 1000.0, 1),
                    round((py / self.viewport_height) * 1000.0, 1),
                ]
                boxes = dual_boxes if dual_panel else ([(*box, f"cmd#{cmd.cmd_id}", COLOR_MODEL_A)] if box else None)
                clicks = dual_clicks if dual_panel else [(px, py, f"#{cmd.cmd_id} click", (239, 68, 68))]
                self._set_hud(
                    "CDP CLICK",
                    f"[{cmd.driver_name}] Cmd #{cmd.cmd_id} click({px:.0f}, {py:.0f}) | {cmd.thought}",
                    f"VLM {cmd.vlm_ms:.0f}ms | frame#{cmd.based_on_frame_id}→#{exec_frame_id} | Mem: {cmd.memory}",
                    boxes=boxes,
                    clicks=clicks,
                    ephemeral_ttl_sec=0.85,
                    dual=dual_panel,
                )
                await self._raw_cdp_click(px, py)
            elif cmd.action == "type":
                px, py, box = self._resolve_point_and_box(params)
                last_click_px = (px, py)
                last_click_norm = [
                    round((px / self.viewport_width) * 1000.0, 1),
                    round((py / self.viewport_height) * 1000.0, 1),
                ]
                text = str(params.get("text", ""))
                press_enter = bool(params.get("press_enter", False))
                boxes = dual_boxes if dual_panel else ([(*box, f"cmd#{cmd.cmd_id}", COLOR_MODEL_A)] if box else None)
                clicks = dual_clicks if dual_panel else [(px, py, f"#{cmd.cmd_id} type", (239, 68, 68))]
                self._set_hud(
                    "CDP CLICK",
                    f"Cmd #{cmd.cmd_id} type({text!r}) | {cmd.thought}",
                    f"VLM {cmd.vlm_ms:.0f}ms | Mem: {cmd.memory}",
                    boxes=boxes,
                    clicks=clicks,
                    ephemeral_ttl_sec=0.85,
                    dual=dual_panel,
                )
                await self._raw_cdp_click(px, py)
                await self.page.keyboard.press("Meta+a")
                await self.page.keyboard.press("Backspace")
                await self._screencast.cdp.send("Input.insertText", {"text": text})
                if press_enter:
                    await self.page.keyboard.press("Enter")
            elif cmd.action == "scroll":
                dy = float(params.get("delta_y", 400))
                dx = float(params.get("delta_x", 0))
                self._set_hud(
                    "SCROLL",
                    f"[{cmd.driver_name}] Cmd #{cmd.cmd_id} scroll(dy={dy:+.0f}) | {cmd.thought}",
                    f"VLM {cmd.vlm_ms:.0f}ms | frame#{cmd.based_on_frame_id}→#{exec_frame_id} | Mem: {cmd.memory}",
                    boxes=dual_boxes if dual_panel else None,
                    clicks=dual_clicks if dual_panel else None,
                    scroll_arrow=dy > 0,
                    ephemeral_ttl_sec=0.65,
                    dual=dual_panel,
                )
                await self._screencast.cdp.send(
                    "Input.dispatchMouseEvent",
                    {
                        "type": "mouseWheel",
                        "x": self.viewport_width / 2.0,
                        "y": self.viewport_height / 2.0,
                        "deltaX": dx,
                        "deltaY": dy,
                    },
                )
            elif cmd.action == "key":
                key = str(params.get("key", "Enter"))
                self._set_hud(
                    "CDP CLICK",
                    f"Cmd #{cmd.cmd_id} key({key}) | {cmd.thought}",
                    f"Mem: {cmd.memory}",
                    dual=dual_panel,
                )
                await self.page.keyboard.press(key)
            elif cmd.action == "batch":
                sub_actions = params.get("actions", [])
                boxes_all: list[tuple] = []
                clicks_all: list[tuple] = []
                scroll_any = False
                for idx, sub in enumerate(sub_actions, start=1):
                    sa = str(sub.get("action", "")).lower()
                    sp = sub.get("params") or {}
                    if sa in ("click", "double_click", "right_click", "hover", "type"):
                        px, py, box = self._resolve_point_and_box(sp)
                        if box:
                            boxes_all.append((*box, f"#{cmd.cmd_id}.{idx}", COLOR_MODEL_A))
                        clicks_all.append((px, py, f"#{cmd.cmd_id}.{idx}", (239, 68, 68)))
                    elif sa == "scroll" and float(sp.get("delta_y", sp.get("dy", 0))) > 0:
                        scroll_any = True

                self._set_hud(
                    "CDP CLICK",
                    f"[{cmd.driver_name}] Cmd #{cmd.cmd_id} batch({len(sub_actions)} ops) | {cmd.thought}",
                    f"VLM {cmd.vlm_ms:.0f}ms | frame#{cmd.based_on_frame_id}→#{exec_frame_id} | Mem: {cmd.memory}",
                    boxes=boxes_all or None,
                    clicks=clicks_all or None,
                    scroll_arrow=scroll_any,
                    ephemeral_ttl_sec=0.85,
                    dual=dual_panel,
                )
                consecutive_no_chg = 0
                sub_pre = pre_frame
                for idx, sub in enumerate(sub_actions, start=1):
                    sa = str(sub.get("action", "")).lower()
                    sp = sub.get("params") or {}
                    sub_click_px: Optional[tuple[float, float]] = None
                    if sa in ("click", "double_click", "right_click", "type"):
                        px, py, _ = self._resolve_point_and_box(sp)
                        sub_click_px = (px, py)
                        last_click_px = sub_click_px
                        last_click_norm = [
                            round((px / self.viewport_width) * 1000.0, 1),
                            round((py / self.viewport_height) * 1000.0, 1),
                        ]
                    await self._run_atomic_op(sa, sp)
                    await asyncio.sleep(0.055)
                    # Fail-fast guard: abort remaining batch ops if consecutive clicks produce zero visual effect
                    if sa in ("click", "double_click") and idx < len(sub_actions) and sub_pre is not None and sub_click_px is not None:
                        sub_post = await self._screencast.capture_frame()
                        g_diff, _ = frame_diff(sub_pre.thumb, sub_post.thumb)
                        _, roi_px = _local_roi_diff(sub_pre.image, sub_post.image, *sub_click_px)
                        if g_diff < 0.25 and roi_px < 12:
                            consecutive_no_chg += 1
                            if consecutive_no_chg >= 2:
                                err = f"batch_aborted at op #{idx}/{len(sub_actions)}: consecutive clicks caused no visual change"
                                batch_aborted_no_chg = True
                                break
                        else:
                            consecutive_no_chg = 0
                        sub_pre = sub_post
                    else:
                        consecutive_no_chg = 0
                        if idx < len(sub_actions):
                            sub_pre = self._screencast.latest_frame
            elif cmd.action in (
                "double_click",
                "right_click",
                "middle_click",
                "hover",
                "mousedown",
                "mouseup",
                "drag",
                "goto",
                "back",
                "keydown",
                "keyup",
                "type_stream",
            ):
                if cmd.action in ("double_click", "right_click", "middle_click") and (
                    "x" in params or "bbox" in params or "point" in params
                ):
                    px, py, _ = self._resolve_point_and_box(params)
                    last_click_px = (px, py)
                    last_click_norm = [
                        round((px / self.viewport_width) * 1000.0, 1),
                        round((py / self.viewport_height) * 1000.0, 1),
                    ]
                self._set_hud(
                    "CDP CLICK",
                    f"[{cmd.driver_name}] Cmd #{cmd.cmd_id} {cmd.action} | {cmd.thought}",
                    f"VLM {cmd.vlm_ms:.0f}ms | Mem: {cmd.memory}",
                    dual=dual_panel,
                )
                await self._run_atomic_op(cmd.action, params)
            elif cmd.action == "noop":
                self._set_hud(
                    "VLM SCAN",
                    f"[{cmd.driver_name}] Cmd #{cmd.cmd_id} noop! | {cmd.thought}",
                    f"VLM {cmd.vlm_ms:.0f}ms | Mem: {cmd.memory}",
                    dual=dual_panel,
                )
            elif cmd.action in ("point", "mark", "arrow", "note", "clear"):
                await self._run_overlay_op(cmd.action, params, cmd.driver_name)
            elif cmd.action == "wait":
                ms = max(100, min(2000, int(params.get("ms", 400))))
                self._set_hud(
                    "VLM SCAN",
                    f"Cmd #{cmd.cmd_id} wait({ms}ms) | {cmd.thought}",
                    f"Mem: {cmd.memory}",
                    dual=dual_panel,
                )
                await asyncio.sleep(ms / 1000.0)
            else:
                status = "error"
                err = f"Unknown action: {cmd.action}"
        except asyncio.CancelledError:
            status = "cancelled"
            err = "preempted by duplex cancel"
        except Exception as exc:
            status = "error"
            err = str(exc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._steps.append(
            DuplexStepTrace(
                cmd_id=cmd.cmd_id,
                action=cmd.action,
                params=params,
                thought=cmd.thought,
                memory=cmd.memory,
                based_on_frame_id=cmd.based_on_frame_id,
                executed_at_frame_id=exec_frame_id,
                vlm_ms=cmd.vlm_ms,
                action_ms=elapsed_ms,
                status=status,
                error=err,
                driver_name=cmd.driver_name,
                model_a=cmd.model_a,
                model_b=cmd.model_b,
                agreed=agreed,
            )
        )

        visual_diff = 0.0
        local_diff: Optional[float] = None
        local_changed_px: Optional[int] = None
        scroll_y_after = scroll_y_before
        max_scroll_y_after = 0.0
        done_at_ms = round((time.perf_counter() - self._clock_origin) * 1000.0, 2)
        if status == "ok" and cmd.action not in ("done", "fail", "point", "mark", "arrow", "note", "clear"):
            self._last_acted_cmd_id = max(self._last_acted_cmd_id, cmd.cmd_id)
            if cmd.action == "noop":
                await asyncio.sleep(0.03)
                post_frame = await self._screencast.capture_frame()
            else:
                await self._screencast.wait_for_settle(
                    since_ts=t0, min_wait_ms=45, quiet_ms=115, max_wait_ms=2200, wait_for_network=True
                )
                post_frame = await self._screencast.capture_frame()
            if pre_frame is not None:
                visual_diff, _ = frame_diff(pre_frame.thumb, post_frame.thumb)
                if last_click_px is not None:
                    if batch_aborted_no_chg:
                        local_diff = 0.0
                        local_changed_px = 0
                    else:
                        l_mean, l_px = _local_roi_diff(pre_frame.image, post_frame.image, *last_click_px)
                        local_diff = round(l_mean, 2)
                        local_changed_px = l_px
            scroll_y_after, max_scroll_y_after = await self._query_viewport_meta()
            await self._push_frame_msg(post_frame)

        ack = ActionAckMessage(
            cmd_id=cmd.cmd_id,
            action=cmd.action,
            status=status,  # type: ignore[arg-type]
            based_on_frame_id=cmd.based_on_frame_id,
            executed_at_frame_id=self._screencast.frame_count,
            elapsed_ms=round(elapsed_ms, 1),
            done_at_ms=done_at_ms,
            scroll_y_before=round(scroll_y_before, 1),
            scroll_y_after=round(scroll_y_after, 1),
            max_scroll_y_after=round(max_scroll_y_after, 1),
            visual_diff=round(visual_diff, 2),
            local_diff=local_diff,
            local_changed_px=local_changed_px,
            last_click_norm=last_click_norm,
            error=err,
        )
        await self._ws_send(ack.model_dump_json())

    def _resolve_point_and_box(
        self, params: dict[str, Any]
    ) -> tuple[float, float, Optional[tuple[int, int, int, int]]]:
        """Pure normalized [0..1000] -> viewport pixel mapping. ZERO DOM snapping."""
        bbox = params.get("bbox") or params.get("bbox_2d")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = (max(0.0, min(1000.0, float(v))) for v in bbox)
            px1 = int(round((x1 / 1000.0) * self.viewport_width))
            py1 = int(round((y1 / 1000.0) * self.viewport_height))
            px2 = int(round((x2 / 1000.0) * self.viewport_width))
            py2 = int(round((y2 / 1000.0) * self.viewport_height))
            return (px1 + px2) / 2.0, (py1 + py2) / 2.0, (px1, py1, px2, py2)

        if isinstance(bbox, (list, tuple)) and len(bbox) == 2:
            nx, ny = (max(0.0, min(1000.0, float(v))) for v in bbox)
            return (nx / 1000.0) * self.viewport_width, (ny / 1000.0) * self.viewport_height, None

        pt = params.get("point") or params.get("coord") or params.get("coordinate")
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            nx, ny = (max(0.0, min(1000.0, float(v))) for v in pt)
            return (nx / 1000.0) * self.viewport_width, (ny / 1000.0) * self.viewport_height, None

        if "x" in params and "y" in params:
            nx = max(0.0, min(1000.0, float(params["x"])))
            ny = max(0.0, min(1000.0, float(params["y"])))
            return (nx / 1000.0) * self.viewport_width, (ny / 1000.0) * self.viewport_height, None

        raise ValueError(f"Missing valid click coordinates in params: {params!r}")

    async def _run_overlay_op(self, op: str, params: dict[str, Any], driver_name: str) -> None:
        if op == "clear":
            self._set_hud("VLM SCAN", f"[{driver_name}] clear overlays", "")
            return
        if op == "point":
            px, py, _ = self._resolve_point_and_box(params)
            self._set_hud(
                "VLM SCAN",
                f"[{driver_name}] point({px:.0f}, {py:.0f})",
                "",
                clicks=[(px, py, "point", (59, 130, 246))],
                ephemeral_ttl_sec=3.0,
            )
            return
        if op in ("mark", "arrow"):
            _, _, box = self._resolve_point_and_box(params)
            self._set_hud(
                "VLM SCAN",
                f"[{driver_name}] {op}",
                "",
                boxes=[(*box, op, (59, 130, 246))] if box else None,
                ephemeral_ttl_sec=3.0,
            )
            return
        if op == "note":
            px, py, _ = self._resolve_point_and_box(params)
            txt = str(params.get("text", ""))
            self._set_hud(
                "VLM SCAN",
                f"[{driver_name}] note: {txt}",
                "",
                clicks=[(px, py, txt[:24], (16, 185, 129))],
                ephemeral_ttl_sec=4.0,
            )

    async def _run_atomic_op(self, op: str, params: dict[str, Any]) -> None:
        assert self._screencast is not None
        cdp = self._screencast.cdp
        if op == "click":
            if "x" in params or "bbox" in params or "point" in params:
                px, py, _ = self._resolve_point_and_box(params)
            else:
                px, py = self._pointer_px
            await self._raw_cdp_click(px, py)
        elif op == "double_click":
            if "x" in params or "bbox" in params or "point" in params:
                px, py, _ = self._resolve_point_and_box(params)
            else:
                px, py = self._pointer_px
            await self._raw_cdp_click(px, py, click_count=2)
        elif op == "right_click":
            if "x" in params or "bbox" in params or "point" in params:
                px, py, _ = self._resolve_point_and_box(params)
            else:
                px, py = self._pointer_px
            await self._raw_cdp_click(px, py, button="right")
        elif op == "middle_click":
            if "x" in params or "bbox" in params or "point" in params:
                px, py, _ = self._resolve_point_and_box(params)
            else:
                px, py = self._pointer_px
            await self._raw_cdp_click(px, py, button="middle")
        elif op == "hover":
            px, py, _ = self._resolve_point_and_box(params)
            self._pointer_px = (px, py)
            await cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
        elif op == "mousedown":
            if "x" in params or "bbox" in params or "point" in params:
                px, py, _ = self._resolve_point_and_box(params)
            else:
                px, py = self._pointer_px
            self._pointer_px = (px, py)
            await cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
            await cdp.send(
                "Input.dispatchMouseEvent",
                {"type": "mousePressed", "x": px, "y": py, "button": "left", "clickCount": 1},
            )
            self._held_keys.add("mouse")
        elif op == "mouseup":
            if "x" in params or "bbox" in params or "point" in params:
                px, py, _ = self._resolve_point_and_box(params)
            else:
                px, py = self._pointer_px
            self._pointer_px = (px, py)
            await cdp.send(
                "Input.dispatchMouseEvent",
                {"type": "mouseReleased", "x": px, "y": py, "button": "left", "clickCount": 1},
            )
            self._held_keys.discard("mouse")
        elif op == "drag":
            fr = params.get("from", [500, 500])
            to = params.get("to", [500, 500])
            x1, y1 = (float(fr[0]) / 1000.0) * self.viewport_width, (float(fr[1]) / 1000.0) * self.viewport_height
            x2, y2 = (float(to[0]) / 1000.0) * self.viewport_width, (float(to[1]) / 1000.0) * self.viewport_height
            await cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x1, "y": y1})
            await cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x1, "y": y1, "button": "left", "clickCount": 1})
            for step in range(1, 6):
                t = step / 5.0
                await cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x1 + (x2 - x1) * t, "y": y1 + (y2 - y1) * t})
                await asyncio.sleep(0.015)
            await cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x2, "y": y2, "button": "left", "clickCount": 1})
            self._pointer_px = (x2, y2)
        elif op == "type":
            px, py, _ = self._resolve_point_and_box(params)
            await self._raw_cdp_click(px, py)
            await self.page.keyboard.press("Meta+a")
            await self.page.keyboard.press("Backspace")
            await cdp.send("Input.insertText", {"text": str(params.get("text", ""))})
            if bool(params.get("press_enter", params.get("enter", False))):
                await self.page.keyboard.press("Enter")
        elif op == "type_stream":
            text = str(params.get("text", ""))
            if text:
                await cdp.send("Input.insertText", {"text": text})
        elif op == "key":
            await self.page.keyboard.press(str(params.get("key", "Enter")))
        elif op == "keydown":
            for k in params.get("keys") or []:
                await self.page.keyboard.down(str(k))
                self._held_keys.add(str(k))
        elif op == "keyup":
            keys = params.get("keys") or list(self._held_keys)
            for k in keys:
                if str(k) == "mouse":
                    await cdp.send(
                        "Input.dispatchMouseEvent",
                        {
                            "type": "mouseReleased",
                            "x": self._pointer_px[0],
                            "y": self._pointer_px[1],
                            "button": "left",
                            "clickCount": 1,
                        },
                    )
                else:
                    await self.page.keyboard.up(str(k))
                self._held_keys.discard(str(k))
        elif op == "scroll":
            sx = (
                (float(params["x"]) / 1000.0) * self.viewport_width
                if "x" in params
                else self.viewport_width / 2.0
            )
            sy = (
                (float(params["y"]) / 1000.0) * self.viewport_height
                if "y" in params
                else self.viewport_height / 2.0
            )
            await cdp.send(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseWheel",
                    "x": sx,
                    "y": sy,
                    "deltaX": float(params.get("delta_x", params.get("dx", 0))),
                    "deltaY": float(params.get("delta_y", params.get("dy", 500))),
                },
            )
        elif op == "goto":
            url = str(params.get("url", ""))
            if url:
                await self.page.goto(url, wait_until="domcontentloaded")
        elif op == "back":
            can_go_back = await self._can_safely_go_back()
            if not can_go_back:
                raise RuntimeError("already at initial page; cannot go back")
            await self.page.go_back(wait_until="domcontentloaded")
        elif op == "noop":
            return
        elif op == "wait":
            ms = max(100, min(2000, int(params.get("ms", 350))))
            await asyncio.sleep(ms / 1000.0)
        else:
            raise ValueError(f"Unknown atomic op: {op}")

    async def _can_safely_go_back(self) -> bool:
        """Prevent browser 'back' from escaping into Playwright's initial about:blank tab entry."""
        try:
            prev_url = await self.page.evaluate(
                """() => {
                    if (window.navigation && typeof window.navigation.entries === 'function' && window.navigation.currentEntry) {
                        const idx = window.navigation.currentEntry.index;
                        if (idx <= 0) return null;
                        const prev = window.navigation.entries()[idx - 1];
                        return prev ? (prev.url || '') : null;
                    }
                    return window.history.length > 2 ? '__history__' : null;
                }"""
            )
            if not prev_url or prev_url == "about:blank":
                return False
            return True
        except Exception:
            return self.page.url != self._initial_url

    async def _raw_cdp_click(self, px: float, py: float, *, button: str = "left", click_count: int = 1) -> None:
        assert self._screencast is not None
        self._pointer_px = (px, py)
        cdp = self._screencast.cdp
        await cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
        await cdp.send(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": px, "y": py, "button": button, "clickCount": click_count},
        )
        await cdp.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": px, "y": py, "button": button, "clickCount": click_count},
        )

    async def _downstream_command_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                data = json.loads(raw)
                mtype = data.get("type")
                if mtype == "stream_op":
                    sop = StreamOpMessage(**data)
                    try:
                        await self._run_atomic_op(sop.action, sop.params)
                    except Exception:
                        pass
                elif mtype == "command":
                    cmd = CommandMessage(**data)
                    if self._current_action_task and not self._current_action_task.done():
                        self._current_action_task.cancel()
                    self._current_action_task = asyncio.create_task(self._execute_command(cmd))
                elif mtype == "cancel":
                    cancel = CancelMessage(**data)
                    if self._current_action_task and not self._current_action_task.done():
                        self._current_action_task.cancel()
                    self._set_hud("SELF HEAL", f"双工中断：{cancel.reason}", "正在取消进行中的动作...")
                elif mtype == "agent_state":
                    st = AgentStateMessage(**data)
                    if st.phase == "observing":
                        kv_info = f"KV={st.kv_tokens}tok | listen={st.listen_count}" if st.kv_tokens else ""
                        self._set_hud(
                            "VLM SCAN",
                            f"[{st.model_a_name}] 持续流式观测（帧 #{st.based_on_frame_id}）{st.thought}",
                            f"{kv_info} | 记忆：{st.memory or '(观察中)'}",
                        )
                    elif st.phase == "thinking":
                        if st.model_b_name:
                            # Keep previous dual column context visible while marking next step thinking
                            prev = self._last_dual_panel
                            thinking_dual = DualPanelInfo(
                                step_label=f"Step #{st.step:02d} 双模型同帧推理中（基于帧 #{st.based_on_frame_id}）",
                                agreed=None,
                                a_title=f"[A] {st.model_a_name}",
                                a_latency=prev.a_latency if prev else "...",
                                a_action=prev.a_action if prev else "waiting...",
                                a_thought=prev.a_thought if prev else "正在推理当前画面...",
                                b_title=f"[B] {st.model_b_name}",
                                b_latency=prev.b_latency if prev else "...",
                                b_action=prev.b_action if prev else "waiting...",
                                b_thought=prev.b_thought if prev else "正在推理当前画面...",
                            )
                            self._set_hud("DUAL COMPARE", f"Step #{st.step} 双模型推理中", dual=thinking_dual)
                        else:
                            kv_tag = f" | KV={st.kv_tokens}tok" if st.kv_tokens else ""
                            self._set_hud(
                                "VLM SCAN",
                                f"[{st.model_a_name}] Step #{st.step} 思考中（基于帧 #{st.based_on_frame_id}{kv_tag}）",
                                f"当前记忆：{st.memory or '(初始观测)'}",
                            )
                    elif st.phase == "failed" and not self._done_event.is_set():
                        self._outcome = "max_steps" if "max_steps" in st.detail else "fail"
                        self._summary = st.detail or st.thought
                        self._set_hud("ASSERT FAIL", f"结束：{self._summary}", f"Mem: {st.memory}", dual=self._last_dual_panel)
                        self._done_event.set()
        except websockets.ConnectionClosed:
            if not self._done_event.is_set():
                self._done_event.set()

    async def run_session(
        self,
        ws_url: str,
        *,
        initial_goal: str,
        scheduled_directives: list[tuple[float, str]] | None = None,
        scheduled_audio: list[tuple[float, str]] | None = None,
        enable_mic: bool = False,
        timeout_sec: float = 240.0,
    ) -> DuplexSessionResult:
        t0 = time.perf_counter()
        self._done_event.clear()
        self._steps.clear()
        self._frames_pushed = 0
        self._stale_frame_events = 0
        self._last_dual_panel = None

        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
            self._ws = ws
            hello = HelloMessage(
                viewport_width=self.viewport_width,
                viewport_height=self.viewport_height,
                url=self.page.url,
            )
            await self._ws_send(hello.model_dump_json())

            if self._screencast and self._screencast.latest_frame:
                await self._push_frame_msg(self._screencast.latest_frame)

            up_task = asyncio.create_task(self._upstream_frame_loop())
            down_task = asyncio.create_task(self._downstream_command_loop())
            directive_tasks: list[asyncio.Task] = []

            await self.send_directive(initial_goal, is_initial_goal=True)

            if scheduled_directives:
                for delay_s, text in scheduled_directives:
                    async def _delayed(d: float, txt: str) -> None:
                        await asyncio.sleep(d)
                        if not self._done_event.is_set():
                            await self.send_directive(txt, is_initial_goal=False)
                    directive_tasks.append(asyncio.create_task(_delayed(delay_s, text)))

            if scheduled_audio:
                for delay_s, wav_path in scheduled_audio:
                    async def _delayed_audio(d: float, wp: str) -> None:
                        await asyncio.sleep(d)
                        if not self._done_event.is_set():
                            await self.send_audio_file(wp)
                    directive_tasks.append(asyncio.create_task(_delayed_audio(delay_s, wav_path)))

            if enable_mic:
                directive_tasks.append(asyncio.create_task(self._upstream_mic_loop()))

            try:
                await asyncio.wait_for(self._done_event.wait(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                self._outcome = "timeout"
                self._summary = f"Session timed out after {timeout_sec:.0f}s"
            finally:
                for dt in directive_tasks:
                    dt.cancel()
                if self._current_action_task and not self._current_action_task.done():
                    self._current_action_task.cancel()
                up_task.cancel()
                down_task.cancel()
                await asyncio.gather(up_task, down_task, *directive_tasks, return_exceptions=True)
                self._ws = None

        return DuplexSessionResult(
            outcome=self._outcome,
            summary=self._summary,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            steps=list(self._steps),
            frames_pushed=self._frames_pushed,
            stale_frame_events=self._stale_frame_events,
        )
