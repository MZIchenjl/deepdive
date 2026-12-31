"""Real-time annotated MP4 process recorder with single-model and dual-model split HUD."""

from __future__ import annotations

import io
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from .screencast import FrameRecord

HUD_HEIGHT = 76  # Compact single-model bottom bar (even dims for H.264)
DUAL_HUD_HEIGHT = 152  # Dual-model side-by-side comparison bottom bar
GOAL_BAR_HEIGHT = 44  # High-contrast target goal strip inside the bottom HUD (even dims for H.264)
TOP_PIN_HEIGHT = GOAL_BAR_HEIGHT  # Backward-compatible alias

COLOR_MODEL_A = (14, 165, 233)  # Cyan-blue for Model A
COLOR_MODEL_B = (245, 158, 11)  # Amber-orange for Model B

BADGE_COLORS: dict[str, tuple[int, int, int]] = {
    "GOTO": (100, 116, 139),
    "VLM SCAN": (59, 130, 246),
    "CROP VERIFY": (139, 92, 246),
    "CDP CLICK": (239, 68, 68),
    "SCROLL": (14, 165, 233),
    "FAST PATH": (16, 185, 129),
    "SELF HEAL": (245, 158, 11),
    "ASSERT PASS": (16, 185, 129),
    "ASSERT FAIL": (239, 68, 68),
    "DUAL COMPARE": (99, 102, 241),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class DualPanelInfo:
    """Side-by-side telemetry for Model A vs Model B rendered in the bottom HUD."""

    step_label: str
    agreed: Optional[bool]  # True=AGREE, False=DIVERGE, None=THINKING
    a_title: str
    a_latency: str
    a_action: str
    a_thought: str
    b_title: str
    b_latency: str
    b_action: str
    b_thought: str


@dataclass
class OverlayState:
    badge: str
    instruction: str
    explanation: str = ""
    # (x1, y1, x2, y2, label, rgb_color)
    boxes: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = field(default_factory=list)
    # (px, py, label, rgb_color)
    clicks: list[tuple[float, float, str, tuple[int, int, int]]] = field(default_factory=list)
    scroll_arrow: bool = False
    ephemeral_ttl_sec: float = 0.0
    dual: Optional[DualPanelInfo] = None


@dataclass
class _OverlayEvent:
    ts: float
    state: OverlayState


class VideoRecorder:
    """Captures live CDP screencast frames + timestamped HUD explanations and encodes MP4."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 800,
        *,
        pinned_goal: str = "",
        dual_mode: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.dual_mode = dual_mode
        self._frames: list[tuple[float, bytes]] = []
        self._overlays: list[_OverlayEvent] = []
        self._pinned_events: list[tuple[float, str]] = []
        self._initial_pinned_goal = pinned_goal
        self._start_ts: Optional[float] = None
        self._end_ts: Optional[float] = None
        self._active = False

        self._font_badge = _load_font(14)
        self._font_title = _load_font(19)
        self._font_detail = _load_font(14)
        self._font_label = _load_font(13)
        self._font_timer = _load_font(17)
        self._font_pin = _load_font(18)
        self._font_col_head = _load_font(15)
        self._font_col_act = _load_font(14)
        self._font_col_thought = _load_font(13)

    def start(self, initial_frame: Optional[FrameRecord] = None) -> None:
        self._frames.clear()
        self._overlays.clear()
        self._pinned_events.clear()
        now = time.perf_counter()
        self._start_ts = now
        self._end_ts = now
        self._active = True
        if self._initial_pinned_goal:
            self._pinned_events.append((now, self._initial_pinned_goal))
        if initial_frame is not None:
            self._frames.append((now, initial_frame.jpeg_bytes))

    def set_pinned_goal(self, text: str) -> None:
        now = time.perf_counter()
        self._pinned_events.append((now, text))
        if self._active:
            self._end_ts = max(self._end_ts or now, now)

    def stop(self) -> None:
        if self._active:
            self._end_ts = time.perf_counter()
            self._active = False

    def on_frame(self, rec: FrameRecord) -> None:
        if not self._active:
            return
        self._frames.append((rec.ts, rec.jpeg_bytes))
        self._end_ts = max(self._end_ts or rec.ts, rec.ts)

    def set_overlay(
        self,
        *,
        badge: str,
        instruction: str,
        explanation: str = "",
        boxes: list[tuple] | None = None,
        clicks: list[tuple] | None = None,
        scroll_arrow: bool = False,
        ephemeral_ttl_sec: float = 0.0,
        dual: Optional[DualPanelInfo] = None,
    ) -> None:
        if not self._active:
            return
        if dual is not None:
            self.dual_mode = True
        norm_boxes: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []
        for b in boxes or []:
            if len(b) == 6:
                norm_boxes.append(b)
            else:
                norm_boxes.append((b[0], b[1], b[2], b[3], b[4], COLOR_MODEL_A))

        norm_clicks: list[tuple[float, float, str, tuple[int, int, int]]] = []
        for c in clicks or []:
            if len(c) == 4:
                norm_clicks.append(c)
            else:
                norm_clicks.append((c[0], c[1], c[2], (239, 68, 68)))

        now = time.perf_counter()
        self._overlays.append(
            _OverlayEvent(
                ts=now,
                state=OverlayState(
                    badge=badge,
                    instruction=instruction,
                    explanation=explanation,
                    boxes=norm_boxes,
                    clicks=norm_clicks,
                    scroll_arrow=scroll_arrow,
                    ephemeral_ttl_sec=ephemeral_ttl_sec,
                    dual=dual,
                ),
            )
        )
        self._end_ts = max(self._end_ts or now, now)

    def _render_canvas(
        self,
        viewport_img: Image.Image,
        overlay: Optional[OverlayState],
        overlay_age_sec: float,
        elapsed_sec: float,
        pinned_goal: str = "",
        has_goal_bar: bool = False,
        has_top_bar: Optional[bool] = None,
        hud_h: int = HUD_HEIGHT,
    ) -> Image.Image:
        show_goal_bar = has_goal_bar if has_top_bar is None else bool(has_top_bar)
        goal_h = GOAL_BAR_HEIGHT if show_goal_bar else 0
        out_h = self.height + goal_h + hud_h
        canvas = Image.new("RGB", (self.width, out_h), (15, 23, 42))
        if viewport_img.size != (self.width, self.height):
            viewport_img = viewport_img.resize((self.width, self.height), Image.Resampling.BILINEAR)
        canvas.paste(viewport_img, (0, 0))

        draw = ImageDraw.Draw(canvas)

        # Draw on-viewport visual overlays (supports multiple colored model boxes & crosshairs)
        if overlay is not None:
            show_ephemeral = (overlay.ephemeral_ttl_sec <= 0.0) or (overlay_age_sec <= overlay.ephemeral_ttl_sec)
            if show_ephemeral:
                for idx, (x1, y1, x2, y2, lbl, rgb) in enumerate(overlay.boxes):
                    draw.rectangle((x1, y1, x2, y2), outline=rgb, width=4)
                    if lbl:
                        # Offset second model label to bottom of box if overlapping
                        tw = int(draw.textlength(lbl, font=self._font_label))
                        bx = max(4, min(self.width - tw - 18, x1))
                        by = max(4, y1 - 24) if idx == 0 else min(self.height - 24, y2 + 4)
                        draw.rounded_rectangle((bx, by, bx + tw + 14, by + 21), radius=5, fill=rgb)
                        draw.text((bx + 7, by + 3), lbl, fill=(255, 255, 255), font=self._font_label)

                for idx, (px, py, lbl, rgb) in enumerate(overlay.clicks):
                    draw.ellipse((px - 22, py - 22, px + 22, py + 22), outline=rgb, width=2)
                    draw.ellipse((px - 12, py - 12, px + 12, py + 12), outline=rgb, width=4)
                    draw.line((px - 26, py, px + 26, py), fill=rgb, width=3)
                    draw.line((px, py - 26, px, py + 26), fill=rgb, width=3)
                    if lbl:
                        tw = int(draw.textlength(lbl, font=self._font_label))
                        lx = min(self.width - tw - 20, max(8, int(px + 20)))
                        ly = max(8, int(py - 26)) if idx == 0 else min(self.height - 26, int(py + 10))
                        draw.rounded_rectangle((lx, ly, lx + tw + 14, ly + 21), radius=5, fill=rgb)
                        draw.text((lx + 7, ly + 3), lbl, fill=(255, 255, 255), font=self._font_label)

                if overlay.scroll_arrow:
                    cx = self.width - 42
                    cy = self.height // 2
                    draw.rounded_rectangle((cx - 22, cy - 42, cx + 22, cy + 42), radius=12, fill=(14, 165, 233))
                    draw.line((cx, cy - 22, cx, cy + 18), fill=(255, 255, 255), width=5)
                    draw.polygon([(cx - 12, cy + 10), (cx + 12, cy + 10), (cx, cy + 26)], fill=(255, 255, 255))

        # Bottom HUD panel: optional prominent Goal strip + telemetry/status HUD
        hud_top = self.height
        if show_goal_bar:
            self._draw_goal_bar(draw, hud_top, goal_h, pinned_goal)

        y0 = hud_top + goal_h
        draw.rectangle((0, y0, self.width, out_h), fill=(15, 23, 42))
        draw.line((0, y0, self.width, y0), fill=(51, 65, 85), width=2 if not show_goal_bar else 1)

        mins = int(elapsed_sec // 60)
        secs = elapsed_sec % 60
        clock = f"{mins:02d}:{secs:04.1f}"

        if overlay is not None and overlay.dual is not None and hud_h >= DUAL_HUD_HEIGHT:
            self._draw_dual_hud(draw, y0, out_h, overlay.dual, clock)
        else:
            self._draw_single_hud(draw, y0, overlay, clock)

        return canvas

    def _draw_goal_bar(
        self,
        draw: ImageDraw.ImageDraw,
        y_top: int,
        bar_h: int,
        pinned_goal: str,
    ) -> None:
        raw = (pinned_goal or "").strip()
        is_override = raw.startswith("[干预]")
        label = "干预" if is_override else "目标"
        body = raw[len("[干预]") :].strip() if is_override else raw
        accent = (245, 158, 11) if is_override else (56, 189, 248)
        pill_bg = (217, 119, 6) if is_override else (2, 132, 199)
        text_rgb = (254, 240, 138) if is_override else (255, 255, 255)

        draw.rectangle((0, y_top, self.width, y_top + bar_h), fill=(11, 18, 32))
        draw.line((0, y_top, self.width, y_top), fill=accent, width=2)

        pw = max(56, int(draw.textlength(label, font=self._font_badge)) + 20)
        px1, py1 = 18, y_top + (bar_h - 26) // 2
        draw.rounded_rectangle((px1, py1, px1 + pw, py1 + 26), radius=6, fill=pill_bg)
        tw = int(draw.textlength(label, font=self._font_badge))
        draw.text((px1 + (pw - tw) // 2, py1 + 5), label, fill=(255, 255, 255), font=self._font_badge)

        text_x = px1 + pw + 14
        max_w = self.width - text_x - 20
        pin_fit = _truncate_to_width(draw, body, self._font_pin, max_w)
        draw.text((text_x, y_top + (bar_h - 20) // 2), pin_fit, fill=text_rgb, font=self._font_pin)

    def _draw_single_hud(
        self,
        draw: ImageDraw.ImageDraw,
        y0: int,
        overlay: Optional[OverlayState],
        clock: str,
    ) -> None:
        badge_text = overlay.badge if overlay else "READY"
        badge_rgb = BADGE_COLORS.get(badge_text, (71, 85, 105))
        bw = max(96, int(draw.textlength(badge_text, font=self._font_badge)) + 22)
        draw.rounded_rectangle((18, y0 + 12, 18 + bw, y0 + 38), radius=7, fill=badge_rgb)
        draw.text((29, y0 + 18), badge_text, fill=(255, 255, 255), font=self._font_badge)

        instr = overlay.instruction if overlay else "DeepDive"
        expl = overlay.explanation if overlay else ""
        text_x = 18 + bw + 14
        max_w = self.width - text_x - 110
        draw.text((text_x, y0 + 13), _truncate_to_width(draw, instr, self._font_col_head, max_w), fill=(248, 250, 252), font=self._font_col_head)
        if expl:
            draw.text((20, y0 + 47), _truncate_to_width(draw, expl, self._font_detail, self.width - 130), fill=(148, 163, 184), font=self._font_detail)

        cw = int(draw.textlength(clock, font=self._font_timer))
        draw.text((self.width - cw - 20, y0 + 14), clock, fill=(56, 189, 248), font=self._font_timer)

    def _draw_dual_hud(
        self,
        draw: ImageDraw.ImageDraw,
        y0: int,
        out_h: int,
        dual: DualPanelInfo,
        clock: str,
    ) -> None:
        # Top status bar of dual HUD (34px)
        bar_h = 34
        draw.rectangle((0, y0, self.width, y0 + bar_h), fill=(11, 18, 32))
        draw.line((0, y0 + bar_h, self.width, y0 + bar_h), fill=(51, 65, 85), width=1)
        draw.text((18, y0 + 8), dual.step_label, fill=(226, 232, 240), font=self._font_col_head)

        if dual.agreed is True:
            ag_txt, ag_rgb = "一致 AGREE", (16, 185, 129)
        elif dual.agreed is False:
            ag_txt, ag_rgb = "分歧 DIVERGE", (239, 68, 68)
        else:
            ag_txt, ag_rgb = "双模型推理中...", (99, 102, 241)

        aw = int(draw.textlength(ag_txt, font=self._font_label)) + 20
        ax = self.width // 2 - aw // 2
        draw.rounded_rectangle((ax, y0 + 5, ax + aw, y0 + 28), radius=6, fill=ag_rgb)
        draw.text((ax + 10, y0 + 9), ag_txt, fill=(255, 255, 255), font=self._font_label)

        cw = int(draw.textlength(clock, font=self._font_timer))
        draw.text((self.width - cw - 20, y0 + 7), clock, fill=(56, 189, 248), font=self._font_timer)

        # Center vertical divider between Model A (left) and Model B (right)
        mid = self.width // 2
        cy = y0 + bar_h
        draw.line((mid, cy, mid, out_h), fill=(51, 65, 85), width=2)

        def draw_col(x_left: int, col_w: int, accent: tuple[int, int, int], title: str, latency: str, action: str, thought: str) -> None:
            # Accent strip on left edge of column
            draw.rectangle((x_left, cy + 8, x_left + 5, out_h - 10), fill=accent)
            tx = x_left + 14
            # Header + latency pill
            draw.text((tx, cy + 10), _truncate_to_width(draw, title, self._font_col_head, col_w - 130), fill=accent, font=self._font_col_head)
            if latency:
                lw = int(draw.textlength(latency, font=self._font_label)) + 16
                lx = x_left + col_w - lw - 10
                draw.rounded_rectangle((lx, cy + 8, lx + lw, cy + 30), radius=6, fill=(30, 41, 59))
                draw.text((lx + 8, cy + 12), latency, fill=(248, 250, 252), font=self._font_label)

            # Action line
            act_fit = _truncate_to_width(draw, action, self._font_col_act, col_w - 26)
            draw.text((tx, cy + 38), act_fit, fill=(248, 250, 252), font=self._font_col_act)

            # Thought line (wrap cleanly into up to 2 short lines)
            th_lines = _wrap_lines(draw, thought, self._font_col_thought, col_w - 26, max_lines=2)
            for li, line in enumerate(th_lines):
                draw.text((tx, cy + 64 + li * 20), line, fill=(148, 163, 184), font=self._font_col_thought)

        draw_col(10, mid - 18, COLOR_MODEL_A, dual.a_title, dual.a_latency, dual.a_action, dual.a_thought)
        draw_col(mid + 10, mid - 18, COLOR_MODEL_B, dual.b_title, dual.b_latency, dual.b_action, dual.b_thought)

    def export_mp4(
        self,
        output_path: Path | str,
        *,
        fps: int = 15,
        hold_end_sec: float = 1.8,
    ) -> Path:
        """Render timeline at 1.0x real-time speed and encode H.264 MP4 via ffmpeg."""
        self.stop()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if not self._frames:
            raise RuntimeError("No frames recorded; cannot export MP4.")

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg not found in PATH.")

        t_start = self._start_ts if self._start_ts is not None else self._frames[0][0]
        t_end = (self._end_ts if self._end_ts is not None else self._frames[-1][0]) + hold_end_sec
        duration = max(0.5, t_end - t_start)
        total_out_frames = max(1, int(round(duration * fps)))

        has_goal_bar = bool(self._pinned_events)
        hud_h = DUAL_HUD_HEIGHT if self.dual_mode else HUD_HEIGHT
        out_h = self.height + (GOAL_BAR_HEIGHT if has_goal_bar else 0) + hud_h
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{out_h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        f_idx = 0
        o_idx = -1
        p_idx = -1
        cached_frame_idx = -1
        cached_img: Optional[Image.Image] = None

        try:
            for i in range(total_out_frames):
                t = t_start + i / float(fps)
                while f_idx + 1 < len(self._frames) and self._frames[f_idx + 1][0] <= t:
                    f_idx += 1
                while o_idx + 1 < len(self._overlays) and self._overlays[o_idx + 1].ts <= t:
                    o_idx += 1
                while p_idx + 1 < len(self._pinned_events) and self._pinned_events[p_idx + 1][0] <= t:
                    p_idx += 1

                if f_idx != cached_frame_idx or cached_img is None:
                    cached_img = Image.open(io.BytesIO(self._frames[f_idx][1])).convert("RGB")
                    cached_frame_idx = f_idx

                ov_ev = self._overlays[o_idx] if o_idx >= 0 else None
                ov_state = ov_ev.state if ov_ev else None
                ov_age = (t - ov_ev.ts) if ov_ev else 0.0
                pin_text = self._pinned_events[p_idx][1] if p_idx >= 0 else ""

                rendered = self._render_canvas(
                    cached_img,
                    ov_state,
                    ov_age,
                    t - t_start,
                    pinned_goal=pin_text,
                    has_goal_bar=has_goal_bar,
                    hud_h=hud_h,
                )
                proc.stdin.write(rendered.tobytes())
        finally:
            proc.stdin.close()

        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr}")
        return out


def _truncate_to_width(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> str:
    text = " ".join(text.splitlines()).strip()
    if draw.textlength(text, font=font) <= max_w:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + "...", font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + "..."


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font, max_w: float, max_lines: int = 2) -> list[str]:
    if not text:
        return []
    lines: list[str] = []
    cur = ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            if len(lines) >= max_lines:
                break
            continue
        if draw.textlength(cur + ch, font=font) <= max_w:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif cur and len(lines) == max_lines:
        lines[-1] = _truncate_to_width(draw, lines[-1] + cur, font, max_w)
    return lines
