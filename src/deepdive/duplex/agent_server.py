"""Domain-agnostic Full-Duplex MLX VLM Agent Server using compact standard JSON action schema."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import mlx.core as mx
import websockets
from mlx_vlm import generate
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image, ImageDraw

from ..vlm import DEFAULT_MODEL_ID, LocalVLMEngine, _extract_json, _resize_for_vlm
from .protocol import (
    ActionAckMessage,
    AgentStateMessage,
    CancelMessage,
    CommandMessage,
    FrameMessage,
    ModelPrediction,
    UserDirectiveMessage,
)

VALID_OPS = {
    "click",
    "double_click",
    "right_click",
    "hover",
    "drag",
    "type",
    "key",
    "scroll",
    "goto",
    "back",
    "wait",
    "done",
    "fail",
}

# 100% general standard JSON Computer-Use protocol — zero prose bloat, full browser primitive set
COMPACT_JSON_SYSTEM_PROMPT = (
    "You are an autonomous Web browser agent on a live video stream.\n"
    "Coordinates are normalized integers [0..1000] ((0,0)=top-left, (1000,1000)=bottom-right).\n"
    "Output ONLY one compact raw JSON object (no markdown, no explanation):\n"
    '{"m":"<concise cumulative progress & verified state>","actions":[{"op":"<op>", ...}]}\n\n'
    "General ops:\n"
    '- click|double_click|right_click|hover: {"op":"click","bbox":[x1,y1,x2,y2]}\n'
    '- drag: {"op":"drag","from":[x,y],"to":[x,y]}\n'
    '- type: {"op":"type","bbox":[x1,y1,x2,y2],"text":"...","enter":false}\n'
    '- key: {"op":"key","key":"Enter|Escape|Tab|Meta+a|..."}\n'
    '- scroll: {"op":"scroll","dy":500,"dx":0}  (positive dy=down, negative dy=up)\n'
    '- goto: {"op":"goto","url":"<target_url>"} | back: {"op":"back"} | wait: {"op":"wait","ms":350}\n'
    '- done: {"op":"done","summary":"<visual proof>"} | fail: {"op":"fail","reason":"<why>"}\n\n'
    "Rules:\n"
    "1. Prefer 1 action per step whenever a click may change UI/controls/layout. "
    "Batch multiple ops ONLY on independent visible targets whose controls/positions will not change, "
    "and NEVER append scroll after a click before verifying the updated frame.\n"
    "2. Keep bbox tight around the exact clickable control (exact button/icon/input).\n"
    "3. Trust ONLY what is visible on the current frame (verify state/counts visually, never assume an unverified click succeeded). "
    "Check previous deltas: if diff≈0 adjust coords; if CONFIRMED_BOTTOM stop scrolling down (use negative dy to scroll up).\n"
    "4. Keep 'm' concise (<=25 words) summarizing current verified progress, and NEVER add extra prose fields."
)

COMPACT_HISTORY_SYSTEM_PROMPT = (
    "You compress a Web browser agent's execution trace into a terse factual state summary.\n"
    "Rules:\n"
    "- Plain text only, <= 70 words, no markdown.\n"
    "- Preserve every visually verified fact, completed portion of the Goal, remaining pending requirements, "
    "and failed attempts to avoid repeating.\n"
    "- Discard verbose narration and superseded steps.\n"
    "- Never omit any requirement from the original Goal."
)

VERIFY_DONE_SYSTEM_PROMPT = (
    "You are an independent visual verifier for a Web browser agent.\n"
    "Inspect ONLY the current screenshot and compare it strictly against EVERY requirement in the Goal.\n"
    "Do not guess or assume unshown state; require clear visual proof on screen.\n"
    'Output ONLY one raw JSON object: {"ok": true, "gap": ""} or {"ok": false, "gap": "<concise factual gap>"}'
)


def _draw_click_crosshair(img: Image.Image, norm_xy: list[float]) -> Image.Image:
    """Draw a crisp high-contrast red crosshair at normalized [0..1000] click coords on a frame copy."""
    out = img.copy()
    w, h = out.size
    px = max(0, min(w - 1, int(round((float(norm_xy[0]) / 1000.0) * w))))
    py = max(0, min(h - 1, int(round((float(norm_xy[1]) / 1000.0) * h))))
    draw = ImageDraw.Draw(out)
    # White outer halo for legibility on dark and light surfaces
    draw.ellipse((px - 15, py - 15, px + 15, py + 15), outline=(255, 255, 255), width=5)
    draw.line((px - 24, py, px + 24, py), fill=(255, 255, 255), width=5)
    draw.line((px, py - 24, px, py + 24), fill=(255, 255, 255), width=5)
    # Crisp red crosshair
    draw.ellipse((px - 15, py - 15, px + 15, py + 15), outline=(239, 68, 68), width=3)
    draw.line((px - 24, py, px + 24, py), fill=(239, 68, 68), width=3)
    draw.line((px, py - 24, px, py + 24), fill=(239, 68, 68), width=3)
    return out


def _ack_is_click_no_chg(ack: ActionAckMessage) -> bool:
    """True if a click/batch action produced neither global nor local ROI visual change."""
    if ack.action in ("wait", "done", "fail", "scroll"):
        return False
    if "batch_aborted" in (ack.error or ""):
        return True
    if ack.visual_diff >= 0.25:
        return False
    if ack.local_changed_px is not None and ack.local_changed_px >= 12:
        return False
    return True


def short_model_name(repo_id: str) -> str:
    name = repo_id.split("/")[-1]
    for suffix in (
        "-Instruct-4bit",
        "-Instruct-8bit",
        "-MLX-4bit",
        "-MLX-6bit",
        "-MLX-8bit",
        "-4bit",
        "-6bit",
        "-8bit",
    ):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _normalize_op_dict(item: dict[str, Any]) -> Optional[tuple[str, dict[str, Any]]]:
    op = str(item.get("op") or item.get("action") or "").lower().strip()
    if op not in VALID_OPS:
        return None
    params = {k: v for k, v in item.items() if k not in ("op", "action")}
    if "params" in params and isinstance(params["params"], dict):
        merged = dict(params["params"])
        for k, v in params.items():
            if k != "params":
                merged[k] = v
        params = merged
    if op == "scroll":
        if "dy" in params and "delta_y" not in params:
            params["delta_y"] = params.pop("dy")
        if "dx" in params and "delta_x" not in params:
            params["delta_x"] = params.pop("dx")
    if op == "type" and "enter" in params and "press_enter" not in params:
        params["press_enter"] = params.pop("enter")
    return op, params


def _parse_json_command(raw_text: str) -> tuple[str, str, dict[str, Any], str]:
    data = _extract_json(raw_text)
    raw_mem = data.get("m", data.get("memory", ""))
    memory = json.dumps(raw_mem, ensure_ascii=False) if isinstance(raw_mem, (dict, list)) else str(raw_mem)

    parsed_ops: list[tuple[str, dict[str, Any]]] = []
    if isinstance(data.get("actions"), list):
        for item in data["actions"]:
            if isinstance(item, dict):
                norm = _normalize_op_dict(item)
                if norm:
                    parsed_ops.append(norm)
    elif "op" in data or "action" in data:
        norm = _normalize_op_dict(data)
        if norm:
            parsed_ops.append(norm)

    if not parsed_ops:
        raise ValueError(f"No valid ops in JSON output: {raw_text!r}")

    if len(parsed_ops) == 1:
        op, params = parsed_ops[0]
        return memory, op, params, memory or op

    if parsed_ops[0][0] in ("done", "fail"):
        op, params = parsed_ops[0]
        return memory, op, params, memory or op

    seq = [{"action": op, "params": p} for op, p in parsed_ops if op not in ("done", "fail")]
    if len(seq) == 1:
        return memory, seq[0]["action"], seq[0]["params"], memory or seq[0]["action"]
    return memory, "batch", {"actions": seq}, f"batch({len(seq)}): {memory}"


@dataclass
class _SessionState:
    goal: str = ""
    directives: list[str] = field(default_factory=list)
    directive_version: int = 0
    latest_frame: Optional[FrameMessage] = None
    latest_frame_rx_ts: float = 0.0
    last_significant_frame_ts: float = 0.0
    last_ack: Optional[ActionAckMessage] = None
    awaiting_cmd_id: Optional[int] = None
    history: list[str] = field(default_factory=list)
    compacted_summary: str = ""
    compacted_up_to: int = 0
    memory: str = ""
    pending_alert: str = ""
    retry_hd_crosshair: Optional[list[float]] = None
    verify_rejections: int = 0
    step_count: int = 0
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    ack_event: asyncio.Event = field(default_factory=asyncio.Event)


class DuplexAgentServer:
    """Persistent WebSocket server running compact-JSON single or dual-model MLX VLM control."""

    def __init__(
        self,
        *,
        vlm: Optional[LocalVLMEngine] = None,
        model_id: str = DEFAULT_MODEL_ID,
        vlm_b: Optional[LocalVLMEngine] = None,
        driver: Literal["a", "b"] = "a",
        max_width: int = 768,
        max_steps: int = 20,
        recent_window: int = 6,
        compact_stride: int = 5,
        max_verify_rejections: int = 2,
        post_action_quiet_ms: float = 120.0,
        post_action_max_wait_ms: float = 2000.0,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.vlm_a = vlm or LocalVLMEngine(model_id=model_id, default_max_width=max_width)
        self.vlm_b = vlm_b
        self.driver: Literal["a", "b"] = driver if (vlm_b is not None) else "a"
        self.max_width = max_width
        self.max_steps = max_steps
        self.recent_window = recent_window
        self.compact_stride = compact_stride
        self.max_verify_rejections = max_verify_rejections
        self.post_action_quiet_ms = post_action_quiet_ms
        self.post_action_max_wait_ms = post_action_max_wait_ms
        self.host = host
        self.port = port
        self._server: Any = None
        self._actual_port: int = port

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self._actual_port}"

    async def start(self) -> "DuplexAgentServer":
        self.vlm_a.ensure_loaded()
        if self.vlm_b is not None:
            self.vlm_b.ensure_loaded()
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

    def _build_direct_prompt(
        self,
        engine: LocalVLMEngine,
        system_text: str,
        user_text: str,
        *,
        num_images: int = 1,
    ) -> str:
        family = getattr(engine, "family", "generic")
        if family in ("qwen4", "inkling", "glimmer"):
            from ..flashcua.profiles import get_profile

            return get_profile(family).format_direct_prompt(
                system_text,
                user_text,
                has_image=(num_images > 0),
            )
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
        return apply_chat_template(
            engine._processor,
            engine._config,
            messages,
            num_images=num_images,
        )

    def _run_one_model(
        self,
        engine: LocalVLMEngine,
        slot: Literal["A", "B"],
        role: Literal["driver", "shadow"],
        resized: Image.Image,
        user_text: str,
    ) -> ModelPrediction:
        prompt = self._build_direct_prompt(
            engine,
            COMPACT_JSON_SYSTEM_PROMPT,
            user_text,
            num_images=1,
        )
        t0 = time.perf_counter()
        try:
            spec_kw = engine.speculative_kwargs() if hasattr(engine, "speculative_kwargs") else {}
            res = generate(
                engine._model,
                engine._processor,
                prompt,
                image=[resized],
                max_tokens=240,
                temperature=0.0,
                repetition_penalty=1.06,
                verbose=False,
                **spec_kw,
            )
            mx.clear_cache()
            vlm_ms = (time.perf_counter() - t0) * 1000.0
            mem, action, params, thought = _parse_json_command(res.text)
            return ModelPrediction(
                slot=slot,
                model_name=short_model_name(engine.model_id),
                role=role,
                action=action,
                params=params,
                thought=thought,
                memory=mem,
                vlm_ms=round(vlm_ms, 1),
            )
        except Exception as exc:
            vlm_ms = (time.perf_counter() - t0) * 1000.0
            return ModelPrediction(
                slot=slot,
                model_name=short_model_name(engine.model_id),
                role=role,
                action="wait",
                params={"ms": 250},
                thought=f"parse err: {exc}",
                memory="",
                vlm_ms=round(vlm_ms, 1),
                error=str(exc),
            )

    def _driver_engine(self) -> LocalVLMEngine:
        return self.vlm_b if (self.driver == "b" and self.vlm_b is not None) else self.vlm_a

    def _compact_history(
        self,
        *,
        goal: str,
        prev_summary: str,
        steps_chunk: list[str],
    ) -> str:
        """Text-only rolling auto-compaction of older execution steps into a compact factual summary."""
        engine = self._driver_engine()
        user_msg = (
            f"Goal: {goal}\n"
            f"Previous summary: {prev_summary or 'none'}\n"
            f"Steps to fold in:\n" + "\n".join(steps_chunk)
        )
        try:
            prompt = self._build_direct_prompt(
                engine,
                COMPACT_HISTORY_SYSTEM_PROMPT,
                user_msg,
                num_images=0,
            )
            res = generate(
                engine._model,
                engine._processor,
                prompt,
                image=None,
                max_tokens=150,
                temperature=0.0,
                repetition_penalty=1.05,
                verbose=False,
            )
            mx.clear_cache()
            summary = " ".join(res.text.strip().split())
            return summary[:320] if summary else prev_summary
        except Exception:
            # Safe fallback: keep compact concatenation without crashing the loop
            fallback = (prev_summary + " | " if prev_summary else "") + "; ".join(steps_chunk[-3:])
            return fallback[-320:]

    def _verify_done(self, frame_msg: FrameMessage, *, goal: str, directives: list[str]) -> tuple[bool, str]:
        """Unbiased full-resolution visual verification gate before accepting 'done'."""
        engine = self._driver_engine()
        img = Image.open(io.BytesIO(base64.b64decode(frame_msg.jpeg_b64))).convert("RGB")
        full_goal = goal + (f" | Updated directives: {'; '.join(directives)}" if directives else "")
        try:
            prompt = self._build_direct_prompt(
                engine,
                VERIFY_DONE_SYSTEM_PROMPT,
                f"Goal: {full_goal}\nURL: {frame_msg.url}",
                num_images=1,
            )
            res = generate(
                engine._model,
                engine._processor,
                prompt,
                image=[img],
                max_tokens=120,
                temperature=0.0,
                repetition_penalty=1.05,
                verbose=False,
            )
            mx.clear_cache()
            data = _extract_json(res.text)
            ok = bool(data.get("ok", True))
            gap = str(data.get("gap", "")).strip()
            return ok, gap
        except Exception:
            return True, ""

    def _infer_step(
        self,
        frame_msg: FrameMessage,
        *,
        goal: str,
        directives: list[str],
        memory: str,
        compacted_summary: str,
        compacted_up_to: int,
        history: list[str],
        pending_alert: str = "",
        retry_hd_crosshair: Optional[list[float]] = None,
    ) -> tuple[ModelPrediction, Optional[ModelPrediction]]:
        img = Image.open(io.BytesIO(base64.b64decode(frame_msg.jpeg_b64))).convert("RGB")
        if retry_hd_crosshair is not None:
            # Native full resolution + red crosshair showing exact previous missed hit point
            model_img = _draw_click_crosshair(img, retry_hd_crosshair)
        else:
            model_img = _resize_for_vlm(img, self.max_width)

        recent_slice = history[compacted_up_to:][-self.recent_window :]
        hist_text = "; ".join(recent_slice) if recent_slice else "none"
        extra_dir = (" | NEW DIRECTIVE: " + " ; ".join(directives)) if directives else ""
        at_bottom = (
            frame_msg.max_scroll_y > 0
            and frame_msg.inflight_network == 0
            and (frame_msg.max_scroll_y - frame_msg.scroll_y) <= 8
            and any("NO SCROLL" in h for h in history[-1:])
        )
        lines = [
            f"Goal: {goal}{extra_dir}",
            f"URL: {frame_msg.url} | Scroll: {frame_msg.scroll_y:.0f}/{frame_msg.max_scroll_y:.0f}"
            f"{' CONFIRMED_BOTTOM' if at_bottom else ''} | net={frame_msg.inflight_network}",
        ]
        if compacted_summary:
            lines.append(f"Compacted (steps 1..{compacted_up_to}): {compacted_summary}")
        lines.append(f"Prev m: {memory or 'none'}")
        lines.append(f"Recent: {hist_text}")
        if pending_alert:
            lines.append(f"ALERT: {pending_alert}")
        user_text = "\n".join(lines)

        role_a: Literal["driver", "shadow"] = "driver" if self.driver == "a" else "shadow"
        pred_a = self._run_one_model(self.vlm_a, "A", role_a, model_img, user_text)

        pred_b: Optional[ModelPrediction] = None
        if self.vlm_b is not None:
            role_b: Literal["driver", "shadow"] = "driver" if self.driver == "b" else "shadow"
            pred_b = self._run_one_model(self.vlm_b, "B", role_b, model_img, user_text)

        return pred_a, pred_b

    async def _handle_client(self, ws: Any) -> None:
        state = _SessionState()
        send_lock = asyncio.Lock()
        name_a = short_model_name(self.vlm_a.model_id)
        name_b = short_model_name(self.vlm_b.model_id) if self.vlm_b is not None else ""

        async def send_msg(model_obj: Any) -> None:
            async with send_lock:
                await ws.send(model_obj.model_dump_json())

        async def inbound_reader() -> None:
            try:
                async for raw in ws:
                    data = json.loads(raw)
                    mtype = data.get("type")
                    if mtype == "frame":
                        fm = FrameMessage(**data)
                        now = time.perf_counter()
                        state.latest_frame = fm
                        state.latest_frame_rx_ts = now
                        if fm.diff >= 0.35:
                            state.last_significant_frame_ts = now
                        state.wakeup.set()
                    elif mtype == "action_ack":
                        ack = ActionAckMessage(**data)
                        state.last_ack = ack
                        if state.awaiting_cmd_id == ack.cmd_id:
                            state.awaiting_cmd_id = None
                            state.ack_event.set()
                        state.wakeup.set()
                    elif mtype == "user_directive":
                        ud = UserDirectiveMessage(**data)
                        state.directive_version += 1
                        if ud.is_initial_goal or not state.goal:
                            state.goal = ud.text
                        else:
                            state.directives.append(ud.text)
                            if state.awaiting_cmd_id is not None:
                                await send_msg(CancelMessage(reason=f"new directive: {ud.text}"))
                                state.awaiting_cmd_id = None
                                state.ack_event.set()
                        state.wakeup.set()
            except websockets.ConnectionClosed:
                state.wakeup.set()

        async def wait_post_action_settle(seen_dir_ver: int) -> None:
            t_start = time.perf_counter()
            deadline = t_start + self.post_action_max_wait_ms / 1000.0
            await asyncio.sleep(0.05)
            while time.perf_counter() < deadline:
                if state.directive_version != seen_dir_ver:
                    return
                fm = state.latest_frame
                inflight = fm.inflight_network if fm else 0
                last_act = max(t_start, state.last_significant_frame_ts)
                quiet_ms = (time.perf_counter() - last_act) * 1000.0
                if inflight == 0 and quiet_ms >= self.post_action_quiet_ms:
                    return
                await asyncio.sleep(0.025)

        async def decision_loop() -> None:
            cmd_seq = 0
            while True:
                if not state.goal or state.latest_frame is None:
                    state.wakeup.clear()
                    await state.wakeup.wait()
                    if ws.state.name == "CLOSED":
                        return
                    continue

                if state.step_count >= self.max_steps:
                    await send_msg(
                        AgentStateMessage(
                            phase="failed",
                            step=state.step_count,
                            memory=state.memory,
                            detail=f"max_steps ({self.max_steps}) reached without completing goal",
                            model_a_name=name_a,
                            model_b_name=name_b,
                        )
                    )
                    return

                # Automatic long-horizon context compaction when steps roll out of recent window
                uncompacted = len(state.history) - state.compacted_up_to
                if uncompacted >= self.recent_window + self.compact_stride:
                    fold_end = len(state.history) - self.recent_window
                    chunk = state.history[state.compacted_up_to : fold_end]
                    state.compacted_summary = await asyncio.to_thread(
                        self._compact_history,
                        goal=state.goal,
                        prev_summary=state.compacted_summary,
                        steps_chunk=chunk,
                    )
                    state.compacted_up_to = fold_end

                state.step_count += 1
                frame_snap = state.latest_frame
                dir_ver_before = state.directive_version
                active_alert = state.pending_alert
                active_crosshair = state.retry_hd_crosshair
                state.pending_alert = ""
                state.retry_hd_crosshair = None

                await send_msg(
                    AgentStateMessage(
                        phase="thinking",
                        step=state.step_count,
                        memory=state.memory,
                        based_on_frame_id=frame_snap.frame_id,
                        latest_frame_id=frame_snap.frame_id,
                        model_a_name=name_a,
                        model_b_name=name_b,
                    )
                )

                pred_a, pred_b = await asyncio.to_thread(
                    self._infer_step,
                    frame_snap,
                    goal=state.goal,
                    directives=list(state.directives),
                    memory=state.memory,
                    compacted_summary=state.compacted_summary,
                    compacted_up_to=state.compacted_up_to,
                    history=list(state.history),
                    pending_alert=active_alert,
                    retry_hd_crosshair=active_crosshair,
                )

                if state.directive_version != dir_ver_before:
                    state.history.append(f"#{state.step_count} PREEMPTED")
                    continue

                chosen = pred_b if (self.driver == "b" and pred_b is not None) else pred_a

                # Unbiased full-resolution visual verification gate before accepting 'done'
                if chosen.action == "done" and state.verify_rejections < self.max_verify_rejections:
                    v_ok, v_gap = await asyncio.to_thread(
                        self._verify_done,
                        frame_snap,
                        goal=state.goal,
                        directives=list(state.directives),
                    )
                    if not v_ok and v_gap:
                        state.verify_rejections += 1
                        state.history.append(f"#{state.step_count} done->VERIFY_REJECT({v_gap})")
                        state.pending_alert = (
                            f"VERIFY_REJECT: Current screenshot does not visually satisfy Goal ({v_gap}). "
                            "Resolve the gap before calling done."
                        )
                        continue

                if chosen.memory:
                    state.memory = chosen.memory[:180]

                cmd_seq += 1
                cmd = CommandMessage(
                    cmd_id=cmd_seq,
                    based_on_frame_id=frame_snap.frame_id,
                    action=chosen.action,  # type: ignore[arg-type]
                    params=chosen.params,
                    thought=chosen.thought,
                    memory=state.memory,
                    vlm_ms=chosen.vlm_ms,
                    driver_name=chosen.model_name,
                    model_a=pred_a,
                    model_b=pred_b,
                )

                state.awaiting_cmd_id = cmd_seq
                state.ack_event.clear()
                await send_msg(cmd)

                try:
                    await asyncio.wait_for(state.ack_event.wait(), timeout=6.0)
                except asyncio.TimeoutError:
                    state.awaiting_cmd_id = None

                if state.last_ack:
                    a = state.last_ack
                    err_tag = f" err={a.error}" if a.error else ""
                    if chosen.action == "scroll":
                        moved = abs(a.scroll_y_after - a.scroll_y_before)
                        at_end = " NO SCROLL" if moved < 2.0 else ""
                        effect = f"y:{a.scroll_y_before:.0f}->{a.scroll_y_after:.0f}/{a.max_scroll_y_after:.0f}{at_end}{err_tag}"
                    else:
                        is_no_chg = _ack_is_click_no_chg(a)
                        no_chg = " NO_CHG" if is_no_chg else ""
                        roi_tag = (
                            f" roi_px={a.local_changed_px}"
                            if a.local_changed_px is not None
                            else ""
                        )
                        scroll_tag = (
                            f" y:{a.scroll_y_before:.0f}->{a.scroll_y_after:.0f}"
                            if abs(a.scroll_y_after - a.scroll_y_before) >= 2.0
                            else ""
                        )
                        effect = f"diff={a.visual_diff:.1f}{roi_tag}{no_chg}{scroll_tag}{err_tag}"
                        if is_no_chg and a.last_click_norm is not None:
                            state.retry_hd_crosshair = list(a.last_click_norm)
                            nx, ny = a.last_click_norm[0], a.last_click_norm[1]
                            if "batch_aborted" in (a.error or ""):
                                state.pending_alert = (
                                    f"BATCH_ABORTED: Repeated clicks at [{nx:.0f},{ny:.0f}] had no visual effect "
                                    "(marked by red crosshair on this full-res frame). Inspect what the crosshair hit and re-aim."
                                )
                            else:
                                state.pending_alert = (
                                    f"LAST_CLICK_NO_CHG: Click at [{nx:.0f},{ny:.0f}] produced no visual change "
                                    "(marked by red crosshair on this full-res frame). Re-aim accurately."
                                )
                else:
                    effect = "no_ack"
                note_snip = f" | m:{chosen.memory[:60]}" if chosen.memory else ""
                state.history.append(
                    f"#{state.step_count} {chosen.action}({json.dumps(chosen.params, ensure_ascii=False)})->{effect}{note_snip}"
                )

                if chosen.action in ("done", "fail"):
                    return

                if state.latest_frame and state.latest_frame.inflight_network > 0:
                    await wait_post_action_settle(dir_ver_before)

        reader_task = asyncio.create_task(inbound_reader())
        brain_task = asyncio.create_task(decision_loop())
        try:
            done, pending = await asyncio.wait(
                [reader_task, brain_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            reader_task.cancel()
            brain_task.cancel()
