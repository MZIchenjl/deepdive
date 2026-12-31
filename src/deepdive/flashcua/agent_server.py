"""FlashCUA Full-Duplex Streaming WebSocket Agent Server.

Combines FlashCUA's real-time RIL streaming loop with DeepDive's WebSocket CDP
browser node:
- Prefilled '«' RIL output with streaming token-to-action dispatch (`stream_op` / `command`)
- Constant-time incremental multimodal KV cache with exact 3D MRoPE alignment
- Background small-image downscaling + idle-gap AOT compaction (`maybe_prepare_aot_compaction`)
- `after_action` frame freshness gate + client clock elapsed-time stamps + pointer tracking
- Mid-flight directive preemption & optional unbiased full-res visual `done` verification gate
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import mlx.core as mx
import websockets
from mlx_vlm import generate
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

from ..duplex.agent_server import (
    VERIFY_DONE_SYSTEM_PROMPT,
    _ack_is_click_no_chg,
    _draw_click_crosshair,
    short_model_name,
)
from ..duplex.protocol import (
    ActionAckMessage,
    AgentStateMessage,
    CancelMessage,
    CommandMessage,
    FrameMessage,
    StreamOpMessage,
    UserDirectiveMessage,
)
from ..vlm import LocalVLMEngine, _extract_json
from .profiles import CoordMode, ReasoningEffort
from .ril import DRAW_EVENTS, NO_PROGRAM_ERROR, closing_kind, ril_step_to_action, validate_ril_step
from .session_engine import FlashCUASessionEngine, StreamDelta


@dataclass
class _FlashSessionState:
    goal: str = ""
    directives: list[str] = field(default_factory=list)
    pending_say: list[str] = field(default_factory=list)
    directive_version: int = 0
    latest_frame: Optional[FrameMessage] = None
    last_used_frame_id: int = -1
    last_ack: Optional[ActionAckMessage] = None
    last_cmd_id: int = 0
    last_cmd_done_at_ms: float = 0.0
    last_cmd_sent_ts: float = 0.0
    awaiting_cmd_id: Optional[int] = None
    pending_error: str = ""
    pending_alert: str = ""
    retry_hd_crosshair: Optional[list[float]] = None
    prose_streak: int = 0
    verify_rejections: int = 0
    step_count: int = 0
    noop_streak: int = 0
    at_bottom_confirmed: bool = False
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    ack_event: asyncio.Event = field(default_factory=asyncio.Event)


class FlashCUAAgentServer:
    """Persistent WebSocket server running FlashCUA RIL streaming + incremental KV + AOT compaction."""

    def __init__(
        self,
        *,
        vlm: LocalVLMEngine,
        max_width: int = 800,
        max_steps: int = 60,
        effort: ReasoningEffort | None = None,
        coord_override: CoordMode | None = None,
        full_keep: int = 14,
        keep_images: int = 24,
        enable_incremental_kv: bool = True,
        enable_aot_shrink: bool = True,
        verify_done: bool = True,
        max_verify_rejections: int = 2,
        after_action_timeout_ms: float = 1500.0,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.vlm = vlm
        self.max_width = max_width
        self.max_steps = max_steps
        self.effort = effort
        self.coord_override = coord_override
        self.full_keep = full_keep
        self.keep_images = keep_images
        self.enable_incremental_kv = enable_incremental_kv
        self.enable_aot_shrink = enable_aot_shrink
        self.verify_done = verify_done
        self.max_verify_rejections = max_verify_rejections
        self.after_action_timeout_ms = after_action_timeout_ms
        self.host = host
        self.port = port

        self._engine: Optional[FlashCUASessionEngine] = None
        self._server: Any = None
        self._actual_port: int = port
        self.last_session_stats: dict[str, Any] = {}

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self._actual_port}"

    async def start(self) -> "FlashCUAAgentServer":
        self.vlm.ensure_loaded()
        self._engine = FlashCUASessionEngine(
            self.vlm,
            max_width=self.max_width,
            effort=self.effort,
            coord_override=self.coord_override,
            full_keep=self.full_keep,
            keep_images=self.keep_images,
            enable_incremental_kv=self.enable_incremental_kv,
            enable_aot_shrink=self.enable_aot_shrink,
        )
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
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def _verify_done_visual(
        self,
        frame_msg: FrameMessage,
        *,
        goal: str,
        directives: list[str],
    ) -> tuple[bool, str]:
        img = Image.open(io.BytesIO(base64.b64decode(frame_msg.jpeg_b64))).convert("RGB")
        full_goal = goal + (f" | Updated directives: {'; '.join(directives)}" if directives else "")
        user_msg = f"Goal: {full_goal}\nURL: {frame_msg.url}"
        try:
            if self._engine is not None and self.vlm.family in ("qwen4", "inkling", "glimmer"):
                prompt = self._engine.profile.format_direct_prompt(
                    VERIFY_DONE_SYSTEM_PROMPT,
                    user_msg,
                    has_image=True,
                )
            else:
                messages = [
                    {"role": "system", "content": VERIFY_DONE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ]
                prompt = apply_chat_template(
                    self.vlm._processor,
                    self.vlm._config,
                    messages,
                    num_images=1,
                )
            res = generate(
                self.vlm._model,
                self.vlm._processor,
                prompt,
                image=[img],
                max_tokens=120,
                temperature=0.0,
                verbose=False,
                **self.vlm.speculative_kwargs(),
            )
            mx.clear_cache()
            data = _extract_json(res.text)
            return bool(data.get("ok", True)), str(data.get("gap", "")).strip()
        except Exception:
            return True, ""

    def _format_observation_text(
        self,
        frame: FrameMessage,
        state: _FlashSessionState,
        *,
        say: str,
        coord_units: tuple[int, int],
    ) -> str:
        lines: list[str] = []

        # Timing & pointer stamp (FlashCUA `_action_status`)
        status_parts: list[str] = []
        if state.last_cmd_id > 0:
            if frame.last_acted_cmd_id < state.last_cmd_id:
                status_parts.append("Taken before your last action finished.")
            elif state.last_cmd_done_at_ms > 0.0 and frame.t_cap_ms >= state.last_cmd_done_at_ms - 50.0:
                age_s = max(0.0, (frame.t_cap_ms - state.last_cmd_done_at_ms) / 1000.0)
                status_parts.append(f"Taken {age_s:.2f} s after your last action.")
            else:
                age_s = max(0.0, time.perf_counter() - state.last_cmd_sent_ts)
                status_parts.append(f"Taken {age_s:.2f} s after your last action.")

        if frame.held_keys:
            status_parts.append(f"Held down: {', '.join(frame.held_keys)}.")

        if frame.pointer_norm and len(frame.pointer_norm) == 2:
            px = int(round((frame.pointer_norm[0] / 1000.0) * coord_units[0]))
            py = int(round((frame.pointer_norm[1] / 1000.0) * coord_units[1]))
            status_parts.append(f"Pointer at ({px},{py}).")

        if state.pending_error:
            status_parts.append(state.pending_error)

        if status_parts:
            lines.append(" ".join(status_parts))

        at_bot_tag = " AT_BOTTOM" if state.at_bottom_confirmed else ""
        lines.append(
            f"URL: {frame.url} | Scroll: {frame.scroll_y:.0f}/{frame.max_scroll_y:.0f}{at_bot_tag} | net={frame.inflight_network}"
        )

        if state.pending_alert:
            lines.append(f"ALERT: {state.pending_alert}")

        if say:
            lines.append(f"User: {say}")

        return "\n".join(lines)

    async def _handle_client(self, ws: Any) -> None:
        assert self._engine is not None
        engine = self._engine
        state = _FlashSessionState()
        send_lock = asyncio.Lock()
        model_label = short_model_name(self.vlm.model_id) + (
            "+DF2" if self.vlm._draft_model is not None else ""
        )

        # Telemetry accumulators
        vision_ms_list: list[float] = []
        prefill_ms_list: list[float] = []
        decode_ms_list: list[float] = []
        ttft_ms_list: list[float] = []
        total_ms_list: list[float] = []
        inc_kv_turns = 0
        ril_ok_turns = 0
        streamed_ops_count = 0

        async def send_msg(obj: Any) -> None:
            async with send_lock:
                await ws.send(obj.model_dump_json())

        async def inbound_reader() -> None:
            try:
                async for raw in ws:
                    data = json.loads(raw)
                    mtype = data.get("type")
                    if mtype == "hello":
                        vw = int(data.get("viewport_width", 1280))
                        vh = int(data.get("viewport_height", 800))
                        scale = min(1.0, self.max_width / float(max(1, vw)))
                        engine.reset(int(round(vw * scale)), int(round(vh * scale)))
                    elif mtype == "frame":
                        fm = FrameMessage(**data)
                        state.latest_frame = fm
                        state.wakeup.set()
                    elif mtype == "action_ack":
                        ack = ActionAckMessage(**data)
                        state.last_ack = ack
                        if ack.done_at_ms > 0:
                            state.last_cmd_done_at_ms = ack.done_at_ms
                        if state.awaiting_cmd_id == ack.cmd_id:
                            state.awaiting_cmd_id = None
                            state.ack_event.set()
                        state.wakeup.set()
                    elif mtype == "user_directive":
                        ud = UserDirectiveMessage(**data)
                        state.directive_version += 1
                        if ud.is_initial_goal or not state.goal:
                            state.goal = ud.text
                            state.pending_say.append(ud.text)
                        else:
                            state.directives.append(ud.text)
                            state.pending_say.append(f"NEW INSTRUCTION (preempt previous task): {ud.text}")
                            if state.awaiting_cmd_id is not None:
                                await send_msg(CancelMessage(reason=f"new directive: {ud.text}"))
                                state.awaiting_cmd_id = None
                                state.ack_event.set()
                        state.wakeup.set()
            except websockets.ConnectionClosed:
                state.wakeup.set()

        def _is_frame_fresh(f: Optional[FrameMessage]) -> bool:
            if f is None or f.frame_id <= state.last_used_frame_id:
                return False
            if state.last_cmd_id == 0:
                return True
            if f.last_acted_cmd_id >= state.last_cmd_id:
                return True
            return (time.perf_counter() - state.last_cmd_sent_ts) * 1000.0 > self.after_action_timeout_ms

        async def decision_loop() -> None:
            nonlocal inc_kv_turns, ril_ok_turns, streamed_ops_count
            cmd_seq = 0
            loop = asyncio.get_running_loop()

            while True:
                frame = state.latest_frame
                if not state.goal:
                    # Idle frame priming while waiting for initial goal (FlashCUA `prime()`)
                    if frame is not None and frame.frame_id != engine._primed_frame_id:
                        img_raw = Image.open(io.BytesIO(base64.b64decode(frame.jpeg_b64))).convert("RGB")
                        await asyncio.to_thread(engine.prime_frame, frame.frame_id, img_raw)
                    state.wakeup.clear()
                    try:
                        await asyncio.wait_for(state.wakeup.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass
                    if ws.state.name == "CLOSED":
                        return
                    continue

                has_retry = bool(state.pending_say or state.pending_error or state.pending_alert)
                if frame is None or (not _is_frame_fresh(frame) and not has_retry):
                    state.wakeup.clear()
                    try:
                        await asyncio.wait_for(state.wakeup.wait(), timeout=0.2)
                    except asyncio.TimeoutError:
                        pass
                    if ws.state.name == "CLOSED":
                        return
                    continue

                if state.step_count >= self.max_steps:
                    await send_msg(
                        AgentStateMessage(
                            phase="failed",
                            step=state.step_count,
                            detail=f"max_steps ({self.max_steps}) reached without completing goal",
                            model_a_name=model_label,
                            kv_tokens=engine.kv_tokens,
                            duplex_mode="flashcua_ril",
                        )
                    )
                    return

                state.step_count += 1
                state.last_used_frame_id = frame.frame_id
                dir_ver_before = state.directive_version
                say_text = " ".join(state.pending_say).strip()
                state.pending_say.clear()

                img = Image.open(io.BytesIO(base64.b64decode(frame.jpeg_b64))).convert("RGB")
                if state.retry_hd_crosshair is not None:
                    img = _draw_click_crosshair(img, state.retry_hd_crosshair)
                    state.retry_hd_crosshair = None

                obs_text = self._format_observation_text(
                    frame,
                    state,
                    say=say_text,
                    coord_units=engine.coord_units,
                )
                state.pending_error = ""
                state.pending_alert = ""

                await send_msg(
                    AgentStateMessage(
                        phase="thinking",
                        step=state.step_count,
                        based_on_frame_id=frame.frame_id,
                        latest_frame_id=frame.frame_id,
                        model_a_name=model_label,
                        kv_tokens=engine.kv_tokens,
                        duplex_mode="flashcua_ril",
                    )
                )

                cmd_seq += 1
                this_cmd_id = cmd_seq
                t_turn0 = time.perf_counter()

                # Stream steps from worker thread -> asyncio loop so typed text & ops run mid-decode!
                delta_q: asyncio.Queue[Optional[StreamDelta]] = asyncio.Queue()
                final_holder: dict[str, Any] = {"cmd": "", "thought": "", "error": None}

                def _run_stream_worker() -> None:
                    try:
                        gen = engine.stream_turn(
                            frame_id=frame.frame_id,
                            image=img,
                            user_text=obs_text,
                            max_tokens=64 if engine.effort == "off" else 160,
                            should_abort=lambda: state.directive_version != dir_ver_before,
                        )
                        try:
                            while True:
                                delta = next(gen)
                                loop.call_soon_threadsafe(delta_q.put_nowait, delta)
                        except StopIteration as stop:
                            if isinstance(stop.value, tuple):
                                final_holder["cmd"], final_holder["thought"] = stop.value
                    except Exception as exc:
                        final_holder["error"] = exc
                    finally:
                        loop.call_soon_threadsafe(delta_q.put_nowait, None)

                worker_fut = asyncio.create_task(asyncio.to_thread(_run_stream_worker))

                streamed_actions: list[tuple[str, dict[str, Any]]] = []
                stream_seq = 0
                last_delta: Optional[StreamDelta] = None
                parse_errors: list[str] = []

                while True:
                    delta = await delta_q.get()
                    if delta is None:
                        break
                    last_delta = delta
                    for step in delta.steps:
                        prob = validate_ril_step(step)
                        if prob:
                            parse_errors.append(prob)
                            continue
                        translated = ril_step_to_action(step, coord_units=engine.coord_units)
                        if translated is None:
                            continue
                        act_name, act_params = translated
                        # Hold 'done' for visual verification gate before sending to browser
                        if act_name == "done" and self.verify_done and state.verify_rejections < self.max_verify_rejections:
                            streamed_actions.append((act_name, act_params))
                            continue
                        streamed_actions.append((act_name, act_params))
                        # Stream incremental typing immediately while model keeps generating!
                        if act_name == "type_stream":
                            stream_seq += 1
                            streamed_ops_count += 1
                            await send_msg(
                                StreamOpMessage(
                                    cmd_id=this_cmd_id,
                                    seq=stream_seq,
                                    based_on_frame_id=frame.frame_id,
                                    action=act_name,
                                    params=act_params,
                                    final=False,
                                    driver_name=model_label,
                                    ril_text=delta.normalized_so_far,
                                    vlm_ms=round((time.perf_counter() - t_turn0) * 1000.0, 1),
                                )
                            )

                await worker_fut
                turn_ms = (time.perf_counter() - t_turn0) * 1000.0

                if state.directive_version != dir_ver_before:
                    continue

                if final_holder["error"] is not None:
                    import sys
                    print(f"[FlashCUA] step #{state.step_count} engine error: {final_holder['error']}", file=sys.stderr, flush=True)
                    state.pending_error = f"Engine error: {final_holder['error']}"
                    continue

                final_ril = str(final_holder["cmd"] or "")
                thought = str(final_holder["thought"] or "")

                if last_delta is not None:
                    vision_ms_list.append(last_delta.vision_ms)
                    prefill_ms_list.append(last_delta.prefill_ms)
                    decode_ms_list.append(last_delta.decode_ms)
                    ttft_ms_list.append(last_delta.ttft_ms)
                    total_ms_list.append(turn_ms)
                    if last_delta.used_incremental_kv:
                        inc_kv_turns += 1

                # Handle answers with no valid RIL program (FlashCUA closing() logic)
                if not streamed_actions:
                    ckind = closing_kind(final_ril)
                    if ckind == "done" or (ckind == "sentence" and state.prose_streak >= 1):
                        streamed_actions.append(("done", {"summary": final_ril[:120] or "completed"}))
                        state.prose_streak = 0
                    else:
                        if ckind == "sentence":
                            state.prose_streak += 1
                        state.pending_error = "; ".join(parse_errors) if parse_errors else NO_PROGRAM_ERROR
                        continue
                else:
                    state.prose_streak = 0
                    ril_ok_turns += 1

                # Collapse any already-streamed type_stream chunks vs final action
                non_stream_actions = [a for a in streamed_actions if a[0] != "type_stream"]
                if not non_stream_actions:
                    # Pure streamed typing completed cleanly; emit noop finalize
                    chosen_action, chosen_params = "noop", {}
                elif len(non_stream_actions) == 1:
                    chosen_action, chosen_params = non_stream_actions[0]
                else:
                    chosen_action = "batch"
                    chosen_params = {
                        "actions": [{"action": op, "params": p} for op, p in non_stream_actions]
                    }

                # Optional unbiased full-res visual verification before accepting 'done'
                if (
                    chosen_action == "done"
                    and self.verify_done
                    and state.verify_rejections < self.max_verify_rejections
                ):
                    v_ok, v_gap = await asyncio.to_thread(
                        self._verify_done_visual,
                        frame,
                        goal=state.goal,
                        directives=list(state.directives),
                    )
                    if not v_ok and v_gap:
                        state.verify_rejections += 1
                        state.pending_alert = (
                            f"VERIFY_REJECT: Current screenshot does not visually satisfy Goal ({v_gap}). "
                            "Resolve the gap before calling done!."
                        )
                        continue

                # Dispatch CommandMessage to Browser Node
                clean_ril = final_ril[final_ril.index("«") :] if "«" in final_ril else final_ril
                clean_thought = " ".join(thought.split())[:80]
                cmd = CommandMessage(
                    cmd_id=this_cmd_id,
                    based_on_frame_id=frame.frame_id,
                    action=chosen_action,  # type: ignore[arg-type]
                    params=chosen_params,
                    thought=f"{clean_ril}" + (f" | {clean_thought}" if clean_thought else ""),
                    memory=f"KV={engine.kv_tokens}tok"
                    + (f" AOT={engine.aot_swaps}" if engine.aot_swaps else ""),
                    vlm_ms=round(turn_ms, 1),
                    driver_name=model_label,
                )

                is_draw_or_noop = chosen_action == "noop" or chosen_action in DRAW_EVENTS
                if not is_draw_or_noop:
                    state.last_cmd_id = this_cmd_id
                    state.last_cmd_sent_ts = time.perf_counter()
                    state.noop_streak = 0
                else:
                    state.noop_streak += 1

                state.awaiting_cmd_id = this_cmd_id
                state.ack_event.clear()
                await send_msg(cmd)

                # Overlap AOT history compaction with browser execution & settle time!
                aot_task: Optional[asyncio.Task[bool]] = None
                if (
                    self.enable_aot_shrink
                    and chosen_action not in ("done", "fail")
                    and (len(engine._turns) - engine._full_from) >= engine.full_keep - 1
                ):
                    aot_task = asyncio.create_task(
                        asyncio.to_thread(engine.maybe_prepare_aot_compaction, force_if_due=True)
                    )

                try:
                    await asyncio.wait_for(state.ack_event.wait(), timeout=6.0)
                except asyncio.TimeoutError:
                    state.awaiting_cmd_id = None
                if aot_task is not None:
                    try:
                        await aot_task
                    except Exception:
                        pass

                # Inspect objective execution feedback for self-correction
                if state.last_ack and state.last_ack.cmd_id == this_cmd_id:
                    ack = state.last_ack
                    if ack.error:
                        state.pending_error = f"Action error: {ack.error}"
                    if chosen_action == "scroll":
                        moved = abs(ack.scroll_y_after - ack.scroll_y_before)
                        dy = float(chosen_params.get("delta_y", 0))
                        state.at_bottom_confirmed = (
                            dy > 0
                            and moved < 2.0
                            and ack.max_scroll_y_after > 0
                            and (ack.max_scroll_y_after - ack.scroll_y_after) <= 8.0
                        )
                        if state.at_bottom_confirmed:
                            state.pending_alert = (
                                "AT_BOTTOM: Page is at the bottom and cannot scroll further down. "
                                "Use positive scroll (e.g. scroll!5) to scroll up or interact with visible controls."
                            )
                    elif chosen_action in ("click", "double_click"):
                        if _ack_is_click_no_chg(ack) and ack.last_click_norm is not None:
                            state.retry_hd_crosshair = list(ack.last_click_norm)
                            cu = engine.coord_units
                            cx = int(round((ack.last_click_norm[0] / 1000.0) * cu[0]))
                            cy = int(round((ack.last_click_norm[1] / 1000.0) * cu[1]))
                            state.pending_alert = (
                                f"LAST_CLICK_NO_CHG: Click at ({cx},{cy}) produced no visual change "
                                "(marked by red crosshair on this screenshot). Aim at the exact button center."
                            )

                if chosen_action in ("done", "fail"):
                    return

        reader_task = asyncio.create_task(inbound_reader())
        brain_task = asyncio.create_task(decision_loop())
        try:
            _, pending = await asyncio.wait(
                [reader_task, brain_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            reader_task.cancel()
            brain_task.cancel()
            n = max(1, len(total_ms_list))
            self.last_session_stats = {
                "profile": engine.profile.family,
                "coord_mode": engine.profile.coord_mode,
                "effort": engine.effort,
                "draft_model": self.vlm.draft_model_id or "none",
                "turns": len(total_ms_list),
                "ril_ok_turns": ril_ok_turns,
                "inc_kv_turns": inc_kv_turns,
                "streamed_ops": streamed_ops_count,
                "avg_vision_ms": round(sum(vision_ms_list) / n, 1),
                "avg_prefill_ms": round(sum(prefill_ms_list) / n, 1),
                "avg_decode_ms": round(sum(decode_ms_list) / n, 1),
                "avg_ttft_ms": round(sum(ttft_ms_list) / n, 1),
                "avg_total_ms": round(sum(total_ms_list) / n, 1),
                "final_kv_tokens": engine.kv_tokens,
                "aot_prepares": engine.aot_prepares,
                "aot_swaps": engine.aot_swaps,
                "prime_hits": engine.prime_hits,
            }
