"""Domain-agnostic Full-Duplex MLX VLM Agent Server using compact standard JSON action schema."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import websockets
from mlx_vlm import generate
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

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
    '{"m":"<short state <=12 words>","actions":[{"op":"<op>", ...}]}\n\n'
    "General ops:\n"
    '- click|double_click|right_click|hover: {"op":"click","bbox":[x1,y1,x2,y2]}\n'
    '- drag: {"op":"drag","from":[x,y],"to":[x,y]}\n'
    '- type: {"op":"type","bbox":[x1,y1,x2,y2],"text":"...","enter":false}\n'
    '- key: {"op":"key","key":"Enter|Escape|Tab|Meta+a|..."}\n'
    '- scroll: {"op":"scroll","dy":500,"dx":0}\n'
    '- goto: {"op":"goto","url":"https://..."} | back: {"op":"back"} | wait: {"op":"wait","ms":350}\n'
    '- done: {"op":"done","summary":"<visual proof>"} | fail: {"op":"fail","reason":"<why>"}\n\n'
    "Rules:\n"
    "1. You may put multiple ops in 'actions' ONLY if all targets are ALREADY visible on the CURRENT frame.\n"
    "2. Keep bbox tight around the exact clickable control (button/link/input).\n"
    "3. Check previous deltas: if diff≈0 adjust coords; if CONFIRMED_BOTTOM stop scrolling down.\n"
    "4. Keep 'm' ultra-short (<=12 words) and NEVER add extra prose fields."
)


def short_model_name(repo_id: str) -> str:
    name = repo_id.split("/")[-1]
    for suffix in ("-Instruct-4bit", "-Instruct-8bit", "-4bit", "-8bit"):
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
    memory: str = ""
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

    def _run_one_model(
        self,
        engine: LocalVLMEngine,
        slot: Literal["A", "B"],
        role: Literal["driver", "shadow"],
        resized: Image.Image,
        user_text: str,
    ) -> ModelPrediction:
        messages = [
            {"role": "system", "content": COMPACT_JSON_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        prompt = apply_chat_template(
            engine._processor,
            engine._config,
            messages,
            num_images=1,
        )
        t0 = time.perf_counter()
        try:
            res = generate(
                engine._model,
                engine._processor,
                prompt,
                image=[resized],
                max_tokens=180,
                temperature=0.0,
                repetition_penalty=1.06,
                verbose=False,
            )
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

    def _infer_step(
        self,
        frame_msg: FrameMessage,
        *,
        goal: str,
        directives: list[str],
        memory: str,
        history: list[str],
    ) -> tuple[ModelPrediction, Optional[ModelPrediction]]:
        img = Image.open(io.BytesIO(base64.b64decode(frame_msg.jpeg_b64))).convert("RGB")
        resized = _resize_for_vlm(img, self.max_width)

        hist_text = "; ".join(history[-6:]) if history else "none"
        extra_dir = (" | NEW DIRECTIVE: " + " ; ".join(directives)) if directives else ""
        at_bottom = (
            frame_msg.max_scroll_y > 0
            and frame_msg.inflight_network == 0
            and (frame_msg.max_scroll_y - frame_msg.scroll_y) <= 8
            and any("NO SCROLL" in h for h in history[-1:])
        )
        user_text = (
            f"Goal: {goal}{extra_dir}\n"
            f"URL: {frame_msg.url} | Scroll: {frame_msg.scroll_y:.0f}/{frame_msg.max_scroll_y:.0f}"
            f"{' CONFIRMED_BOTTOM' if at_bottom else ''} | net={frame_msg.inflight_network}\n"
            f"Prev m: {memory or 'none'}\n"
            f"Recent: {hist_text}"
        )

        role_a: Literal["driver", "shadow"] = "driver" if self.driver == "a" else "shadow"
        pred_a = self._run_one_model(self.vlm_a, "A", role_a, resized, user_text)

        pred_b: Optional[ModelPrediction] = None
        if self.vlm_b is not None:
            role_b: Literal["driver", "shadow"] = "driver" if self.driver == "b" else "shadow"
            pred_b = self._run_one_model(self.vlm_b, "B", role_b, resized, user_text)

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

                state.step_count += 1
                frame_snap = state.latest_frame
                dir_ver_before = state.directive_version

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
                    history=list(state.history),
                )

                if state.directive_version != dir_ver_before:
                    state.history.append(f"#{state.step_count} PREEMPTED")
                    continue

                chosen = pred_b if (self.driver == "b" and pred_b is not None) else pred_a
                if chosen.memory:
                    state.memory = chosen.memory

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
                    if chosen.action == "scroll":
                        moved = abs(a.scroll_y_after - a.scroll_y_before)
                        at_end = " NO SCROLL" if moved < 2.0 else ""
                        effect = f"y:{a.scroll_y_before:.0f}->{a.scroll_y_after:.0f}/{a.max_scroll_y_after:.0f}{at_end}"
                    else:
                        no_chg = " NO_CHG" if (chosen.action not in ("wait", "done", "fail") and a.visual_diff < 0.25) else ""
                        effect = f"diff={a.visual_diff:.1f}{no_chg}"
                else:
                    effect = "no_ack"
                state.history.append(
                    f"#{state.step_count} {chosen.action}({json.dumps(chosen.params, ensure_ascii=False)})->{effect}"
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
