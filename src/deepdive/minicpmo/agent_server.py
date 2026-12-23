"""Full-Duplex WebSocket Agent Server powered by MiniCPM-o 4.5 MLX streaming KV engine."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import websockets
from PIL import Image

from ..duplex.agent_server import COMPACT_JSON_SYSTEM_PROMPT, _parse_json_command, short_model_name
from ..duplex.protocol import (
    ActionAckMessage,
    AgentStateMessage,
    AudioChunkMessage,
    CancelMessage,
    CommandMessage,
    FrameMessage,
    ModelPrediction,
    UserDirectiveMessage,
)
from .duplex_engine import DEFAULT_MINICPMO_MODEL_ID, DuplexTickResult, DuplexTrackMode, MiniCPMOStreamEngine

NATIVE_DUPLEX_ADDENDUM = (
    "\nFull-duplex stream mode:\n"
    "- If the page is still loading (net>0) or nothing actionable changed yet, emit <|listen|> silently.\n"
    "- When ready to act (or when a new user/voice directive arrives), emit <|speak|> followed immediately "
    "by ONLY the compact JSON action object."
)


def _repair_minicpm_json(raw_text: str) -> str:
    """Repair common MiniCPM-o grounding formatting quirks (space-separated coords, missing ']')."""
    txt = raw_text.strip()
    # Convert space-separated numeric lists like [903 12 964 51] -> [903,12,964,51]
    def _fix_bracket_nums(m: re.Match[str]) -> str:
        nums = re.findall(r"-?\d+(?:\.\d+)?", m.group(1))
        return "[" + ",".join(nums) + "]"

    txt = re.sub(r"\[(\s*-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?){1,3}\s*)\]", _fix_bracket_nums, txt)

    # Convert stringified coordinate pairs/quads like "bbox":"935 41" -> "bbox":[935,41,935,41]
    def _fix_str_bbox(m: re.Match[str]) -> str:
        nums = re.findall(r"-?\d+(?:\.\d+)?", m.group(2))
        if len(nums) == 2:
            x, y = nums
            return f'"{m.group(1)}":[{x},{y},{x},{y}]'
        if len(nums) == 4:
            return f'"{m.group(1)}":[{",".join(nums)}]'
        return m.group(0)

    txt = re.sub(r'"(bbox|bbox_2d)"\s*:\s*"([^"]+)"', _fix_str_bbox, txt)

    # Fix missing closing ']' before '}' in actions array: [{"op":...}} -> [{"op":...}]}
    if '"actions":[' in txt.replace(" ", "") and txt.count("[") > txt.count("]"):
        missing = txt.count("[") - txt.count("]")
        last_brace = txt.rfind("}")
        if last_brace != -1:
            txt = txt[:last_brace] + ("]" * missing) + txt[last_brace:]
    return txt


def parse_minicpm_command(raw_text: str) -> tuple[str, str, dict[str, Any], str]:
    repaired = _repair_minicpm_json(raw_text)
    mem, op, params, thought = _parse_json_command(repaired)
    # Normalize 2-element bbox [x, y] -> x, y point
    if isinstance(params.get("bbox"), list) and len(params["bbox"]) == 2:
        x, y = params.pop("bbox")
        params["x"] = x
        params["y"] = y
    return mem, op, params, thought


@dataclass
class _MiniCPMSessionState:
    goal: str = ""
    pending_directives: list[str] = field(default_factory=list)
    directive_version: int = 0
    latest_frame: Optional[FrameMessage] = None
    last_fed_frame_id: int = 0
    latest_frame_rx_ts: float = 0.0
    last_significant_frame_ts: float = 0.0
    last_ack: Optional[ActionAckMessage] = None
    awaiting_cmd_id: Optional[int] = None
    pending_audio_chunks: list[np.ndarray] = field(default_factory=list)
    has_unconsumed_speech: bool = False
    history: list[str] = field(default_factory=list)
    memory: str = ""
    step_count: int = 0
    listen_count: int = 0
    consecutive_listen: int = 0
    last_action_no_chg: bool = False
    prepared: bool = False
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    ack_event: asyncio.Event = field(default_factory=asyncio.Event)


class MiniCPMODuplexAgentServer:
    """Persistent WebSocket agent server running MiniCPM-o 4.5 with incremental KV cache."""

    def __init__(
        self,
        *,
        engine: Optional[MiniCPMOStreamEngine] = None,
        model_id: str = DEFAULT_MINICPMO_MODEL_ID,
        duplex_mode: DuplexTrackMode = "kv_stream",
        max_steps: int = 25,
        overview_slices: int = 1,
        hd_slices: int = 4,
        use_hd_on_first_frame: bool = True,
        max_consecutive_listen: int = 3,
        post_action_quiet_ms: float = 120.0,
        post_action_max_wait_ms: float = 2000.0,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.engine = engine or MiniCPMOStreamEngine(
            model_id=model_id,
            duplex_mode=duplex_mode,
        )
        self.max_steps = max_steps
        self.overview_slices = overview_slices
        self.hd_slices = hd_slices
        self.use_hd_on_first_frame = use_hd_on_first_frame
        self.max_consecutive_listen = max_consecutive_listen
        self.post_action_quiet_ms = post_action_quiet_ms
        self.post_action_max_wait_ms = post_action_max_wait_ms
        self.host = host
        self.port = port
        self._server: Any = None
        self._actual_port: int = port

        # Aggregated session telemetry for CLI audit
        self.last_session_stats: dict[str, Any] = {}

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self._actual_port}"

    async def start(self) -> "MiniCPMODuplexAgentServer":
        self.engine.ensure_loaded()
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

    def _build_system_prompt(self, goal: str) -> str:
        base = COMPACT_JSON_SYSTEM_PROMPT
        if self.engine.duplex_mode == "native_duplex":
            base = base + NATIVE_DUPLEX_ADDENDUM
        return f"{base}\n\nGoal: {goal}"

    def _choose_slices(self, state: _MiniCPMSessionState, *, is_loading: bool) -> int:
        if is_loading:
            return self.overview_slices
        if state.last_action_no_chg:
            return self.hd_slices
        if state.step_count == 0 and self.use_hd_on_first_frame:
            return self.hd_slices
        return self.hd_slices if self.hd_slices <= 1 else self.overview_slices

    def _run_tick_sync(
        self,
        frame_msg: FrameMessage,
        *,
        goal: str,
        new_directives: list[str],
        audio_pcm: Optional[np.ndarray],
        last_effect: str,
        at_bottom: bool,
        max_slice_nums: int,
        force_listen: bool,
        force_speak: bool,
        observe_only: bool,
        need_prepare: bool,
    ) -> DuplexTickResult:
        if need_prepare:
            self.engine.prepare(self._build_system_prompt(goal))

        img = Image.open(io.BytesIO(base64.b64decode(frame_msg.jpeg_b64))).convert("RGB")

        if self.engine.duplex_mode == "native_duplex":
            # Keep <unit><image>...</image>[audio] in-distribution for native <|listen|>/<|speak|> gating
            text_hint = ("NEW DIRECTIVE: " + " ; ".join(new_directives)) if new_directives else ""
        else:
            meta_parts = [
                f"URL: {frame_msg.url}",
                f"Scroll: {frame_msg.scroll_y:.0f}/{frame_msg.max_scroll_y:.0f}"
                + (" CONFIRMED_BOTTOM" if at_bottom else ""),
                f"net={frame_msg.inflight_network}",
            ]
            if need_prepare:
                meta_parts.insert(0, f"Goal: {goal}")
            if last_effect:
                meta_parts.append(f"Recent: {last_effect}")
            if new_directives:
                meta_parts.append("NEW DIRECTIVE: " + " ; ".join(new_directives))
            if audio_pcm is not None:
                meta_parts.append("VOICE_INPUT_ATTACHED")
            text_hint = " | ".join(meta_parts)

        return self.engine.step(
            image=img,
            audio_pcm=audio_pcm,
            consume_audio_buffer=True,
            text_hint=text_hint,
            max_slice_nums=max_slice_nums,
            max_new_tokens=160,
            temperature=0.0,
            repetition_penalty=1.05,
            force_listen=force_listen,
            force_speak=force_speak,
            observe_only=observe_only,
            stop_on_json=True,
        )

    async def _handle_client(self, ws: Any) -> None:
        state = _MiniCPMSessionState()
        send_lock = asyncio.Lock()
        mode_tag = "duplex" if self.engine.duplex_mode == "native_duplex" else "kv"
        display_name = f"{short_model_name(self.engine.model_id)}[{mode_tag}]"

        tick_prefill_ms: list[float] = []
        tick_decode_ms: list[float] = []
        tick_vision_ms: list[float] = []
        tick_total_ms: list[float] = []
        listen_ticks = 0
        speak_ticks = 0
        json_ok_ticks = 0
        audio_chunks_rx = 0

        async def send_msg(model_obj: Any) -> None:
            async with send_lock:
                await ws.send(model_obj.model_dump_json())

        async def inbound_reader() -> None:
            nonlocal audio_chunks_rx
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
                    elif mtype == "audio_chunk":
                        ac = AudioChunkMessage(**data)
                        pcm = np.frombuffer(base64.b64decode(ac.pcm_f32_b64), dtype=np.float32).copy()
                        if pcm.size > 0:
                            audio_chunks_rx += 1
                            state.pending_audio_chunks.append(pcm)
                            if ac.is_speech:
                                state.has_unconsumed_speech = True
                                state.directive_version += 1
                                if state.awaiting_cmd_id is not None:
                                    await send_msg(CancelMessage(reason="voice speech barge-in"))
                                    state.awaiting_cmd_id = None
                                    state.ack_event.set()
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
                            state.pending_directives.append(ud.text)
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
            nonlocal listen_ticks, speak_ticks, json_ok_ticks
            cmd_seq = 0
            last_effect = ""
            while True:
                if not state.goal or state.latest_frame is None:
                    state.wakeup.clear()
                    await state.wakeup.wait()
                    if ws.state.name == "CLOSED":
                        return
                    continue

                if state.step_count >= self.max_steps:
                    kv_len = self.engine.decoder.get_cache_length() if self.engine.decoder else 0
                    evicted = self.engine.decoder.total_dropped_units if self.engine.decoder else 0
                    await send_msg(
                        AgentStateMessage(
                            phase="failed",
                            step=state.step_count,
                            memory=state.memory,
                            detail=f"max_steps ({self.max_steps}) reached without completing goal",
                            model_a_name=display_name,
                            kv_tokens=kv_len,
                            listen_count=state.listen_count,
                            evicted_units=evicted,
                            duplex_mode=self.engine.duplex_mode,
                        )
                    )
                    return

                frame_snap = state.latest_frame
                dir_ver_before = state.directive_version

                # Drain queued audio chunks & directives for this streaming unit
                audio_pcm: Optional[np.ndarray] = None
                if state.pending_audio_chunks:
                    audio_pcm = np.concatenate(state.pending_audio_chunks)
                    state.pending_audio_chunks.clear()
                had_speech = state.has_unconsumed_speech
                state.has_unconsumed_speech = False

                new_dirs = list(state.pending_directives)
                state.pending_directives.clear()

                is_loading = frame_snap.inflight_network > 0 and not had_speech and not new_dirs
                slices = self._choose_slices(state, is_loading=is_loading)

                # In native_duplex mode, force_speak only after consecutive silent listens or explicit speech/directive
                force_listen = is_loading
                force_speak = (
                    (not is_loading)
                    and (
                        had_speech
                        or bool(new_dirs)
                        or state.consecutive_listen >= self.max_consecutive_listen
                    )
                )
                observe_only = is_loading

                at_bottom = (
                    frame_snap.max_scroll_y > 0
                    and frame_snap.inflight_network == 0
                    and (frame_snap.max_scroll_y - frame_snap.scroll_y) <= 8
                    and ("NO SCROLL" in last_effect)
                )

                kv_now = self.engine.decoder.get_cache_length() if self.engine.decoder else 0
                evicted_now = self.engine.decoder.total_dropped_units if self.engine.decoder else 0
                await send_msg(
                    AgentStateMessage(
                        phase="observing" if is_loading else "thinking",
                        step=state.step_count + 1,
                        memory=state.memory,
                        based_on_frame_id=frame_snap.frame_id,
                        latest_frame_id=frame_snap.frame_id,
                        model_a_name=display_name,
                        kv_tokens=kv_now,
                        listen_count=state.listen_count,
                        evicted_units=evicted_now,
                        duplex_mode=self.engine.duplex_mode,
                    )
                )

                need_prepare = not state.prepared
                tick: DuplexTickResult = await asyncio.to_thread(
                    self._run_tick_sync,
                    frame_snap,
                    goal=state.goal,
                    new_directives=new_dirs,
                    audio_pcm=audio_pcm,
                    last_effect=last_effect,
                    at_bottom=at_bottom,
                    max_slice_nums=slices,
                    force_listen=force_listen,
                    force_speak=force_speak,
                    observe_only=observe_only,
                    need_prepare=need_prepare,
                )
                state.prepared = True
                state.last_fed_frame_id = frame_snap.frame_id

                tick_vision_ms.append(tick.vision_ms)
                tick_prefill_ms.append(tick.prefill_ms)
                tick_decode_ms.append(tick.decode_ms)
                tick_total_ms.append(tick.total_ms)

                if state.directive_version != dir_ver_before:
                    state.history.append(f"PREEMPTED(kv={tick.kv_tokens})")
                    continue

                if tick.decision in ("listen", "observe"):
                    listen_ticks += 1
                    state.listen_count += 1
                    state.consecutive_listen += 1
                    await send_msg(
                        AgentStateMessage(
                            phase="observing",
                            step=state.step_count,
                            thought=f"<|listen|> p_listen={tick.listen_prob:.2f} kv={tick.kv_tokens}",
                            memory=state.memory,
                            based_on_frame_id=frame_snap.frame_id,
                            latest_frame_id=frame_snap.frame_id,
                            vlm_ms=tick.total_ms,
                            model_a_name=display_name,
                            kv_tokens=tick.kv_tokens,
                            listen_count=state.listen_count,
                            evicted_units=self.engine.decoder.total_dropped_units if self.engine.decoder else 0,
                            duplex_mode=self.engine.duplex_mode,
                        )
                    )
                    await asyncio.sleep(0.08)
                    continue

                # Decision == "speak": parse action command
                speak_ticks += 1
                state.consecutive_listen = 0
                state.step_count += 1

                parse_error = ""
                try:
                    mem, action, params, thought = parse_minicpm_command(tick.text)
                    json_ok_ticks += 1
                except Exception as exc:
                    parse_error = str(exc)
                    mem = state.memory
                    action = "wait"
                    params = {"ms": 250}
                    thought = f"non-json({tick.text[:60]!r})"

                if mem:
                    state.memory = mem

                pred_a = ModelPrediction(
                    slot="A",
                    model_name=display_name,
                    role="driver",
                    action=action,
                    params=params,
                    thought=thought,
                    memory=state.memory,
                    vlm_ms=tick.total_ms,
                    error=parse_error,
                )

                cmd_seq += 1
                cmd = CommandMessage(
                    cmd_id=cmd_seq,
                    based_on_frame_id=frame_snap.frame_id,
                    action=action,  # type: ignore[arg-type]
                    params=params,
                    thought=f"{thought} [kv={tick.kv_tokens} s={tick.num_slices} pre={tick.prefill_ms:.0f}ms]",
                    memory=state.memory,
                    vlm_ms=tick.total_ms,
                    driver_name=display_name,
                    model_a=pred_a,
                )

                state.awaiting_cmd_id = cmd_seq
                state.ack_event.clear()
                await send_msg(cmd)

                try:
                    await asyncio.wait_for(state.ack_event.wait(), timeout=6.0)
                except asyncio.TimeoutError:
                    state.awaiting_cmd_id = None

                if parse_error:
                    last_effect = f"PARSE_ERROR({parse_error[:40]}) -> output valid op"
                    state.last_action_no_chg = False
                elif state.last_ack:
                    a = state.last_ack
                    if action == "scroll":
                        moved = abs(a.scroll_y_after - a.scroll_y_before)
                        at_end = " NO SCROLL" if moved < 2.0 else ""
                        last_effect = f"scroll y:{a.scroll_y_before:.0f}->{a.scroll_y_after:.0f}/{a.max_scroll_y_after:.0f}{at_end}"
                        state.last_action_no_chg = moved < 2.0
                    else:
                        no_chg = action not in ("wait", "done", "fail") and a.visual_diff < 0.25
                        state.last_action_no_chg = no_chg
                        last_effect = f"{action} diff={a.visual_diff:.1f}" + (" NO_CHG" if no_chg else "")
                else:
                    last_effect = f"{action} no_ack"
                    state.last_action_no_chg = False

                state.history.append(
                    f"#{state.step_count} {action}->{last_effect} kv={tick.kv_tokens}"
                )

                if action in ("done", "fail"):
                    return

                if state.latest_frame and state.latest_frame.inflight_network > 0:
                    await wait_post_action_settle(dir_ver_before)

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
            dec = self.engine.decoder
            self.last_session_stats = {
                "duplex_mode": self.engine.duplex_mode,
                "model_id": self.engine.model_id,
                "listen_ticks": listen_ticks,
                "speak_ticks": speak_ticks,
                "json_ok_ticks": json_ok_ticks,
                "audio_chunks_rx": audio_chunks_rx,
                "avg_vision_ms": round(sum(tick_vision_ms) / len(tick_vision_ms), 1) if tick_vision_ms else 0.0,
                "avg_prefill_ms": round(sum(tick_prefill_ms) / len(tick_prefill_ms), 1) if tick_prefill_ms else 0.0,
                "avg_decode_ms": round(sum(tick_decode_ms) / len(tick_decode_ms), 1) if tick_decode_ms else 0.0,
                "avg_total_ms": round(sum(tick_total_ms) / len(tick_total_ms), 1) if tick_total_ms else 0.0,
                "final_kv_tokens": dec.get_cache_length() if dec else 0,
                "sliding_events": dec.sliding_event_count if dec else 0,
                "dropped_units": dec.total_dropped_units if dec else 0,
                "dropped_tokens": dec.total_dropped_tokens if dec else 0,
            }
