"""General-purpose Full-Duplex WebSocket protocol between Browser I/O Node and Autonomous AI Agent."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ==============================================================================
# Upstream messages: Browser Node -> AI Agent Server
# ==============================================================================


class HelloMessage(BaseModel):
    type: Literal["hello"] = "hello"
    viewport_width: int
    viewport_height: int
    url: str


class FrameMessage(BaseModel):
    type: Literal["frame"] = "frame"
    frame_id: int
    ts: float
    diff: float
    inflight_network: int
    url: str
    scroll_y: float
    max_scroll_y: float
    viewport_height: int
    jpeg_b64: str
    # FlashCUA timing & pointer telemetry (backward-compatible defaults)
    t_cap_ms: float = 0.0
    last_acted_cmd_id: int = 0
    pointer_norm: Optional[list[float]] = None
    held_keys: list[str] = Field(default_factory=list)


class ActionAckMessage(BaseModel):
    type: Literal["action_ack"] = "action_ack"
    cmd_id: int
    action: str
    status: Literal["ok", "cancelled", "error"]
    based_on_frame_id: int
    executed_at_frame_id: int
    elapsed_ms: float
    done_at_ms: float = 0.0
    scroll_y_before: float = 0.0
    scroll_y_after: float = 0.0
    max_scroll_y_after: float = 0.0
    visual_diff: float = 0.0
    local_diff: Optional[float] = None
    local_changed_px: Optional[int] = None
    last_click_norm: Optional[list[float]] = None
    error: str = ""


class UserDirectiveMessage(BaseModel):
    """Initial goal OR mid-flight human/harness steering injected on the duplex channel."""

    type: Literal["user_directive"] = "user_directive"
    directive_id: int
    text: str
    is_initial_goal: bool = False


class AudioChunkMessage(BaseModel):
    """Upstream 16kHz mono float32 PCM audio chunk for native omni-modal streaming."""

    type: Literal["audio_chunk"] = "audio_chunk"
    chunk_id: int
    sample_rate: int = 16000
    pcm_f32_b64: str
    rms: float = 0.0
    is_speech: bool = False


# ==============================================================================
# Downstream messages: AI Agent Server -> Browser Node
# ==============================================================================


class ModelPrediction(BaseModel):
    """Single model's decision on a frame (used for dual-model live HUD comparison)."""

    slot: Literal["A", "B"]
    model_name: str
    role: Literal["driver", "shadow"]
    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    thought: str = ""
    memory: str = ""
    vlm_ms: float = 0.0
    error: str = ""


ActionName = Literal[
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "hover",
    "mousedown",
    "mouseup",
    "drag",
    "type",
    "type_stream",
    "key",
    "keydown",
    "keyup",
    "scroll",
    "goto",
    "back",
    "wait",
    "noop",
    "point",
    "mark",
    "arrow",
    "note",
    "clear",
    "batch",
    "done",
    "fail",
]


class CommandMessage(BaseModel):
    """Atomic or batched domain-agnostic browser control command emitted autonomously by AI."""

    type: Literal["command"] = "command"
    cmd_id: int
    based_on_frame_id: int
    action: ActionName
    params: dict[str, Any] = Field(default_factory=dict)
    thought: str = ""
    memory: str = ""
    vlm_ms: float = 0.0
    driver_name: str = ""
    # Optional dual-model side-by-side comparison outputs on the exact same frame
    model_a: Optional[ModelPrediction] = None
    model_b: Optional[ModelPrediction] = None


class StreamOpMessage(BaseModel):
    """FlashCUA-style streaming action/text delta dispatched mid-decode before turn ends."""

    type: Literal["stream_op"] = "stream_op"
    cmd_id: int
    seq: int
    based_on_frame_id: int
    action: ActionName
    params: dict[str, Any] = Field(default_factory=dict)
    final: bool = False
    driver_name: str = ""
    ril_text: str = ""
    vlm_ms: float = 0.0


class CancelMessage(BaseModel):
    """Immediate preemption signal canceling any in-flight browser action."""

    type: Literal["cancel"] = "cancel"
    reason: str


class AgentStateMessage(BaseModel):
    """Live cognitive telemetry pushed downstream for HUD rendering."""

    type: Literal["agent_state"] = "agent_state"
    phase: Literal["observing", "thinking", "acting", "done", "failed"]
    step: int = 0
    memory: str = ""
    thought: str = ""
    based_on_frame_id: int = 0
    latest_frame_id: int = 0
    detail: str = ""
    model_a_name: str = ""
    model_b_name: str = ""
    kv_tokens: int = 0
    listen_count: int = 0
    duplex_mode: str = ""
