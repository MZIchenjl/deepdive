"""Model-specific FlashCUA RIL chat templates, coordinate profiles, and system prompts.

Directly informed by FlashCUA's empirical ablations (Pranjal2041/FlashCUA `live/models/` &
`live/DESIGN.md`):
- Qwen4 & Inkling ground far better in native frame pixel coordinates than forced 0..1000 grids.
- Glimmer & Qwen3-VL / MiniCPM-V 4.7 use 0..999 normalized coordinates.
- Prefilling '«' when reasoning effort is 'off' eliminates pre-action chatter.
- Omitting `pause!` from the prompt eliminates spurious 500ms fixed sleeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..vlm import ModelFamily

CoordMode = Literal["pixels", "grid"]
ReasoningEffort = Literal["off", "low", "medium"]

COLLAPSED_SCREENSHOT_TEXT = "This screenshot has been collapsed."

FLASHCUA_WEB_SYSTEM_TEMPLATE = """You operate a Web browser in real time for a user. Viewport: {SIZE}.
Earlier screenshots are downscaled/collapsed; coordinates ALWAYS refer to the newest full-size screenshot.
Aim at the exact visual center of clickable buttons, steppers (+/-), links, or inputs. Trust ONLY what is visible now.

Emit browser actions in RIL enclosed in « and »:
{COORDINATES}
click!X,Y | double!X,Y | right!X,Y | move!X,Y | drag!X1,Y1,X2,Y2
type!"text" (types into focused input) | key!enter (or key!cmd,a / key!escape / key!tab)
keydown!KEY | keyup!KEY | goto!"url" | back!
scroll!N (signed wheel steps: negative N scrolls DOWN, e.g. scroll!-6; positive N scrolls UP, e.g. scroll!6)
noop! (wait for next screenshot when loading)
done!"short visual proof" (ONLY when every goal requirement is visually verified on screen)
fail!"reason"

{RULES}
{TIMING}"""

PLAIN_RULES = (
    "Output ONLY one RIL program between « and » (one event per turn). "
    "If target items are not visible on screen, scroll down (negative N like «scroll!-6»). "
    "Never invent UI elements not visible on screen."
)

THINK_RULES = (
    "Think very briefly (<=15 words) inside <think>...</think> about visible progress and next step (never compute coordinates in prose). "
    "Immediately after </think>, output ONLY «event!...» with ZERO prose before « (one event per turn). "
    "Use scroll!-6 when scrolling down a product feed."
)

TIMING_HINT = (
    "Each frame reports time since last action, scroll position, and net count. "
    "If LAST_CLICK_NO_CHG appears with a red crosshair, adjust coords onto the exact button center. "
    "If AT_BOTTOM appears, stop scrolling down and scroll up (positive N) or click cart/checkout."
)


@dataclass(frozen=True)
class ModelProfile:
    family: ModelFamily
    coord_mode: CoordMode
    default_effort: ReasoningEffort
    small_size: tuple[int, int]
    supports_incremental_mrope: bool
    default_temperature: float
    ban_tool_call: bool = True
    lead_char: str = "«"
    thought_end_marker: str = "</think>"

    def coord_units(self, frame_w: int, frame_h: int) -> tuple[int, int]:
        if self.coord_mode == "grid":
            return (999, 999)
        return (max(1, frame_w - 1), max(1, frame_h - 1))

    def build_system_prompt(self, frame_w: int, frame_h: int, effort: ReasoningEffort) -> str:
        if self.coord_mode == "grid":
            coords = (
                "Coordinates must be integers in 0..999 (0,0 = top-left, 999,999 = bottom-right), "
                "mapped linearly to the viewport."
            )
            size_label = f"{frame_w}x{frame_h} (normalized 0..999 grid)"
        else:
            coords = (
                f"Coordinates are exact pixels of the screenshot: "
                f"X in 0..{frame_w - 1} from the left and Y in 0..{frame_h - 1} from the top."
            )
            size_label = f"{frame_w}x{frame_h}"
        rules = PLAIN_RULES if effort == "off" else THINK_RULES
        return (
            FLASHCUA_WEB_SYSTEM_TEMPLATE.replace("{SIZE}", size_label)
            .replace("{COORDINATES}", coords)
            .replace("{RULES}", rules)
            .replace("{TIMING}", TIMING_HINT)
            .strip()
        )

    def format_system_prefix(self, system_text: str, effort: ReasoningEffort, tokenizer: Any = None) -> str:
        if self.family == "qwen4":
            return (
                f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
                f"<|im_start|>system\n{system_text}<|im_end|>\n"
            )
        if self.family == "inkling":
            level = {"off": "0", "low": "0.2", "medium": "0.7"}.get(effort, "0")
            return (
                f"<|message_system|><|content_text|>{system_text}<|end_message|>"
                f"<|message_system|><|content_text|>Thinking effort level: {level}<|end_message|>"
            )
        if self.family == "glimmer":
            strength = {"off": 8, "low": 8, "medium": 32}.get(effort, 8)
            return (
                f"<|begin_of_text|><|start|>system<|message|>{system_text}\n\n"
                f"Reasoning strength: {strength}.\n\n"
                '# Valid recipients: "self", "commentary", "user".<|eot|>'
            )
        return f"<|im_start|>system\n{system_text}<|im_end|>\n"

    def format_user_turn(
        self,
        *,
        has_image: bool,
        collapsed: bool,
        text: str,
        is_first_turn: bool = False,
        image_placeholder: str | None = None,
    ) -> str:
        del is_first_turn
        if self.family == "inkling":
            parts: list[str] = []
            if has_image:
                if collapsed:
                    parts.append(f"<|message_user|><|content_text|>{COLLAPSED_SCREENSHOT_TEXT}<|end_message|>")
                else:
                    parts.append("<|message_user|><|content_image|><|unused_200054|><|end_message|>")
            if text:
                parts.append(f"<|message_user|><|content_text|>{text}<|end_message|>")
            return "".join(parts)

        if self.family == "glimmer":
            ph = image_placeholder or "<|patch|>"
            body_parts: list[str] = []
            if has_image:
                body_parts.append(COLLAPSED_SCREENSHOT_TEXT if collapsed else ph)
            if text:
                body_parts.append(text)
            return "<|start|>user<|message|>" + "\n".join(body_parts) + "<|eot|>"

        # Qwen4 / Qwen3-VL / MiniCPM-V / generic ChatML
        img_tag = image_placeholder or "<|vision_start|><|image_pad|><|vision_end|>"
        body_parts = []
        if has_image:
            body_parts.append(COLLAPSED_SCREENSHOT_TEXT if collapsed else img_tag)
        if text:
            body_parts.append(text)
        return "<|im_start|>user\n" + "\n".join(body_parts) + "<|im_end|>\n"

    def format_assistant_prefix(self, effort: ReasoningEffort) -> str:
        if self.family == "qwen4":
            if effort == "off":
                return f"<|im_start|>assistant\n<think></think>{self.lead_char}"
            return "<|im_start|>assistant\n<think>"
        if self.family == "inkling":
            if effort == "off":
                return f"<|message_model|><|content_text|>{self.lead_char}"
            return "<|message_model|><|content_thinking|>"
        if self.family == "glimmer":
            if effort == "off":
                return f"<|start|>assistant to=user<|message|>{self.lead_char}"
            return "<|start|>assistant"
        return f"<|im_start|>assistant\n{self.lead_char}"

    def format_assistant_history_turn(
        self,
        *,
        command_text: str,
        thought: str = "",
        effort: ReasoningEffort = "off",
    ) -> str:
        # Keep ONLY the canonical «...» program in history so the model stays terse and never gets double «
        if "«" in command_text:
            cmd = command_text[command_text.index("«") :]
        else:
            cmd = command_text.strip()
        if self.family == "qwen4":
            if effort == "off":
                return f"<|im_start|>assistant\n<think></think>{cmd}<|im_end|>\n"
            return f"<|im_start|>assistant\n<think>{thought}</think>{cmd}<|im_end|>\n"
        if self.family == "inkling":
            if effort == "off":
                return f"<|message_model|><|content_text|>{cmd}<|end_message|><|content_model_end_sampling|>"
            return (
                f"<|message_model|><|content_thinking|>{thought}<|end_message|>"
                f"<|message_model|><|content_text|>{cmd}<|end_message|><|content_model_end_sampling|>"
            )
        if self.family == "glimmer":
            if effort == "off" or not thought:
                return f"<|start|>assistant to=user<|message|>{cmd}<|eot|>"
            return (
                f"<|start|>assistant to=self<|message|>{thought}<|eom|>"
                f"<|start|>assistant to=user<|message|>{cmd}<|eot|>"
            )
        return f"<|im_start|>assistant\n{cmd}<|im_end|>\n"

    def end_of_turn_token(self) -> str:
        if self.family == "inkling":
            return "<|content_model_end_sampling|>"
        if self.family == "glimmer":
            return "<|eot|>"
        return "<|im_end|>"

    def end_of_turn_newline(self) -> str:
        if self.family in ("inkling", "glimmer"):
            return ""
        return "\n"

    def extract_thought_and_answer(
        self,
        raw_generated: str,
        effort: ReasoningEffort,
        *,
        finished: bool = False,
    ) -> tuple[str, str]:
        """Split optional thinking block from the RIL answer body, restoring prefilled '«'.

        While streaming with effort != 'off', returns ``(raw_generated, "")`` until the
        thinking-end marker arrives so thinking prose is never fed to the RIL parser.
        """
        if effort == "off":
            return "", self.lead_char + raw_generated

        if self.family == "glimmer":
            marker = "to=user<|message|>"
            if marker in raw_generated:
                thought, _, ans = raw_generated.partition(marker)
                thought = (
                    thought.replace("to=self<|message|>", "")
                    .replace("<|eom|>", "")
                    .replace("<|start|>assistant", "")
                    .strip()
                )
                return thought, ans.strip()
            if finished and "«" in raw_generated:
                return "", raw_generated
            return raw_generated.strip(), ""

        if self.family == "inkling":
            marker = "<|content_text|>"
            if marker in raw_generated:
                thought, _, ans = raw_generated.partition(marker)
                thought = (
                    thought.replace("<|end_message|>", "")
                    .replace("<|message_model|>", "")
                    .strip()
                )
                return thought, ans.replace("<|end_message|>", "").strip()
            if finished and "«" in raw_generated:
                return "", raw_generated
            return raw_generated.strip(), ""

        if "</think>" in raw_generated:
            thought, _, ans = raw_generated.partition("</think>")
            return thought.strip(), ans.strip()
        if finished and "«" in raw_generated:
            return "", raw_generated
        return raw_generated.strip(), ""


    def format_direct_prompt(
        self,
        system_text: str,
        user_text: str,
        *,
        has_image: bool = True,
        lead: str = "",
    ) -> str:
        """Format a single-turn non-thinking prompt (e.g., for compact JSON or visual verification)."""
        sys_part = self.format_system_prefix(system_text, "off")
        usr_part = self.format_user_turn(
            has_image=has_image,
            collapsed=False,
            text=user_text,
            is_first_turn=True,
        )
        asst_base = self.format_assistant_prefix("off")
        if self.lead_char and asst_base.endswith(self.lead_char):
            asst_base = asst_base[: -len(self.lead_char)]
        return sys_part + usr_part + asst_base + lead


PROFILES: dict[ModelFamily, ModelProfile] = {
    "qwen4": ModelProfile(
        family="qwen4",
        coord_mode="pixels",
        default_effort="low",
        small_size=(448, 280),
        supports_incremental_mrope=True,
        default_temperature=0.0,
        thought_end_marker="</think>",
    ),
    "qwen3_vl": ModelProfile(
        family="qwen3_vl",
        coord_mode="grid",
        default_effort="off",
        small_size=(448, 280),
        supports_incremental_mrope=True,
        default_temperature=0.0,
        thought_end_marker="</think>",
    ),
    "inkling": ModelProfile(
        family="inkling",
        coord_mode="pixels",
        default_effort="off",
        small_size=(480, 300),
        supports_incremental_mrope=False,
        default_temperature=0.0,
        thought_end_marker="<|content_text|>",
    ),
    "glimmer": ModelProfile(
        family="glimmer",
        coord_mode="grid",
        default_effort="off",
        small_size=(448, 280),
        supports_incremental_mrope=False,
        default_temperature=0.0,
        thought_end_marker="to=user<|message|>",
    ),
    "minicpmv4_7": ModelProfile(
        family="minicpmv4_7",
        coord_mode="grid",
        default_effort="off",
        small_size=(448, 280),
        supports_incremental_mrope=False,
        default_temperature=0.0,
        thought_end_marker="</think>",
    ),
    "minicpmo": ModelProfile(
        family="minicpmo",
        coord_mode="grid",
        default_effort="off",
        small_size=(448, 280),
        supports_incremental_mrope=False,
        default_temperature=0.0,
        thought_end_marker="</think>",
    ),
    "generic": ModelProfile(
        family="generic",
        coord_mode="grid",
        default_effort="off",
        small_size=(448, 280),
        supports_incremental_mrope=False,
        default_temperature=0.0,
        thought_end_marker="</think>",
    ),
}


def get_profile(family: ModelFamily, *, coord_override: CoordMode | None = None) -> ModelProfile:
    base = PROFILES.get(family, PROFILES["generic"])
    if coord_override is not None and coord_override != base.coord_mode:
        return ModelProfile(
            family=base.family,
            coord_mode=coord_override,
            default_effort=base.default_effort,
            small_size=base.small_size,
            supports_incremental_mrope=base.supports_incremental_mrope,
            default_temperature=base.default_temperature,
            ban_tool_call=base.ban_tool_call,
            lead_char=base.lead_char,
            thought_end_marker=base.thought_end_marker,
        )
    return base
