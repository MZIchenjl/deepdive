"""Offline unit tests for FlashCUA RIL parser, model profiles, and LM Studio model resolution."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deepdive.flashcua.profiles import get_profile
from deepdive.flashcua.ril import (
    RILReader,
    closing_kind,
    normalize_ril_program,
    ril_step_to_action,
    validate_ril_step,
)
from deepdive.vlm import detect_model_family, discover_lmstudio_models, resolve_local_model_path


class TestFlashCUARIL(unittest.TestCase):
    def test_streaming_reader_emits_typed_text_incrementally_and_events(self) -> None:
        reader = RILReader()
        chunks = ['«type!"Hel', 'lo\\nWor', 'ld">key!return»']
        steps = []
        for ch in chunks:
            steps.extend(reader.feed(ch))

        text_chunks = [s[1] for s in steps if s[0] == "text"]
        events = [s for s in steps if s[0] == "event"]
        self.assertEqual("".join(text_chunks), "Hello\nWorld")
        self.assertGreaterEqual(len(text_chunks), 2)
        self.assertEqual(events, [("event", "key", ["return"], [])])

    def test_reader_recovers_from_double_guillemet_prefix(self) -> None:
        reader = RILReader()
        steps = reader.feed("«some accidental prose\n«click!400,250»")
        events = [s for s in steps if s[0] == "event"]
        self.assertEqual(events, [("event", "click", ["400", "250"], [])])

    def test_normalize_ril_handles_alt_brackets_missing_quote_and_one_event(self) -> None:
        norm, done = normalize_ril_program("「click!511,413」", finished=True, one=True)
        self.assertTrue(done)
        self.assertEqual(norm, "«click!511,413»")

        # Missing closing quote on type! before »
        norm2, done2 = normalize_ril_program('«type!"hello world»', finished=True, one=True)
        self.assertTrue(done2)
        self.assertEqual(norm2, '«type!"hello world"»')

        # one=True terminates at first event even if model tries to chain >
        norm3, done3 = normalize_ril_program("«click!100,200>scroll!-5»", finished=True, one=True)
        self.assertTrue(done3)
        self.assertEqual(norm3, "«click!100,200»")

        # noop! ends program immediately
        norm4, done4 = normalize_ril_program("«noop!»", finished=False, one=True)
        self.assertTrue(done4)
        self.assertEqual(norm4, "«noop!»")

    def test_closing_kind_distinguishes_prose_done_and_command(self) -> None:
        self.assertEqual(closing_kind("All items purchased."), "sentence")
        self.assertEqual(closing_kind("done!"), "done")
        self.assertEqual(closing_kind("«click!10,20»"), "")
        self.assertEqual(closing_kind("click!10,20"), "")

    def test_validate_and_translate_pixel_and_grid_coords(self) -> None:
        step = ("event", "click", ["400", "250"], ["shift"])
        self.assertIsNone(validate_ril_step(step))
        act = ril_step_to_action(step, coord_units=(799, 499))
        self.assertIsNotNone(act)
        assert act is not None
        name, params = act
        self.assertEqual(name, "click")
        self.assertAlmostEqual(params["x"], 500.63, places=1)
        self.assertAlmostEqual(params["y"], 501.0, places=1)
        self.assertEqual(params["modifiers"], ["Shift"])

        # Scroll sign inversion: FlashCUA negative N = scroll down -> CDP positive delta_y
        s_step = ("event", "scroll", ["-6"], [])
        self.assertIsNone(validate_ril_step(s_step))
        s_act = ril_step_to_action(s_step, coord_units=(799, 499))
        self.assertEqual(s_act, ("scroll", {"delta_y": 720.0, "delta_x": 0.0}))

        # Invalid args produce model-readable error
        bad = ("event", "click", ["123"], [])
        self.assertIsNotNone(validate_ril_step(bad))


class TestFlashCUAProfilesAndModelResolver(unittest.TestCase):
    def test_extract_thought_holds_back_until_marker_arrives(self) -> None:
        q4 = get_profile("qwen4")
        # While still streaming inside <think>, answer MUST stay empty
        th, ans = q4.extract_thought_and_answer("Scrolling down with scroll!-3 to find item", "low", finished=False)
        self.assertIn("Scrolling down", th)
        self.assertEqual(ans, "")

        # Once </think> arrives, answer is cleanly separated
        th2, ans2 = q4.extract_thought_and_answer(
            "Need to scroll.\n</think>\n«scroll!-6»", "low", finished=True
        )
        self.assertEqual(th2, "Need to scroll.")
        self.assertEqual(ans2, "«scroll!-6»")

        # effort="off" restores prefilled '«'
        th3, ans3 = q4.extract_thought_and_answer("click!384,240»", "off", finished=True)
        self.assertEqual(th3, "")
        self.assertEqual(ans3, "«click!384,240»")

        # Glimmer holds back to=self reasoning until to=user<|message|>
        gl = get_profile("glimmer")
        g_th, g_ans = gl.extract_thought_and_answer(" to=self<|message|>Scanning page", "low", finished=False)
        self.assertEqual(g_ans, "")
        g_th2, g_ans2 = gl.extract_thought_and_answer(
            " to=self<|message|>Found button<|eom|><|start|>assistant to=user<|message|>«click!500,500»",
            "low",
            finished=True,
        )
        self.assertEqual(g_th2, "Found button")
        self.assertEqual(g_ans2, "«click!500,500»")

    def test_history_turn_strips_prose_before_guillemet(self) -> None:
        q4 = get_profile("qwen4")
        rendered = q4.format_assistant_history_turn(
            command_text="Found button.\n\n«click!300,200»",
            thought="Click it.",
            effort="low",
        )
        self.assertNotIn("Found button", rendered)
        self.assertIn("</think>«click!300,200»<|im_end|>", rendered)
        self.assertNotIn("««", rendered)

    def test_direct_prompt_disables_thinking_for_qwen4_inkling_glimmer(self) -> None:
        q4_p = get_profile("qwen4").format_direct_prompt("SYS", "USR", has_image=True)
        self.assertIn("Reasoning effort is set to off.", q4_p)
        self.assertTrue(q4_p.endswith("<think></think>"))

        ink_p = get_profile("inkling").format_direct_prompt("SYS", "USR", has_image=True)
        self.assertIn("Thinking effort level: 0", ink_p)
        self.assertTrue(ink_p.endswith("<|message_model|><|content_text|>"))

        gl_p = get_profile("glimmer").format_direct_prompt("SYS", "USR", has_image=True)
        self.assertIn("<|patch|>", gl_p)
        self.assertTrue(gl_p.endswith("<|start|>assistant to=user<|message|>"))

    def test_lmstudio_model_resolver_and_family_detection(self) -> None:
        self.assertEqual(detect_model_family({"model_type": "qwen4_moe"}), "qwen4")
        self.assertEqual(detect_model_family({"model_type": "inkling2_loop"}), "inkling")
        self.assertEqual(detect_model_family({"model_type": "muse_glimmer"}), "glimmer")
        self.assertEqual(detect_model_family({"model_type": "minicpmv4_7"}), "minicpmv4_7")
        self.assertEqual(detect_model_family({"model_type": "minicpmo"}), "minicpmo")

        with tempfile.TemporaryDirectory() as tmp:
            m_dir = Path(tmp) / "acme" / "MyTest-VLM-4bit"
            m_dir.mkdir(parents=True)
            (m_dir / "config.json").write_text(
                json.dumps({"model_type": "minicpmv4_7", "architectures": ["MiniCPMV4_7"]}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"DEEPDIVE_LMSTUDIO_MODELS": tmp}):
                # Resolve by org/name and by short name
                self.assertEqual(resolve_local_model_path("acme/MyTest-VLM-4bit"), str(m_dir.resolve()))
                self.assertEqual(resolve_local_model_path("MyTest-VLM-4bit"), str(m_dir.resolve()))
                found = discover_lmstudio_models()
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0]["model_type"], "minicpmv4_7")

    def test_recorder_places_goal_bar_in_bottom_hud_not_top(self) -> None:
        from PIL import Image
        from deepdive.recorder import GOAL_BAR_HEIGHT, HUD_HEIGHT, OverlayState, VideoRecorder

        rec = VideoRecorder(width=1280, height=800, pinned_goal="GlowWatch ×1 · MiniVac ×1")
        viewport = Image.new("RGB", (1280, 800), color=(240, 244, 248))
        ov = OverlayState(badge="CDP CLICK", instruction="Cmd #1 click(600, 400)", explanation="VLM 650ms")
        canvas = rec._render_canvas(
            viewport,
            ov,
            0.0,
            5.2,
            pinned_goal="GlowWatch ×1 · MiniVac ×1",
            has_goal_bar=True,
            hud_h=HUD_HEIGHT,
        )
        self.assertEqual(canvas.size, (1280, 800 + GOAL_BAR_HEIGHT + HUD_HEIGHT))
        # Top edge must be untouched browser viewport (no top bar!)
        self.assertEqual(canvas.getpixel((10, 10)), (240, 244, 248))
        # Goal strip sits right below viewport at y=800 with sky-blue accent border
        self.assertEqual(canvas.getpixel((10, 800)), (56, 189, 248))
        self.assertEqual(canvas.getpixel((6, 820)), (11, 18, 32))


if __name__ == "__main__":
    unittest.main()
