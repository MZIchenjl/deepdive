"""Offline tests for general agent self-correction primitives (crosshair, ROI NO_CHG, compaction, verify gate)."""

from __future__ import annotations

import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from deepdive.duplex.agent_server import (
    DuplexAgentServer,
    _ack_is_click_no_chg,
    _draw_click_crosshair,
)
from deepdive.duplex.browser_node import DuplexBrowserNode
from deepdive.duplex.protocol import ActionAckMessage, FrameMessage


def _make_frame_msg(w: int = 1280, h: int = 800) -> FrameMessage:
    img = Image.new("RGB", (w, h), color=(240, 244, 248))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return FrameMessage(
        frame_id=1,
        ts=0.0,
        diff=0.0,
        inflight_network=0,
        url="http://127.0.0.1:8000/test",
        scroll_y=0.0,
        max_scroll_y=1000.0,
        viewport_height=h,
        jpeg_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
    )


class _DummyVLM:
    model_id = "dummy/model-32B"
    _model = object()
    _processor = object()
    _config = {"model_type": "qwen3_vl"}

    def ensure_loaded(self) -> None:
        return


class TestAgentSelfCorrectionPrimitives(unittest.TestCase):
    def test_draw_click_crosshair_marks_exact_pixel(self) -> None:
        src = Image.new("RGB", (1280, 800), color=(20, 20, 20))
        marked = _draw_click_crosshair(src, [500.0, 250.0])
        # Original image must be untouched
        self.assertEqual(src.getpixel((640, 200)), (20, 20, 20))
        # Red crosshair center pixel at (640, 200)
        self.assertEqual(marked.getpixel((640, 200)), (239, 68, 68))

    def test_ack_is_click_no_chg_respects_local_roi_and_batch_abort(self) -> None:
        # Small global diff BUT 25 local ROI pixels changed (e.g. stepper '1' -> '2') => NOT NO_CHG
        ack_small_ok = ActionAckMessage(
            cmd_id=1,
            action="click",
            status="ok",
            based_on_frame_id=1,
            executed_at_frame_id=2,
            elapsed_ms=10.0,
            visual_diff=0.06,
            local_diff=0.7,
            local_changed_px=25,
        )
        self.assertFalse(_ack_is_click_no_chg(ack_small_ok))

        # Both global and local ROI zero => TRUE NO_CHG
        ack_dead = ActionAckMessage(
            cmd_id=2,
            action="click",
            status="ok",
            based_on_frame_id=2,
            executed_at_frame_id=3,
            elapsed_ms=10.0,
            visual_diff=0.02,
            local_diff=0.0,
            local_changed_px=0,
        )
        self.assertTrue(_ack_is_click_no_chg(ack_dead))

        # Aborted batch always flags NO_CHG even if op #1 caused initial global diff
        ack_aborted = ActionAckMessage(
            cmd_id=3,
            action="batch",
            status="ok",
            based_on_frame_id=3,
            executed_at_frame_id=4,
            elapsed_ms=10.0,
            visual_diff=1.5,
            local_diff=0.0,
            local_changed_px=0,
            error="batch_aborted at op #3/5: consecutive clicks caused no visual change",
        )
        self.assertTrue(_ack_is_click_no_chg(ack_aborted))

    def test_verify_done_uses_full_res_without_memory_bias(self) -> None:
        server = DuplexAgentServer(vlm=_DummyVLM(), max_width=768)  # type: ignore[arg-type]
        frame = _make_frame_msg(1280, 800)
        seen_image_sizes: list[tuple[int, int]] = []

        def _fake_generate(model, processor, prompt, image=None, **kwargs):
            assert image is not None and len(image) == 1
            seen_image_sizes.append(image[0].size)
            return SimpleNamespace(text='{"ok": false, "gap": "Item B missing from summary"}')

        with (
            patch("deepdive.duplex.agent_server.apply_chat_template", return_value="PROMPT"),
            patch("deepdive.duplex.agent_server.generate", side_effect=_fake_generate),
        ):
            ok, gap = server._verify_done(frame, goal="Complete A and B", directives=[])

        self.assertFalse(ok)
        self.assertIn("Item B", gap)
        self.assertEqual(seen_image_sizes, [(1280, 800)])

    def test_compact_history_text_only_and_bounded(self) -> None:
        server = DuplexAgentServer(vlm=_DummyVLM(), max_width=768)  # type: ignore[arg-type]
        seen_images: list[object] = []

        def _fake_generate(model, processor, prompt, image=None, **kwargs):
            seen_images.append(image)
            return SimpleNamespace(text="Verified A done; B still pending; reached scroll y=1200.")

        with (
            patch("deepdive.duplex.agent_server.apply_chat_template", return_value="PROMPT"),
            patch("deepdive.duplex.agent_server.generate", side_effect=_fake_generate),
        ):
            summary = server._compact_history(
                goal="Do A and B",
                prev_summary="",
                steps_chunk=["#1 scroll(500)->y:0->500", "#2 click([1,2,3,4])->diff=2.1"],
            )

        self.assertEqual(seen_images, [None])
        self.assertIn("Verified A done", summary)

    def test_infer_step_uses_full_res_on_retry_crosshair_and_resized_normally(self) -> None:
        server = DuplexAgentServer(vlm=_DummyVLM(), max_width=768)  # type: ignore[arg-type]
        frame = _make_frame_msg(1280, 800)
        seen_sizes: list[tuple[int, int]] = []

        def _fake_generate(model, processor, prompt, image=None, **kwargs):
            assert image is not None and len(image) == 1
            seen_sizes.append(image[0].size)
            return SimpleNamespace(text='{"m":"ok","actions":[{"op":"wait","ms":200}]}')

        with (
            patch("deepdive.duplex.agent_server.apply_chat_template", return_value="PROMPT"),
            patch("deepdive.duplex.agent_server.generate", side_effect=_fake_generate),
        ):
            server._infer_step(
                frame,
                goal="Test",
                directives=[],
                memory="",
                compacted_summary="",
                compacted_up_to=0,
                history=[],
            )
            server._infer_step(
                frame,
                goal="Test",
                directives=[],
                memory="",
                compacted_summary="",
                compacted_up_to=0,
                history=[],
                pending_alert="LAST_CLICK_NO_CHG",
                retry_hd_crosshair=[500.0, 500.0],
            )

        self.assertEqual(seen_sizes, [(768, 480), (1280, 800)])

    def test_resolve_point_and_box_supports_2_elem_bbox_and_rejects_empty(self) -> None:
        node = DuplexBrowserNode(viewport_width=1280, viewport_height=800)
        # 2-element bbox [nx, ny] must NOT silently fall back to (500, 500)
        px, py, box = node._resolve_point_and_box({"bbox": [713, 728]})
        self.assertAlmostEqual(px, 713 / 1000.0 * 1280.0)
        self.assertAlmostEqual(py, 728 / 1000.0 * 800.0)
        self.assertIsNone(box)

        # 4-element bbox
        px4, py4, box4 = node._resolve_point_and_box({"bbox": [100, 200, 300, 400]})
        self.assertAlmostEqual(px4, 256.0)
        self.assertAlmostEqual(py4, 240.0)
        self.assertEqual(box4, (128, 160, 384, 320))

        # Missing coordinates must raise instead of clicking (500, 500)
        with self.assertRaises(ValueError):
            node._resolve_point_and_box({})


if __name__ == "__main__":
    unittest.main()
