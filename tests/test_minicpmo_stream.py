"""Offline unit tests for MiniCPM-o 4.5 MLX streaming KV, RoPE eviction, HD slicing, and protocol."""

from __future__ import annotations

import base64
import unittest

import mlx.core as mx
import numpy as np
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.qwen3_vl.language import Qwen3VLRotaryEmbedding
from PIL import Image

from deepdive.duplex.protocol import AgentStateMessage, AudioChunkMessage
from deepdive.minicpmo.agent_server import parse_minicpm_command
from deepdive.minicpmo.duplex_engine import _is_balanced_json_object
from deepdive.minicpmo.stream_decoder import (
    drop_tokens_from_kv_cache_mlx,
    realign_rotary_suffix_mlx,
)
from deepdive.minicpmo.vision_slice import get_sliced_grid, slice_image


class TestMiniCPMOStreamPrimitives(unittest.TestCase):
    def test_realign_rotary_matches_qwen3_mrope_1d(self) -> None:
        """RoPE delta realignment must exactly match applying Qwen3VLRotaryEmbedding at new positions."""
        rope_theta = 1_000_000.0
        head_dim = 128
        rope = Qwen3VLRotaryEmbedding(
            dim=head_dim,
            max_position_embeddings=40960,
            base=rope_theta,
            rope_scaling={"type": "default", "mrope_section": [24, 20, 20]},
        )

        mx.random.seed(42)
        raw_k = mx.random.normal((1, 8, 12, head_dim), dtype=mx.float32)
        dummy_q = mx.zeros((1, 32, 12, head_dim), dtype=mx.float32)

        old_pos_1d = mx.arange(150, 162, dtype=mx.int32)
        new_pos_1d = mx.arange(40, 52, dtype=mx.int32)
        old_pos_3d = mx.broadcast_to(old_pos_1d[None, None, :], (3, 1, 12))
        new_pos_3d = mx.broadcast_to(new_pos_1d[None, None, :], (3, 1, 12))

        _, k_at_old = rope.apply_rotary(dummy_q, raw_k, old_pos_3d, unsqueeze_dim=1)
        _, k_at_new_direct = rope.apply_rotary(dummy_q, raw_k, new_pos_3d, unsqueeze_dim=1)
        k_realigned = realign_rotary_suffix_mlx(k_at_old, old_pos_1d, new_pos_1d, rope_theta=rope_theta)

        mx.eval(k_at_new_direct, k_realigned)
        max_err = float(mx.max(mx.abs(k_realigned - k_at_new_direct)).item())
        self.assertLess(max_err, 1e-4, f"RoPE realign mismatch: max_err={max_err}")

    def test_drop_tokens_from_kv_cache_preserves_prefix_and_realigns_suffix(self) -> None:
        rope_theta = 1_000_000.0
        head_dim = 128
        rope = Qwen3VLRotaryEmbedding(
            dim=head_dim,
            max_position_embeddings=40960,
            base=rope_theta,
            rope_scaling={"type": "default", "mrope_section": [24, 20, 20]},
        )

        mx.random.seed(7)
        total_len = 20
        preserve = 6
        drop_len = 8
        suffix_len = total_len - preserve - drop_len

        raw_k = mx.random.normal((1, 8, total_len, head_dim), dtype=mx.float32)
        raw_v = mx.random.normal((1, 8, total_len, head_dim), dtype=mx.float32)
        dummy_q = mx.zeros((1, 32, total_len, head_dim), dtype=mx.float32)
        pos_3d = mx.broadcast_to(mx.arange(total_len, dtype=mx.int32)[None, None, :], (3, 1, total_len))
        _, k_rot = rope.apply_rotary(dummy_q, raw_k, pos_3d, unsqueeze_dim=1)

        cache = [KVCache(), KVCache()]
        for c in cache:
            c.update_and_fetch(k_rot, raw_v)

        ok = drop_tokens_from_kv_cache_mlx(cache, length=drop_len, preserve=preserve, rope_theta=rope_theta)
        self.assertTrue(ok)
        self.assertEqual(cache[0].offset, preserve + suffix_len)
        self.assertEqual(cache[0].keys.shape[-2], preserve + suffix_len)

        # Prefix must be untouched
        prefix_err = float(mx.max(mx.abs(cache[0].keys[..., :preserve, :] - k_rot[..., :preserve, :])).item())
        self.assertEqual(prefix_err, 0.0)

        # Suffix keys must match direct RoPE at [preserve, preserve + suffix_len)
        raw_suffix_k = raw_k[..., preserve + drop_len :, :]
        target_pos = mx.broadcast_to(
            mx.arange(preserve, preserve + suffix_len, dtype=mx.int32)[None, None, :],
            (3, 1, suffix_len),
        )
        _, expected_suffix_k = rope.apply_rotary(
            mx.zeros((1, 32, suffix_len, head_dim), dtype=mx.float32),
            raw_suffix_k,
            target_pos,
            unsqueeze_dim=1,
        )
        suffix_err = float(mx.max(mx.abs(cache[0].keys[..., preserve:, :] - expected_suffix_k)).item())
        self.assertLess(suffix_err, 1e-4)

        # Suffix values must be exact copy
        val_err = float(mx.max(mx.abs(cache[0].values[..., preserve:, :] - raw_v[..., preserve + drop_len :, :])).item())
        self.assertEqual(val_err, 0.0)

    def test_vision_slicing_1280x800(self) -> None:
        img = Image.new("RGB", (1280, 800), color=(120, 140, 160))

        # Overview mode (max_slice_nums=1): no slicing, dimensions multiple of 14
        src1, patches1, grid1 = slice_image(img, max_slice_nums=1)
        self.assertIsNone(grid1)
        self.assertEqual(patches1, [])
        self.assertEqual(src1.size[0] % 14, 0)
        self.assertEqual(src1.size[1] % 14, 0)

        # HD mode (max_slice_nums=4): grid should be (2, 2) or (3, 1) matching 1.6 aspect ratio
        grid4 = get_sliced_grid((1280, 800), max_slice_nums=4)
        self.assertIsNotNone(grid4)
        src4, patches4, grid4_out = slice_image(img, max_slice_nums=4)
        self.assertEqual(grid4, grid4_out)
        self.assertEqual(len(patches4), grid4[1])
        self.assertEqual(len(patches4[0]), grid4[0])
        for row in patches4:
            for patch in row:
                self.assertEqual(patch.size[0] % 14, 0)
                self.assertEqual(patch.size[1] % 14, 0)

    def test_balanced_json_detection(self) -> None:
        self.assertFalse(_is_balanced_json_object('{"m":"hi","actions":[{"op":"click"'))
        self.assertTrue(_is_balanced_json_object('{"m":"hi","actions":[{"op":"click","bbox":[1,2,3,4]}]}'))
        self.assertFalse(_is_balanced_json_object('{"m":"brace } inside string"'))
        self.assertTrue(_is_balanced_json_object('{"m":"brace } inside string","actions":[]}'))

    def test_audio_and_state_protocol_roundtrip(self) -> None:
        pcm = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        msg = AudioChunkMessage(
            chunk_id=1,
            sample_rate=16000,
            pcm_f32_b64=base64.b64encode(pcm.tobytes()).decode("ascii"),
            rms=0.28,
            is_speech=True,
        )
        restored = AudioChunkMessage.model_validate_json(msg.model_dump_json())
        self.assertEqual(restored.chunk_id, 1)
        self.assertTrue(restored.is_speech)
        arr = np.frombuffer(base64.b64decode(restored.pcm_f32_b64), dtype=np.float32)
        np.testing.assert_allclose(arr, pcm)

        st = AgentStateMessage(phase="observing", step=3, kv_tokens=1024, listen_count=2, duplex_mode="native_duplex")
        st2 = AgentStateMessage.model_validate_json(st.model_dump_json())
        self.assertEqual(st2.kv_tokens, 1024)
        self.assertEqual(st2.listen_count, 2)

    def test_minicpm_json_repair_space_coords_and_missing_bracket(self) -> None:
        raw1 = '{"m":"点购物车","actions":[{"op":"click","bbox":[903 12 964 51]}}'
        mem, op, params, _ = parse_minicpm_command(raw1)
        self.assertEqual(mem, "点购物车")
        self.assertEqual(op, "click")
        self.assertEqual(params["bbox"], [903, 12, 964, 51])

        raw2 = '{"m":"点按钮","actions":[{"op":"click","bbox":"935 41"}]}'
        _, op2, params2, _ = parse_minicpm_command(raw2)
        self.assertEqual(op2, "click")
        self.assertEqual(params2["bbox"], [935, 41, 935, 41])


if __name__ == "__main__":
    unittest.main()
