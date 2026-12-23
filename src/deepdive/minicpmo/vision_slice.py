"""Dynamic HD image slicing and MLX vision embedding encoder for MiniCPM-o 4.5.

Ports MiniCPMVImageProcessor's adaptive grid slicing onto Apple Silicon MLX so
continuous observation frames cost only 64 tokens (max_slice_nums=1), while
precision UI grounding steps can dynamically upscale to 1 + M*N HD slices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import mlx.core as mx
import numpy as np
from PIL import Image


@dataclass
class EncodedVisionFrame:
    """Encoded MiniCPM-o vision embeddings for one frame."""

    slice_embeds: mx.array  # [num_slices, 64, hidden_size]
    grid: Optional[Tuple[int, int]]  # (cols, rows) when sliced, else None
    source_size: Tuple[int, int]  # (w, h) of overview image

    @property
    def num_slices(self) -> int:
        return int(self.slice_embeds.shape[0])

    @property
    def total_visual_tokens(self) -> int:
        return int(self.slice_embeds.shape[0] * self.slice_embeds.shape[1])


def _ensure_divide(length: float, patch_size: int) -> int:
    return max(round(length / patch_size) * patch_size, patch_size)


def find_best_resize(
    original_size: Tuple[float, float],
    scale_resolution: int = 448,
    patch_size: int = 14,
    *,
    allow_upscale: bool = False,
) -> Tuple[int, int]:
    width, height = float(original_size[0]), float(original_size[1])
    if (width * height > scale_resolution * scale_resolution) or allow_upscale:
        ratio = width / max(height, 1e-6)
        height = int(scale_resolution / math.sqrt(max(ratio, 1e-6)))
        width = int(height * ratio)
    best_width = _ensure_divide(width, patch_size)
    best_height = _ensure_divide(height, patch_size)
    return best_width, best_height


def get_sliced_grid(
    image_size: Tuple[int, int],
    max_slice_nums: int = 4,
    *,
    scale_resolution: int = 448,
    never_split: bool = False,
) -> Optional[Tuple[int, int]]:
    """Compute optimal (cols, rows) HD slice grid matching MiniCPM-o 4.5 processor."""
    original_width, original_height = image_size
    if original_width <= 0 or original_height <= 0 or max_slice_nums <= 1 or never_split:
        return None

    log_ratio = math.log(original_width / original_height)
    ratio = (original_width * original_height) / float(scale_resolution * scale_resolution)
    multiple = min(math.ceil(ratio), max_slice_nums)
    if multiple <= 1:
        return None

    candidate_counts: list[int] = []
    for n in (multiple - 1, multiple, multiple + 1):
        if 1 < n <= max_slice_nums:
            candidate_counts.append(n)

    candidate_grids: list[Tuple[int, int]] = []
    for count in candidate_counts:
        for m in range(1, count + 1):
            if count % m == 0:
                candidate_grids.append((m, count // m))

    if not candidate_grids:
        return None

    best_grid = candidate_grids[0]
    min_error = float("inf")
    for cols, rows in candidate_grids:
        err = abs(log_ratio - math.log(cols / rows))
        if err < min_error:
            min_error = err
            best_grid = (cols, rows)
    return best_grid


def _get_refine_size(
    original_size: Tuple[int, int],
    grid: Tuple[int, int],
    scale_resolution: int = 448,
    patch_size: int = 14,
    *,
    allow_upscale: bool = True,
) -> Tuple[int, int]:
    width, height = original_size
    grid_x, grid_y = grid
    refine_width = _ensure_divide(width, grid_x)
    refine_height = _ensure_divide(height, grid_y)

    grid_width = refine_width / grid_x
    grid_height = refine_height / grid_y
    best_cell = find_best_resize(
        (grid_width, grid_height),
        scale_resolution=scale_resolution,
        patch_size=patch_size,
        allow_upscale=allow_upscale,
    )
    return best_cell[0] * grid_x, best_cell[1] * grid_y


def _split_to_patches(image: Image.Image, grid: Tuple[int, int]) -> list[list[Image.Image]]:
    width, height = image.size
    grid_x = width // grid[0]
    grid_y = height // grid[1]
    rows: list[list[Image.Image]] = []
    for y in range(0, grid_y * grid[1], grid_y):
        row: list[Image.Image] = []
        for x in range(0, grid_x * grid[0], grid_x):
            row.append(image.crop((x, y, x + grid_x, y + grid_y)))
        rows.append(row)
    return rows


def slice_image(
    image: Image.Image,
    *,
    max_slice_nums: int = 1,
    scale_resolution: int = 448,
    patch_size: int = 14,
    never_split: bool = False,
) -> Tuple[Image.Image, list[list[Image.Image]], Optional[Tuple[int, int]]]:
    """Slice a PIL image into (overview_source, 2d_patch_grid, grid_shape)."""
    rgb = image.convert("RGB")
    original_size = rgb.size
    best_grid = get_sliced_grid(
        original_size,
        max_slice_nums=max_slice_nums,
        scale_resolution=scale_resolution,
        never_split=never_split,
    )
    if best_grid is None:
        best_size = find_best_resize(
            original_size,
            scale_resolution=scale_resolution,
            patch_size=patch_size,
            allow_upscale=True,
        )
        source = rgb.resize(best_size, resample=Image.Resampling.BICUBIC)
        return source, [], None

    source_size = find_best_resize(
        original_size,
        scale_resolution=scale_resolution,
        patch_size=patch_size,
        allow_upscale=False,
    )
    source = rgb.resize(source_size, resample=Image.Resampling.BICUBIC)
    refine_size = _get_refine_size(
        original_size,
        best_grid,
        scale_resolution=scale_resolution,
        patch_size=patch_size,
        allow_upscale=True,
    )
    refined = rgb.resize(refine_size, resample=Image.Resampling.BICUBIC)
    patches = _split_to_patches(refined, best_grid)
    return source, patches, best_grid


def _pil_to_normalized_chw(
    img: Image.Image,
    patch_size: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    chw = np.transpose(arr, (2, 0, 1))
    h, w = arr.shape[0], arr.shape[1]
    tgt = np.array([h // patch_size, w // patch_size], dtype=np.int32)
    return chw, tgt


def encode_image_slices(
    model: Any,
    image: Image.Image,
    *,
    max_slice_nums: int = 1,
    scale_resolution: int = 448,
    patch_size: int = 14,
) -> EncodedVisionFrame:
    """Slice and run MiniCPM-o SigLIP2 vision_tower + 64-query Resampler on MLX."""
    source, patches_2d, grid = slice_image(
        image,
        max_slice_nums=max_slice_nums,
        scale_resolution=scale_resolution,
        patch_size=patch_size,
    )

    pil_list = [source]
    for row in patches_2d:
        pil_list.extend(row)

    pixels_list: list[np.ndarray] = []
    tgts_list: list[np.ndarray] = []
    for item in pil_list:
        chw, tgt = _pil_to_normalized_chw(item, patch_size=patch_size)
        pixels_list.append(chw)
        tgts_list.append(tgt)

    tgt_arr = np.stack(tgts_list, axis=0)
    vision_states = model.get_vision_embedding([pixels_list], [tgt_arr])
    if not vision_states or not isinstance(vision_states[0], mx.array):
        raise RuntimeError("MiniCPM-o get_vision_embedding returned empty embeddings")

    slice_embeds = vision_states[0]  # [num_slices, 64, hidden_size]
    mx.eval(slice_embeds)
    return EncodedVisionFrame(
        slice_embeds=slice_embeds,
        grid=grid,
        source_size=source.size,
    )


def build_vision_embed_sequence(
    encoded: EncodedVisionFrame,
    embed_tokens_fn: Any,
    *,
    im_start_id: int,
    im_end_id: int,
    slice_start_id: int,
    slice_end_id: int,
    newline_id: Optional[int] = None,
    include_grid_newlines: bool = False,
) -> mx.array:
    """Interleave <image>/<img>/</image> and optional <slice>/<patch>/</slice> tokens.

    For native_duplex mode, include_grid_newlines=False matches MiniCPMODuplex.streaming_prefill.
    For kv_stream chat mode, include_grid_newlines=True matches MiniCPMVImageProcessor grid layout.
    """
    im_start = embed_tokens_fn(im_start_id)
    im_end = embed_tokens_fn(im_end_id)
    parts: list[mx.array] = [im_start, encoded.slice_embeds[0], im_end]

    if encoded.num_slices > 1:
        sl_start = embed_tokens_fn(slice_start_id)
        sl_end = embed_tokens_fn(slice_end_id)
        nl = embed_tokens_fn(newline_id) if (include_grid_newlines and newline_id is not None) else None
        cols = encoded.grid[0] if encoded.grid is not None else (encoded.num_slices - 1)

        # Match MiniCPMVImageProcessor.get_slice_image_placeholder: no leading '\n' before first <slice>
        for idx in range(1, encoded.num_slices):
            parts.append(sl_start)
            parts.append(encoded.slice_embeds[idx])
            parts.append(sl_end)
            patch_idx = idx - 1
            if nl is not None and (patch_idx + 1) % cols == 0 and idx < encoded.num_slices - 1:
                parts.append(nl)

    out = mx.concatenate([p.astype(im_start.dtype) for p in parts], axis=0)
    return out
