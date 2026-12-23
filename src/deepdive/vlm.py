"""Local Apple Silicon MLX VLM loader and shared image/JSON utilities."""

from __future__ import annotations

import ast
import json
import re
import time
from typing import Any

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

DEFAULT_MODEL_ID = "mlx-community/Qwen3-VL-32B-Instruct-4bit"


def _resize_for_vlm(img: Image.Image, max_width: int) -> Image.Image:
    if img.width <= max_width:
        return img
    scale = max_width / float(img.width)
    new_h = max(1, int(round(img.height * scale)))
    return img.resize((max_width, new_h), Image.Resampling.BILINEAR)


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start != -1:
        # Parse the FIRST balanced JSON object cleanly (handles trailing text or duplicate JSON blocks)
        try:
            obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        end = cleaned.rfind("}")
        if end > start:
            snippet = cleaned[start : end + 1]
            # Fallback for Python-style literals (True/False/None/single quotes)
            try:
                val = ast.literal_eval(snippet)
                if isinstance(val, dict):
                    return val
            except Exception:
                pass

    raise ValueError(f"Could not parse JSON from VLM output: {text!r}")


class LocalVLMEngine:
    """Persistent in-memory Apple Silicon MLX VLM runtime."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        default_max_width: int = 800,
    ) -> None:
        self.model_id = model_id
        self.default_max_width = default_max_width
        self._model = None
        self._processor = None
        self._config = None
        self.load_ms: float = 0.0

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        t0 = time.perf_counter()
        self._model, self._processor = load(self.model_id)
        self._config = self._model.config
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def warmup(self) -> float:
        """Run one tiny forward pass to compile Metal shaders ahead of timed steps."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        tiny = Image.new("RGB", (256, 160), color=(240, 240, 240))
        prompt = apply_chat_template(
            self._processor,
            self._config,
            "Reply with OK.",
            num_images=1,
        )
        generate(
            self._model,
            self._processor,
            prompt,
            image=[tiny],
            max_tokens=4,
            temperature=0.0,
            verbose=False,
        )
        return (time.perf_counter() - t0) * 1000.0
