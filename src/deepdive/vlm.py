"""Local Apple Silicon MLX VLM loader, LM Studio path resolver, DFlash2 speculative adapter, and shared utilities."""

from __future__ import annotations

import ast
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal, Optional

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

DEFAULT_MODEL_ID = "mlx-community/Qwen3-VL-32B-Instruct-4bit"

# Shared mutex preventing concurrent Metal command-buffer encoding when two MLX models
# (e.g. LivePilot local MLX MiniCPM-o foreground + FlashCUA Qwen4 background) share a process.
MLX_GPU_LOCK = threading.RLock()

ModelFamily = Literal[
    "qwen4",
    "qwen3_vl",
    "inkling",
    "glimmer",
    "minicpmv4_7",
    "minicpmo",
    "generic",
]

_REPO_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def lmstudio_models_root() -> Path:
    """Return the local LM Studio models root directory (override via DEEPDIVE_LMSTUDIO_MODELS)."""
    override = os.environ.get("DEEPDIVE_LMSTUDIO_MODELS")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".lmstudio" / "models"


def resolve_local_model_path(model_id: str) -> str:
    """Resolve a repo ID, short model name, or path against local repo models/ and ~/.lmstudio/models."""
    if not model_id:
        return model_id

    direct = Path(model_id).expanduser()
    if direct.exists():
        return str(direct.resolve())

    # Check repo models/<model_id> or models/<basename>
    short = model_id.split("/")[-1]
    for candidate in (_REPO_MODELS_DIR / model_id, _REPO_MODELS_DIR / short):
        if candidate.exists():
            return str(candidate.resolve())

    # Check ~/.lmstudio/models/<org>/<name> or ~/.lmstudio/models/*/<short>
    lms_root = lmstudio_models_root()
    if lms_root.is_dir():
        exact = lms_root / model_id
        if exact.is_dir():
            return str(exact.resolve())
        for org_dir in sorted(lms_root.iterdir()):
            if not org_dir.is_dir():
                continue
            cand = org_dir / short
            if cand.is_dir():
                return str(cand.resolve())

    return model_id


def discover_lmstudio_models() -> list[dict[str, str]]:
    """List locally installed models in ~/.lmstudio/models with config model_type."""
    lms_root = lmstudio_models_root()
    found: list[dict[str, str]] = []
    if not lms_root.is_dir():
        return found
    for cfg_path in sorted(lms_root.glob("*/*/config.json")):
        model_dir = cfg_path.parent
        rel = str(model_dir.relative_to(lms_root))
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        found.append(
            {
                "id": rel,
                "name": model_dir.name,
                "path": str(model_dir.resolve()),
                "model_type": str(cfg.get("model_type", "unknown")),
                "architectures": ",".join(cfg.get("architectures", []) or []),
            }
        )
    return found


def detect_model_family(config: Any, tokenizer: Any = None) -> ModelFamily:
    """Detect model family from MLX config and/or tokenizer vocabulary (mirrors FlashCUA profiles)."""
    mt = ""
    if isinstance(config, dict):
        mt = str(config.get("model_type", "")).lower()
    elif config is not None:
        mt = str(getattr(config, "model_type", "")).lower()

    if "qwen4" in mt:
        return "qwen4"
    if "inkling" in mt:
        return "inkling"
    if "glimmer" in mt or "muse_glimmer" in mt:
        return "glimmer"
    if "minicpmv4_7" in mt or "minicpmv" in mt:
        return "minicpmv4_7"
    if "minicpmo" in mt:
        return "minicpmo"
    if "qwen3_vl" in mt or "qwen2_vl" in mt or "qwen2_5_vl" in mt:
        return "qwen3_vl"

    if tokenizer is not None and hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        if "<|patch|>" in vocab:
            return "glimmer"
        if "<|content_image|>" in vocab and "<|content_model_end_sampling|>" in vocab:
            return "inkling"

    return "generic"


def _attach_qwen4_dflash_verify_adapter(target_model: Any) -> None:
    """Bind speculative_verify_dflash_hidden on Qwen4Exp LanguageModel instances.

    mlx_vlm 0.8.5's Qwen4Exp LanguageModel inherits Qwen3_5LanguageModel's
    rollback_speculative_cache, which triggers the Qwen3.5 verifier (expecting
    layer.input_layernorm) during DFlash verification. Routing verification
    through mlx_vlm's shared verify_forward preserves exact GDN + QSAKVCache
    rollback while capturing mixed Qwen4 target layers.
    """
    lm = getattr(target_model, "language_model", None)
    if lm is None:
        return
    cls_mod = type(lm).__module__
    if "qwen4" not in cls_mod:
        return
    if getattr(lm, "_deepdive_qwen4_dflash_bound", False):
        return

    from mlx_vlm.speculative.dflash import verify_forward

    def _qwen4_dflash_verify(verify_input, prompt_cache, target_layer_ids):
        out, tx = verify_forward(
            lm,
            verify_input,
            prompt_cache,
            capture_layer_ids=target_layer_ids,
            return_hidden=True,
            skip_logits=True,
        )
        captured = out.hidden_states[: len(target_layer_ids)]
        final_hidden = out.hidden_states[-1]
        return captured, final_hidden, tx

    lm.speculative_verify_dflash_hidden = _qwen4_dflash_verify
    lm._deepdive_qwen4_dflash_bound = True


def load_speculative_drafter(
    draft_model_id: str,
    target_model: Any,
    *,
    block_size: int = 5,
) -> tuple[Any, str]:
    """Load a speculative drafter (including SpecForge/Inco DFlash2 checkpoints) for target_model."""
    resolved = resolve_local_model_path(draft_model_id)
    path = Path(resolved)
    cfg_path = path / "config.json"

    # Handle SpecForge/Inco DFlash2 checkpoints that carry default HF "is_causal": true
    if cfg_path.is_file():
        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            raw_cfg = {}
        archs = raw_cfg.get("architectures") or []
        if "DFlash2DraftModel" in archs:
            from mlx_vlm.speculative.drafters.dflash2 import (
                DFlash2DraftModel,
                ModelConfig as DFlash2Config,
            )

            patched = dict(raw_cfg)
            patched["is_causal"] = False
            cfg = DFlash2Config.from_dict(patched)
            cfg.runtime_block_size = max(2, min(int(block_size), int(cfg.block_size)))
            dm = DFlash2DraftModel(cfg)
            dm.prefer_requested_block_size = True
            dm.dflash_initial_block_size = cfg.runtime_block_size
            dm.dflash_min_block_size = min(3, cfg.runtime_block_size)

            weight_files = sorted(path.glob("*.safetensors"))
            if not weight_files:
                raise FileNotFoundError(f"No .safetensors files in DFlash2 drafter dir: {path}")
            merged_weights: dict[str, mx.array] = {}
            for wf in weight_files:
                merged_weights.update(mx.load(str(wf)))
            dm.load_weights(list(dm.sanitize(merged_weights).items()), strict=True)
            mx.eval(dm.parameters())
            _attach_qwen4_dflash_verify_adapter(target_model)
            return dm, "dflash"

    from mlx_vlm.speculative import load_drafter

    dm, kind = load_drafter(resolved)
    if kind == "dflash":
        _attach_qwen4_dflash_verify_adapter(target_model)
    return dm, kind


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
    """Persistent in-memory Apple Silicon MLX VLM runtime with LM Studio & DFlash2 support."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        default_max_width: int = 800,
        draft_model_id: Optional[str] = None,
        draft_block_size: int = 5,
    ) -> None:
        self.model_id = model_id
        self.resolved_model_path = resolve_local_model_path(model_id)
        self.default_max_width = default_max_width
        self.draft_model_id = draft_model_id
        self.draft_block_size = draft_block_size
        self._model: Any = None
        self._processor: Any = None
        self._config: Any = None
        self._draft_model: Any = None
        self._draft_kind: Optional[str] = None
        self.family: ModelFamily = "generic"
        self.load_ms: float = 0.0
        self.draft_load_ms: float = 0.0

    @property
    def tokenizer(self) -> Any:
        if self._processor is None:
            return None
        return getattr(self._processor, "tokenizer", self._processor)

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        t0 = time.perf_counter()
        self.resolved_model_path = resolve_local_model_path(self.model_id)
        self._model, self._processor = load(self.resolved_model_path)
        self._config = self._model.config
        self.family = detect_model_family(self._config, self.tokenizer)
        self.load_ms = (time.perf_counter() - t0) * 1000.0

        if self.draft_model_id:
            td0 = time.perf_counter()
            self._draft_model, self._draft_kind = load_speculative_drafter(
                self.draft_model_id,
                self._model,
                block_size=self.draft_block_size,
            )
            self.draft_load_ms = (time.perf_counter() - td0) * 1000.0

    def speculative_kwargs(self) -> dict[str, Any]:
        """Return generate/stream_generate kwargs for the attached drafter, if any."""
        if self._draft_model is None or not self._draft_kind:
            return {}
        kw: dict[str, Any] = {
            "draft_model": self._draft_model,
            "draft_kind": self._draft_kind,
        }
        if self._draft_kind == "dflash":
            kw["draft_block_size"] = self.draft_block_size
        return kw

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
            **self.speculative_kwargs(),
        )
        mx.clear_cache()
        return (time.perf_counter() - t0) * 1000.0
