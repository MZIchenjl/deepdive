# DeepDive

Zero-prior full-duplex local visual Web control engine for Apple Silicon (CDP Screencast + persistent WebSocket + local MLX / LM Studio VLMs + FlashCUA RIL streaming + LivePilot dual-layer voice bus + live HUD MP4 recording).

See [COMPARISON.md](./COMPARISON.md) for M5 Max 128GB benchmark results comparing `Qwen4-35B-A3B` (FlashCUA RIL + incremental 3D MRoPE KV vs Compact JSON vs `DFlash2`), `Muse-Glimmer-1.5-30B`, `Inkling-2-Mini`, `Qwen3-VL` (`8B` / `30B-A3B` / `32B`), `MiniCPM-o 4.5`, and LivePilot dual-layer voice preemption, along with recorded MP4 runs.

## Architecture

- **`src/deepdive/vlm.py`**: Local Apple Silicon MLX VLM loader with automatic `~/.lmstudio/models` & `models/` resolution (`--list-models`), model-family detection (`qwen4`, `qwen3_vl`, `inkling`, `glimmer`, `minicpmv4_7`, `minicpmo`), SpecForge/Inco `DFlash2` speculative drafter adapter, and shared `MLX_GPU_LOCK`.
- **`src/deepdive/flashcua/`**: FlashCUA-inspired real-time streaming execution engine (`--backend flashcua`):
  - `ril.py`: Streaming `RILReader` state machine, tolerant `normalize_ril_program`, validator, and coordinate/action translator (`«click!X,Y»`, `«scroll!-6»`, incremental `«type!"..."»`, `noop!`, `done!`).
  - `profiles.py`: Model-specific chat templates and coordinate profiles (native frame pixels for `Qwen4`/`Inkling`; `0..999` grid for `Glimmer`/`Qwen3-VL`/`MiniCPM-V 4.7`; no `pause!`).
  - `session_engine.py`: Constant-time incremental multimodal 3D MRoPE KV cache, non-blocking background small-image downscaling, idle-gap AOT history compaction (`shrink_ahead`), and idle frame priming (`prime`).
  - `agent_server.py`: Full-duplex WebSocket server with `stream_op` mid-decode dispatch, `after_action` freshness gate, client monotonic clock/pointer stamps, red-crosshair `NO_CHG` retry, and visual `done` verification gate.
- **`src/deepdive/duplex/`**:
  - `protocol.py`: Bidirectional WebSocket protocol (`frame` with monotonic clock/pointer/held-keys telemetry, `audio_chunk`, `action_ack`, `user_directive` upstream; `command`, `stream_op`, `cancel`, `agent_state` downstream).
  - `browser_node.py`: Domain-agnostic Browser CDP I/O node streaming `Page.startScreencast` frames (and optional 16kHz PCM mic/WAV audio chunks) upstream and executing atomic/streamed CDP commands downstream with mid-flight `cancel` preemption.
  - `agent_server.py`: Compact-JSON single or dual-model MLX VLM server (`--backend qwen`) with rolling history compaction, red-crosshair retry, and optional `DFlash2` speculative drafting.
  - `livepilot_bus.py`: LivePilot-style dual-layer full-duplex AgentBus (`--backend livepilot`) pairing a foreground voice/omni listener (`MiniCPM-o 5.5` via `llama.cpp-omni` or local MLX `MiniCPM-o 4.5`) with a background `FlashCUAAgentServer`.
- **`src/deepdive/minicpmo/`**:
  - `stream_decoder.py`, `vision_slice.py`, `audio_stream.py`, `duplex_engine.py`, `agent_server.py`: Native MLX full-duplex streaming runtime for `MiniCPM-o-4_5-4bit` (`native_duplex` and `kv_stream`).
  - `o55_client.py`: HTTP + SSE client adapter for `MiniCPM-o 5.5` served by `OpenBMB/llama.cpp-omni` (`llama-omni-server`: `/health`, `/live`, `/v1/stream/omni_init`, `/v1/stream/prefill`, `/v1/stream/decode`).
- **`src/deepdive/screencast.py` & `recorder.py` & `mall_app.py`**: CDP Screencast ring buffer + hybrid visual/network settle detector, real-time H.264 HUD MP4 recorder, and randomized multi-qty lazy-loading E-Commerce SPA benchmark.

## Quickstart

```bash
uv sync --python 3.12

# List locally installed LM Studio models (~/.lmstudio/models)
uv run deepdive-duplex --list-models

# Run FlashCUA RIL + 3D MRoPE incremental KV + AOT compaction on Qwen4-35B-A3B (from LM Studio)
uv run deepdive-duplex --backend flashcua --model Qwen4-35B-A3B-MLX-6bit --effort low --max-width 800

# Compare with Muse-Glimmer-1.5-30B or Inkling-2-Mini via FlashCUA RIL
uv run deepdive-duplex --backend flashcua --model Muse-Glimmer-1.5-30B-MLX-4bit --effort low --max-width 800
uv run deepdive-duplex --backend flashcua --model Inkling-2-Mini-MLX-8bit --effort off --max-width 800

# Run Compact JSON baseline with optional DFlash2 speculative drafter
uv run deepdive-duplex --backend qwen --model Qwen4-35B-A3B-MLX-6bit --draft-model Qwen4-35B-A3B-DFlash2 --max-width 800

# Run LivePilot dual-layer voice full-duplex (MiniCPM-o foreground + Qwen4 FlashCUA background)
uv run deepdive-duplex --backend livepilot --model Qwen4-35B-A3B-MLX-6bit --omni-model MiniCPM-o-4_5-4bit --mic
uv run deepdive-duplex --backend livepilot --model Qwen4-35B-A3B-MLX-6bit --omni-url http://127.0.0.1:19095 --mic

# Run unit tests
.venv/bin/python -m unittest discover -s tests -v
```
