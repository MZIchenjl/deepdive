# DeepDive

Zero-prior full-duplex local visual Web control engine for Apple Silicon (CDP Screencast + persistent WebSocket + local MLX VLM + live HUD MP4 recording).

See [COMPARISON.md](./COMPARISON.md) for M5 Max 128GB benchmark results comparing `Qwen3-VL-8B`, `Qwen3-VL-30B-A3B` (MoE), and `Qwen3-VL-32B`, along with recorded MP4 runs.

## Architecture

- **`src/deepdive/duplex/protocol.py`**: Bidirectional WebSocket protocol (`frame`, `action_ack`, `user_directive` upstream; `command`, `cancel`, `agent_state` downstream).
- **`src/deepdive/duplex/browser_node.py`**: Domain-agnostic Browser CDP I/O node. Streams live `Page.startScreencast` frames upstream, executes atomic CDP commands (`click`, `type`, `scroll`, `key`, `wait`) downstream, supports mid-flight `cancel` preemption, and reports objective state deltas (`scroll_y`, `visual_diff`).
- **`src/deepdive/duplex/agent_server.py`**: Autonomous local MLX VLM agent server with latest-frame-wins ingestion, zero fixture priors, and mid-flight directive preemption.
- **`src/deepdive/screencast.py`**: CDP Screencast ring buffer and hybrid pixel-diff + XHR/Fetch settle detector.
- **`src/deepdive/recorder.py`**: Real-time H.264 MP4 recorder with a pinned top goal banner, viewport click/box overlays, and a bottom HUD for AI thoughts, memory, and timing.
- **`src/deepdive/mall_app.py`**: Randomized 2-column lazy-loading E-Commerce SPA test target.

## Quickstart

```bash
uv sync --python 3.12

# Run unscripted full-duplex test with randomized targets & catalog
uv run deepdive-duplex --max-width 800

# Watch live Chrome window
uv run deepdive-duplex --max-width 800 --headed

# Test mid-flight full-duplex directive preemption
uv run deepdive-duplex --max-width 800 --interrupt-at 6 --interrupt-text "停止当前任务，只查看购物车"

# Compare with a larger local MLX VLM
uv run deepdive-duplex --model mlx-community/Qwen3-VL-32B-Instruct-4bit --max-width 800
```
