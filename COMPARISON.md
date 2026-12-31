# DeepDive 本地全双工视觉 Web 控制模型对比

## 测试基准

- **硬件**：MacBook Pro · Apple M5 Max（40C GPU / Metal 4）· 128 GB 统一内存
- **架构与 HUD**：
  - **Qwen3-VL / JSON 基线（`--backend qwen`）**：Chrome CDP `Page.startScreencast`（`1280×800`, 1×）+ 持久 WebSocket 全双工通道 + 本地 `mlx-vlm` 单帧无状态 JSON 推理（含红十字重瞄自纠、滚动历史压缩、视觉 `done` 验收门控与可选 `DFlash2` 投机解码）
  - **FlashCUA 内核移植（`--backend flashcua`）**：基于 `Pranjal2041/FlashCUA` 的 RIL 极简动作语言（`«click!X,Y»`、`«scroll!-6»`）+ 流式解析与边解码边执行（`stream_op`）+ 按模型适配原生像素/0..999 坐标系 + 3D MRoPE 增量多模态 KV Cache + 后台缩图与轮间 AOT 历史压缩（`shrink_ahead`）+ 空闲帧预热（`prime`）
  - **MiniCPM-o 4.5 原生流式全双工（`--backend minicpmo`）**：自研 MLX 增量 `KVCache` 解码器 + 头部 System Prompt 锁定 + RoPE 滑窗 + 64-token Resampler + 16kHz 流式 Whisper 音频编码器
  - **LivePilot 双层全双工总线（`--backend livepilot`）**：参考 `OpenBMB/CPM-o-Desktop` 的前后台解耦架构——前台 MiniCPM-o（支持 `MiniCPM-o 5.5` `llama.cpp-omni` SSE 流或本地 MLX `MiniCPM-o 4.5`）持续监听 16kHz 语音并做意图抢占，通过异步 AgentBus 实时重定向后台 FlashCUA（`Qwen4-35B-A3B`）视觉执行
  - **录屏 HUD**：全部 14 份视频均按新底部 HUD（`1280×920`，顶部无遮挡，44px 高对比度目标/干预条位于视口下方、动作遥测栏上方）同一天同环境重录
- **测试场景**：2 列动态分页加载多数量步进器商城（20 件商品，每页 6 件异步加载，`seed=19950`）；抽取 3 件末尾商品（`#18 MiniVac 无线车载吸尘器`、`#19 FlexStand 铝合金笔记本支架`、`#20 GlowWatch 智能运动手表`，各 1 件，应付总额 `¥1467`），零页面先验、纯像素坐标控制，要求自主找齐加购、打开购物车并完成支付

---

## 实测对比（全部 14 份新底部 HUD 录屏，同一基准 `seed=19950`，目标 3 件 `¥1467`）

### 一、新模型与 FlashCUA / DFlash2 矩阵（均从 `~/.lmstudio/models` 离线加载）

| 方案 / 模型 | 参数形态（激活） | 推理与协议形态 | 单步耗时（均值 / 细分） | 总步数 | 总墙钟耗时 | 真实结果（后端订单核对） | 新录屏（底部 HUD） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`Qwen4-35B-A3B-MLX-6bit`（FlashCUA `low`）** | **35B MoE（3B 激活）** | **RIL + 3D MRoPE 增量 KV + AOT 压缩**（原生像素，`effort=low`） | **均 1.27 s**（TTFT **386 ms**；84 / 298 / 848 ms） | **16** | **29.19 s** | **精确通过（全场最快精确通过）**（`ORD-8801 ¥1467`，3/3；RIL 16/16，incKV 15/16，AOT 1→1） | [flashcua_qwen4_35b_a3b.mp4](./reports/videos/flashcua_qwen4_35b_a3b.mp4) |
| **`Qwen4-35B-A3B-MLX-6bit`（FlashCUA `off`）** | 35B MoE（3B 激活） | RIL + 3D MRoPE 增量 KV + AOT（原生像素，`effort=off`） | **均 0.60 s**（85 / 338 / **144 ms**，TTFT 427 ms） | 25 | 34.22 s | 未完成（`max_steps`；RIL 25/25，incKV 24/25，AOT 3→2；无思考适合短反应不适合长程 3 件规划） | [flashcua_qwen4_35b_a3b_effort_off.mp4](./reports/videos/flashcua_qwen4_35b_a3b_effort_off.mp4) |
| **`Qwen4-35B-A3B-MLX-6bit`（JSON + DFlash2）** | 35B MoE + 754MB DFlash2 | 单帧无状态 JSON + `DFlash2 (b=5)` | 均 ~1.96 s | 19 | 45.06 s | **精确通过**（`ORD-8801 ¥1467`，3/3 全命中） | [qwen4_35b_a3b_json_dflash2.mp4](./reports/videos/qwen4_35b_a3b_json_dflash2.mp4) |
| **`Inkling-2-Mini-MLX-8bit`（FlashCUA `low`）** | 轻量循环 MoE（NVFP4 专家） | RIL + 有界多图历史（原生像素，`effort=low`） | 均 2.73 s（prefill 1.66 s / dec 1.06 s） | **13** | **51.64 s** | **精确通过**（`ORD-8801 ¥1467`，3/3 全命中；RIL 13/13，开启微思考后完整克服重复点 `+` 问题） | [flashcua_inkling2_mini_effort_low.mp4](./reports/videos/flashcua_inkling2_mini_effort_low.mp4) |
| **`Inkling-2-Mini-MLX-8bit`（FlashCUA `off`）** | 轻量循环 MoE（NVFP4 专家） | RIL + 有界多图历史（原生像素，`effort=off`） | 均 1.84 s（解码仅 **139 ms**） | 20 | 40.47 s | 未完成（`max_steps`；RIL 20/20，复现 FlashCUA 报告的 ~40px 纵向偏置，无思考连点 `+`） | [flashcua_inkling2_mini.mp4](./reports/videos/flashcua_inkling2_mini.mp4) |
| **`Muse-Glimmer-1.5-30B-MLX-4bit`（FlashCUA `off`）** | 30B 稠密 | RIL + 有界多图历史（0..999，`effort=off`） | 均 4.08 s（prefill 3.84 s / dec **232 ms**） | **11**（零失误） | **52.58 s** | **精确通过**（`ORD-8801 ¥1467`，3/3；**无思考仍 11/11 零误点一次打穿**） | [flashcua_muse_glimmer_30b_effort_off.mp4](./reports/videos/flashcua_muse_glimmer_30b_effort_off.mp4) |
| **`Muse-Glimmer-1.5-30B-MLX-4bit`（FlashCUA `low`）** | 30B 稠密 | RIL + 有界多图历史（0..999，`effort=low`） | 均 4.83 s（prefill 4.06 s / dec 0.76 s） | **11**（零失误） | 60.23 s | **精确通过**（`ORD-8801 ¥1467`，3/3 全命中；11/11 零误点） | [flashcua_muse_glimmer_30b.mp4](./reports/videos/flashcua_muse_glimmer_30b.mp4) |

### 二、Qwen3-VL 基线与 MiniCPM-o / LivePilot 全双工矩阵

| 方案 / 模型 | 参数形态（激活） | 推理与协议形态 | 单步耗时（均值 / 细分） | 总步数 | 总墙钟耗时 | 真实结果（后端订单核对） | 新录屏（底部 HUD） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`Qwen3-VL-32B-Instruct-4bit`** | 32B 稠密 | 单帧无状态 JSON（`max_width=768`） | 均 ~4.5 s | **9** | 48.35 s | **精确通过**（`ORD-8801 ¥1467`，3/3 全命中） | [qwen3_vl_32b.mp4](./reports/videos/qwen3_vl_32b.mp4) |
| **`Qwen3-VL-30B-A3B-Instruct-4bit`** | 30B MoE（3B 激活） | 单帧无状态 JSON（`max_width=768`） | 均 ~1.2 s | 20 | 29.97 s | 未完成（`max_steps`；升级为多数量步进器 UI 后，加购 GlowWatch 后对其余两件按钮点偏） | [qwen3_vl_30b_a3b.mp4](./reports/videos/qwen3_vl_30b_a3b.mp4) |
| **`Qwen3-VL-8B-Instruct-4bit`** | 8B 稠密 | 单帧无状态 JSON（`max_width=768`） | 均 ~0.8 s | 20 | 20.69 s | 未完成（`max_steps`） | [qwen3_vl_8b.mp4](./reports/videos/qwen3_vl_8b.mp4) |
| **`MiniCPM-o-4_5-4bit` (`kv_stream`)** | 9B Omni（Qwen3-8B） | 64-tok 增量 KV（`scale_resolution=728`） | **0.40 s**（106 / **59** / 230 ms） | 20 | 13.34 s | 未完成（`max_steps`；升级多数量目标提示词后输出空 `actions:[]`，9B 难以胜任多步精操作） | [minicpmo_kv_stream.mp4](./reports/videos/minicpmo_kv_stream.mp4) |
| **`MiniCPM-o-4_5-4bit` (`native_duplex`)** | 9B Omni（Qwen3-8B） | `<unit>` + `<\|listen\|>/<\|speak\|>` | **0.25 s**（102 / **36** / 116 ms） | 10 | 5.33 s | 未完成（`max_steps`；延迟全场最低，适合做前台感知层） | [minicpmo_native_duplex.mp4](./reports/videos/minicpmo_native_duplex.mp4) |
| **`MiniCPM-o-4_5-4bit`（语音注入测试）** | 9B Omni | 16kHz 语音流注入（`t=2.0s`, 4 chunks） | **0.39 s**（104 / 58 / 223 ms） | 10 | 7.77 s | 收到 4 个实时 `audio_chunk`（单模型 9B 动作规划能力受限） | [minicpmo_voice_interrupt.mp4](./reports/videos/minicpmo_voice_interrupt.mp4) |
| **`LivePilot`（MiniCPM-o 前台 + Qwen4 FlashCUA 后台）** | **9B Omni 前台 + 35B-A3B MoE 后台** | **异步 AgentBus 双层全双工语音抢占**（`t=3.5s` 注入“停止购物，现在打开购物车”） | 均 1.04 s（TTFT 656 ms，正常滚屏 595~734 ms） | **6** | **8.81 s** | **语音抢占精确成功**（前台完整转写指令并经 Bus 抢占第 5 步，第 6 步直接打开购物车并视觉确认退出，RIL 6/6） | [livepilot_o45_qwen4_voice_interrupt.mp4](./reports/videos/livepilot_o45_qwen4_voice_interrupt.mp4) |

---

## 核心工程结论

1. **全场综合速度 × 精度冠军：`Qwen4-35B-A3B-MLX-6bit` + FlashCUA（`effort=low`）**
   - **29.19 秒 / 16 步**精确完成全部 3 件末尾商品加购与支付，比同模型 JSON 基线（45.06 s）快 **35%**，比旧精度标杆 `Qwen3-VL-32B`（48.35 s）快 **40%**。
   - **3D MRoPE 增量多模态 KV + AOT 轮间压缩**把 TTFT 锁在 **386 ms**（视觉 84 ms + 增量 prefill 298 ms），AOT 后台预热 1→1 零卡顿。
   - 对比 `effort=off`（**603 ms/步**，解码仅 144 ms，但 25 步未走完长程 3 件）：印证 FlashCUA 对 Qwen4 默认启用 `effort=low` 的合理性——极短反应任务用 `off`，多步长程流程用 `low`。

2. **零失误精度标杆：`Muse-Glimmer-1.5-30B-MLX-4bit`（即使 `effort=off` 也 11/11 零误点！）**
   - 无论是 `effort=low`（60.23 s）还是 **`effort=off`（52.58 s，解码仅 232 ms）**，都以 **11 步零误点、零重试**一次打穿 3/3 精确支付，视觉 grounding 极稳；主要耗时在无状态 30B 稠密多图 prefill（~3.8 s）。

3. **轻量惊喜：`Inkling-2-Mini-MLX-8bit`（`effort=low` 逆袭 13 步精确通过！）**
   - `effort=off` 时解码极快（139 ms），但复现了 FlashCUA 官方记录的 ~40 px 纵向偏置并在无思考下重复点击 `+` 步进器；
   - 开启 **`effort=low`**（`Thinking effort level: 0.2`）配合有界多图历史后，仅用 **13 步 / 51.64 s** 即实现 3/3 精确支付（`ORD-8801 ¥1467`），性价比非常突出。

4. **`DFlash2` 投机解码在 Apple Silicon MLX 上的适用边界**
   - 已完整适配 `incoai/Qwen4-35B-A3B-DFlash2`（处理 SpecForge `is_causal: true` 与 `mlx_vlm 0.8.5` Qwen4 verifier 兼容问题，解锁 `block_size=5/8`）。
   - 在 80-token 代码/长文本上 `DFlash2 (b=5)` 稳定提速（`75.8 → 81.6 tok/s`，`3.33 tok/round`，输出逐字一致）；但在 10~40 token 的高熵坐标 CUA 步中，BF16 草稿前向开销抵消了收益（45.06 s vs FlashCUA RIL 29.19 s）。

5. **MiniCPM-o 5.5 & LivePilot 架构验证**
   - [livepilot_o45_qwen4_voice_interrupt.mp4](./reports/videos/livepilot_o45_qwen4_voice_interrupt.mp4) 实测证明了“MiniCPM-o 前台实时语音监听 + AgentBus + Qwen4 FlashCUA 后台毫秒级精准执行”双层架构的有效性（8.81 s 完成中途语音抢占并打开购物车）。
   - [src/deepdive/minicpmo/o55_client.py](./src/deepdive/minicpmo/o55_client.py) 已按 `OpenBMB/llama.cpp-omni`（`server-omni.cpp`）真实 SSE 路由完成接入，本地启动 `MiniCPM-o 5.5`（`llama-omni-server :19095`）后加 `--omni-url http://127.0.0.1:19095` 即可无缝切换前台模型；`MiniCPM-V 4.7` 已完成家族识别与模板接入，下载 MLX 权重即可直接测试。

---

## 复现命令

```bash
# 查看本地 ~/.lmstudio/models 已安装模型
uv run deepdive-duplex --list-models

# 最快精确通过：Qwen4-35B-A3B + FlashCUA RIL + 3D MRoPE 增量 KV + AOT（16步 / 29.19s）
uv run deepdive-duplex --backend flashcua --model Qwen4-35B-A3B-MLX-6bit --effort low \
  --catalog-seed 19950 --target-seed 19950 --num-targets 3 --min-qty 1 --max-qty 1 --max-width 800

# 零失误标杆：Muse-Glimmer-1.5-30B（effort=off 仅 11 步 / 52.58s 零误点）
uv run deepdive-duplex --backend flashcua --model Muse-Glimmer-1.5-30B-MLX-4bit --effort off \
  --catalog-seed 19950 --target-seed 19950 --num-targets 3 --min-qty 1 --max-qty 1 --max-width 800

# 轻量精确通过：Inkling-2-Mini（effort=low，13 步 / 51.64s）
uv run deepdive-duplex --backend flashcua --model Inkling-2-Mini-MLX-8bit --effort low \
  --catalog-seed 19950 --target-seed 19950 --num-targets 3 --min-qty 1 --max-qty 1 --max-width 800

# LivePilot 双层全双工语音抢占（本地 MiniCPM-o 4.5 前台，或加 --omni-url 切 MiniCPM-o 5.5）
uv run deepdive-duplex --backend livepilot --model Qwen4-35B-A3B-MLX-6bit --omni-model MiniCPM-o-4_5-4bit --mic
uv run deepdive-duplex --backend livepilot --model Qwen4-35B-A3B-MLX-6bit --omni-url http://127.0.0.1:19095 --mic
```
