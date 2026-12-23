# DeepDive 本地全双工视觉 Web 控制模型对比

## 测试基准

- **硬件**：MacBook Pro · Apple M5 Max（40C GPU / Metal 4）· 128 GB 统一内存
- **架构**：
  - **Qwen3-VL 基线**：Chrome CDP `Page.startScreencast`（`1280×800`, 1×）+ 持久 WebSocket 全双工通道 + 本地 `mlx-vlm` 单帧无状态推理（`max_width=768`）
  - **MiniCPM-o 4.5 原生流式全双工**：同 WebSocket 协议（增量支持 16kHz PCM `audio_chunk` 上行）+ 自研 MLX 增量 `KVCache` 解码器 + 头部 System Prompt 锁定 + 单元级 RoPE 相位压缩滑窗 + 64-token Resampler（`scale_resolution=728`, `max_slice_nums=1`）+ 流式 Whisper KV Cache 音频编码器
- **控制协议**：完全一致的通用标准 JSON 原子原语（`{"m":"...","actions":[{"op":"click|scroll|type|key|...",...}]}`），零页面/布局先验，纯像素坐标点击（关闭 DOM 吸附与选择器缓存）
- **测试场景**：2 列动态分页加载随机商城（20 件商品，每页 6 件异步加载，`seed=19950`）；随机抽取 3 件目标商品（`#18 MiniVac 无线车载吸尘器`、`#19 FlexStand 铝合金笔记本支架`、`#20 GlowWatch 智能运动手表`，应付总额 `¥1467`），要求自主找齐加购、打开购物车并完成支付

---

## 实测对比

| 方案 / 模型 | 参数形态（激活） | 推理形态 | 单步耗时（视觉 / 增量Prefill / 解码） | 总步数 | 总墙钟耗时 | 真实结果（后端订单核对） | 过程录屏 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 传统云端截图 CUA（参考量级） | 云端大模型 | 单帧无状态 | 3.0 ~ 8.0 s | — | — | — | — |
| **`Qwen3-VL-8B-Instruct-4bit`** | 8B 稠密 | 单帧无状态 | **0.53 ~ 0.82 s** | 20 | **17.21 s** | 未完成（`max_steps`，误点卡片整框导致未加购） | [qwen3_vl_8b.mp4](./reports/videos/qwen3_vl_8b.mp4) |
| **`Qwen3-VL-30B-A3B-Instruct-4bit`** | **30B MoE（3B 激活）** | 单帧无状态 | **0.51 ~ 0.84 s**（`batch(5)` 1.21 s） | **8** | **9.79 s** | **走完支付下单**（`ORD-8801 ¥219`，仅加中 1/3 件：第 5 步批点底行两件横坐标左偏到价格区） | [qwen3_vl_30b_a3b.mp4](./reports/videos/qwen3_vl_30b_a3b.mp4) |
| **`Qwen3-VL-32B-Instruct-4bit`** | 32B 稠密 | 单帧无状态 | **2.34 ~ 3.69 s**（`batch(2)` 4.16 s） | **11** | **37.05 s** | **精确通过**（`ORD-8801 ¥1467`，3/3 件全部命中） | [qwen3_vl_32b.mp4](./reports/videos/qwen3_vl_32b.mp4) |
| **`MiniCPM-o-4_5-4bit` (`kv_stream`)** | 9B Omni（Qwen3-8B） | **64-tok 增量 KV** | **0.47 s**（111 / **59** / 299 ms） | 20 | **16.57 s** | 未完成（`max_steps`，JSON 20/20 合法，但滚轮方向符号反为 `-100` 顶在顶部未翻转） | [minicpmo_kv_stream.mp4](./reports/videos/minicpmo_kv_stream.mp4) |
| **`MiniCPM-o-4_5-4bit` (`native_duplex`)** | 9B Omni（Qwen3-8B） | **`<unit>` + `<\|listen\|>/<\|speak\|>`** | **0.43 s**（107 / **36** / 284 ms） | 10 | **6.13 s** | 未完成（`max_steps`，JSON 8/10 合法、购物车坐标 `[935,47]` 精确命中，但凭先验幻想不存在的搜索框） | [minicpmo_native_duplex.mp4](./reports/videos/minicpmo_native_duplex.mp4) |

---

## MiniCPM-o 4.5 原生流式全双工专项实测

除上述商城端到端基准外，对 `MiniCPM-o-4_5-4bit`（6.14 GB，不含 TTS 权重）的流式全双工内核做了专项验证：

- **增量 KV Prefill 优势显著**：Resampler 固定每帧 64 visual tokens（即使 `scale_resolution=728`），增量 prefill 仅 **34 ~ 64 ms/步**，静默 `<|listen|>` tick 仅 **~43 ms（pre 33 ms + dec 10 ms）**，单步总延迟 **0.43 ~ 0.47 s**（全表最快）。
- **RoPE 相位压缩滑窗实测稳定**：在 `kv_window=700..1000 (6 units)` 压力下运行 12 步，触发 **2 次滑窗淘汰（丢弃 8 units / 774 tokens）**，KV 稳定控制在 `669 ~ 978` tokens、prefill 锁死在 `34 ~ 37 ms`；淘汰后无乱码，仍准确记住锁定在 KV 头部的全部 3 件目标商品并精准定位右上角购物车图标 `[935, 47]`（真实范围 `[894, 14, 978, 64]`）。
- **原生 `<|listen|>` / `<|speak|>` 门控与 16kHz 流式语音打断**：
  - 3.05 秒 16kHz 中文语音（“停止购物，现在打开购物车”）经 Whisper KV Cache 编码仅耗时 **18 ms**，端到端完整准确转写；
  - 在 `native_duplex` 1s TDM 节拍下，静默期 `p_listen = 0.9924`，说话过程中保持 `p_listen = 0.9924 ~ 0.9954` 不抢话，话音落下瞬间 `p_speak` 跃升 **67 倍**（`0.0061 -> 0.4073`）；
  - 商城运行至 2.0s 时流式注入该 16kHz WAV（[minicpmo_voice_interrupt.mp4](./reports/videos/minicpmo_voice_interrupt.mp4)），服务端立即收到 4 个 `audio_chunk` 并触发抢占，第 3 步立刻中止浏览并将状态切换至购物车。
- **客观能力边界（为何未能在 20 步内完成商城下单）**：
  - **9B Omni 模型并非 GUI Computer-Use 专精模型**：在复杂长程视觉决策（纠正滚轮正负号、无搜索框时不产生操作幻觉、密集两列卡片内小按钮坐标）上与 `Qwen3-VL-8B` 同处 8B 梯队，明显弱于 `Qwen3-VL-30B-A3B` / `32B`。
  - **架构互补价值**：MiniCPM-o 4.5 的最佳定位是**前端全双工音视频感知/语音打断/监听门控层**（40ms 级增量感知 + 18ms 语音理解），与后端高精度视觉规划/定位模型（如 `Qwen3-VL-30B-A3B` / `32B`）协同，而非单靠 9B Omni 硬扛高精度多步 GUI 点击。

---

## 核心结论

- **速度天花板：`Qwen3-VL-30B-A3B`（MoE）最快** — 仅激活 3B 参数让单步压到 **0.51~0.84 s**（甚至快于 8B 稠密），且具备 30B 级流程规划能力，**8 步 / 9.79 秒**走完滚动分页 → 加购 → 开购物车 → 结算 → 支付全链路；但在单帧批吐 5 动作时，底行小按钮的横向坐标精度与最终订单核验严谨度仍弱于 32B 稠密。
- **精度天花板：`Qwen3-VL-32B`（稠密）最稳** — 零先验、零 DOM 辅助下 **11 步 / 37.05 秒**零失误完成全部 3 件末尾商品加购与支付，订单 100% 精确一致；受 32B 稠密显存带宽上限约束（~28 tok/s），速度约为 MoE 的 1/4。
- **`Qwen3-VL-8B`（稠密）**：速度和 MoE 相近，但长程流程规划和密集 UI 细粒度按钮定位明显掉队。
- **工程落地与动态算力结论**：
  - **为什么不能靠推理期动态调大 MoE `top_k` 换精度**：`Qwen3-VL-30B-A3B` 每层共 128 专家、路由与残差流按固定 `num_experts_per_tok = 8` 训练对齐；推理期硬改大 `top_k` 会混入低置信度专家，带宽翻倍反而容易掉精度。
  - **真正有效的动态算力路径**：① **快慢双模型路由**（`30B-A3B` 跑 ~0.5 s/步主循环，仅在 `NO_CHG`/循环/最终 `done` 断言时路由 `32B` 复核）；② **动态分辨率**（浏览用 `768px`，点空或密集点击单帧切 `1280px`）；③ **动态思考预算**（Thinking 模型的 `thinking_budget` 按步骤难度开关）。

---

## 复现命令

```bash
# 对比播放三份独立录屏
open reports/videos/qwen3_vl_8b.mp4 reports/videos/qwen3_vl_30b_a3b.mp4 reports/videos/qwen3_vl_32b.mp4

# 独立复跑 Qwen3-VL（省略 seed 则每次全随机）
uv run deepdive-duplex --model mlx-community/Qwen3-VL-8B-Instruct-4bit --max-width 768
uv run deepdive-duplex --model mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit --max-width 768
uv run deepdive-duplex --model mlx-community/Qwen3-VL-32B-Instruct-4bit --max-width 768

# 复跑 MiniCPM-o 4.5 双轨全双工（增量 KV / 原生 <unit>）
uv run deepdive-duplex --backend minicpmo --duplex-mode kv_stream --json-guide --scale-resolution 728 --catalog-seed 19950 --target-seed 19950
uv run deepdive-duplex --backend minicpmo --duplex-mode native_duplex --json-guide --scale-resolution 728 --catalog-seed 19950 --target-seed 19950
```
