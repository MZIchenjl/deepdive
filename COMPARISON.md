# DeepDive 本地全双工视觉 Web 控制三模型对比

## 测试基准

- **硬件**：MacBook Pro · Apple M5 Max（40C GPU / Metal 4）· 128 GB 统一内存
- **架构**：Chrome CDP `Page.startScreencast`（`1280×800`, 1×）+ 持久 WebSocket 全双工通道 + 本地 `mlx-vlm`（`max_width=768`）
- **控制协议**：通用标准 JSON 原子原语（`click/double_click/right_click/hover/drag/type/key/scroll/goto/back/wait/batch/done/fail`），零页面/布局先验，纯像素坐标点击（关闭 DOM 吸附与选择器缓存）
- **测试场景**：2 列动态分页加载随机商城（20 件商品，每页 6 件异步加载，`seed=19950`）；随机抽取 3 件目标商品（`#18 MiniVac 无线车载吸尘器`、`#19 FlexStand 铝合金笔记本支架`、`#20 GlowWatch 智能运动手表`，应付总额 `¥1467`），要求自主找齐加购、打开购物车并完成支付

---

## 三模型实测对比

| 方案 / 模型 | 参数形态（激活） | 单步 VLM 耗时 | 总步数 | 总墙钟耗时 | 真实结果（后端订单核对） | 过程录屏 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 传统云端截图 CUA（参考量级） | 云端大模型 | 3.0 ~ 8.0 s | — | — | — | — |
| **`Qwen3-VL-8B-Instruct-4bit`** | 8B 稠密 | **0.53 ~ 0.82 s** | 20 | **17.21 s** | 未完成（`max_steps`，误点卡片整框导致未加购） | [qwen3_vl_8b.mp4](./reports/videos/qwen3_vl_8b.mp4) |
| **`Qwen3-VL-30B-A3B-Instruct-4bit`** | **30B MoE（3B 激活）** | **0.51 ~ 0.84 s**（`batch(5)` 1.21 s） | **8** | **9.79 s** | **走完支付下单**（`ORD-8801 ¥219`，仅加中 1/3 件：第 5 步批点底行两件横坐标左偏到价格区） | [qwen3_vl_30b_a3b.mp4](./reports/videos/qwen3_vl_30b_a3b.mp4) |
| **`Qwen3-VL-32B-Instruct-4bit`** | 32B 稠密 | **2.34 ~ 3.69 s**（`batch(2)` 4.16 s） | **11** | **37.05 s** | **精确通过**（`ORD-8801 ¥1467`，3/3 件全部命中） | [qwen3_vl_32b.mp4](./reports/videos/qwen3_vl_32b.mp4) |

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

# 独立复跑（省略 seed 则每次全随机）
uv run deepdive-duplex --model mlx-community/Qwen3-VL-8B-Instruct-4bit --max-width 768
uv run deepdive-duplex --model mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit --max-width 768
uv run deepdive-duplex --model mlx-community/Qwen3-VL-32B-Instruct-4bit --max-width 768
```
