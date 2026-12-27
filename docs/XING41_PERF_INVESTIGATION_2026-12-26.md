# Xing4.1 性能排查方案：decode 3.5 tok/s 的提升空间

- 日期：2026-12-26
- 分支：`Xing4.1`（部署二进制 4deb375d，端口 8196，e5 faster mode 常驻）
- 状态：**排查/实验方案，未实施**。本文给出按投入排序的排查步骤、每步的判定标准与回退方式。
- 前置：[`XING41_PORT_PLAN_2026-12-23.md`](XING41_PORT_PLAN_2026-12-23.md) §6（收官报告）、
  [`XING41_CHUNK_PREFILL_DESIGN_2026-12-26.md`](XING41_CHUNK_PREFILL_DESIGN_2026-12-26.md)（prefill 侧已另行立项，本文不重复）
- 参照系：DeepSeek-V4.1-Flash-1214 官方发行（dsv41 引擎的原生目标），逐能力对照

## 0. 现状与瓶颈（已固化事实，勿重查）

| 项 | 数字 | 出处 |
|---|---|---|
| 常驻 decode（e5 = 5/8 专家） | 3.1–4.0 tok/s（单 token ~250–330 ms） | PORT_PLAN §6.3 |
| e8 满激活 | 2.0–2.2 tok/s | §6.3 |
| CPU lane 逐 token 开销 | **133 ms/token，主瓶颈** | §4 |
| 专家热度 | top-8/层仅 15.3% 命中，热晋升无收益（已排查关闭） | §6.3 |
| 硬件 | T4 15.6G（sm_75）+ **64 核 Hygon** + 503G RAM | PORT_PLAN 头部 |
| 当前 profile 参数 | 仅 `--max-context 32768 --expert-profile`；`"drafting": "off"` | terminal/strata-x41-preview-iq4xs-q6k.json |

定位：285B 专家驻 RAM 由 CPU lane 逐 token 解量化 + GEMM；文档定性「模型规模问题，
非引擎实现缺陷」（§6.5）。但**系统层旋钮（线程/绑核/投机）从未调过**，这是本方案的对象。

## 1. 关键链路事实（本次核验，file:line 均已回看源码）

1. **启动链**：`runtime start` → `serve.server` → `StrataEngine(exe, engine_args(cfg)+…)`
   （server.py:11562）→ `is_dsv41` 按 `arch=deepseek41` / exe 前缀认领（dsv41_kind.py:40-47）
   → `dsv41_kind.engine_args`。
2. **`"drafting": "off"` 只关 DSpark**（dsv41_kind.py:107-109）：剥 `--dspark*` 后强制
   `--dspark off`，**不触碰 `--suffix-lookahead`**——suffix 投机是独立开关。
3. **suffix-lookahead 自动档**（ds4_main.cpp:2785-2787）：无 CLI/env 时
   `enabled = is_tight_vram()`；T4 单 CUDA 卡 15.6G ≤ 17GiB 命中 tight 档
   （ds4_experts_rule.hpp:280）→ `suffix_lookahead=true`（:294）。**理论上已自动开，未经日志验证。**
4. **生效双门槛**：`spec && temperature <= 0`（ds4_main.cpp:432）——温度采样静默关闭；
   accept < 0.65 自动退避 32 轮（:332 附近）。
5. **观测口**：退出时 stderr 打 `suffix lookahead (0-VRAM): N rounds, offered, accepted (%)`
   （ds4_main.cpp:2955-2958）与 `decode: ... CPU lane: ...`（:2960）。
6. **verify 多行的专家合并**：窗口内 (expert, token) 排序去重、同行只付一次加载
   且 token 数摊薄 CPU lane（ds4_model.cu:10444-10459；`lane_take_win` 窗口分组 :10925+）。
7. **DSpark 自动拒绝线**（ds4_model.cu:3246-3250）：专家字节 > 1.5×GPU 余量时自动
   `--dspark off`，注释明说 verify 轮「读 3.3× 单 token 字节」。**Xing4.1 的 140GiB 专家
   vs 15G 显存远超此线**——一切「带 drafter 权重」的投机（DSpark/Engram/DFlash2）都过不了这条成本账。
8. 静态门禁事实：MTP 层 45 按 DSpark 形状解析，`n_mtp=0` 不可达（PORT_PLAN §6.6，已固化）。

## 2. 排查步骤（按投入递增；每步独立可回退）

### Step A：确认 suffix-lookahead 是否真的在跑（零成本，先做）

**动作**：
1. 查 8196 服务日志（`/tmp/strata-x41-preview.log`）过去运行里有无
   `suffix lookahead (0-VRAM)` 行与 `suffix` 相关 startup 行；
2. 也看启动参数回显里有无 `--suffix-lookahead`（CLI 未设时靠 auto，回显未必有，以运行统计为准）；
3. 若统计行存在：记录 rounds / accepted%。**accepted% ≥ 30% 即是净收益来源**（见 Step D 公式）。

**判定**：
- 无统计行 + 日志显示未启用 → 显式加 `--suffix-lookahead on` 进 profile args，重跑 greedy 三条验证（零风险：严格无损语义，CostModel 保证 backoff）；
- 有统计行但 accepted% < 10% → 记录后跳过投机线，主攻 Step B/C。

**注意**：greedy 请求才走 suffix；`server.py` 侧默认温度若非 0，draft 会被静默关闭
（ds4_main.cpp:432）。排查时用 `temperature=0` 的请求测。

### Step B：`--experts 4`（或 3）档位 A/B（一小时级）

**依据**：Ph3 只测过 e5 vs e8（3.1–3.8 vs 2.0–2.2）。CPU lane 成本近似随每 token 激活
专家数线性（133ms/token 对应 5 专家 + 1 共享），e4 理论省 ~20% CPU lane 时间。
DeepSeek 4.1 官方同思路：为消费级硬件发行 1.5–2 bpw 档（IQ1_S/IQ1_M/IQ2_XXS），
牺牲质量换可跑性。

**动作**：改 profile 加 `--experts 4`，重启（注意冷启 ~20 分钟窗口，与 8096 互斥调度），
跑同三条 greedy 验证（中文创意 / 英文计数 / 鸡兔同笼）+ 记录 tok/s。

**判定**：tok/s ≥ 4.2 且三题质量可接受 → 常驻切 e4；质量劣化明显 → 回 e5 收档。

### Step C：CPU lane 线程利用率实测（一小时级，不改代码）

**依据**：133ms/token 的 CPU lane 与 64 核理论算力差距悬殊（17B 活跃参数 / token
~34 GFLOP，AVX2 64 核理论个位数 ms），怀疑线程未打满或反量化路径未吃 SIMD。
dsv41 有 Q1_0 的 AVX2/AVX-512 专用 CPU kernel（ds4_q10_cpu_avx2.cpp），但 **IQ4_XS
 专家走的是通用 dot/dot_mt 路径**——两者效率差距未测。

**动作**（decode 进行中，容器内）：
1. `top -H` / `perf stat` 看 CPU lane 阶段线程数与每线程利用率（区分 busy vs 锁等待）；
2. 对比 `--cpu-threads 0`（auto）与 `--cpu-threads 32/48/64`（ds4_main.cpp:2664）；
3. 记录 decode 日志里 `CPU lane: X of Y experts, streamed to the GPU: Z`（ds4_main.cpp:2960）
   的 X/Y——X 小说明大量专家留在 CPU 算，X 接近 Y 说明 PCIe 流水才是墙。

**判定**：
- 线程未满 → 调 `--cpu-threads` 收益直接；
- 线程已满、X ≈ Y → 真·CPU-bound，转向 Step E（量化格式）；
- 线程已满、X 很小 → **PCIe/DDR 带宽墙**，转向 Step D（投机摊薄）优先级上调。

### Step D：suffix 投机的收益测算（若 Step A 确认 enabled）

**收益公式**（窗口 k+1 token verify，同窗口专家去重合并）：

```
每轮 token 数 = 1 + E[accepted]（CostModel 四档先验 0.35/0.6/0.8/0.92，controller.cpp:24）
每轮时间 ≈ 单步 × (1 + α)，α = 多行 verify 的边际系数
提速比 ≈ (1 + E[accepted]) / (1 + α)
```

**先验账**：Xing4.0 历史 D=1 接受率 56.8%（XING4_MTP_SCRATCH_2026-12-21.md）。
若 α ≤ 0.5（专家合并 + 摊薄的保守估计），suffix D=4 的稳态提速 ~1.5–2×，即
3.5 → 5–7 tok/s。**这个 α 必须实测**：在 greedy bench 跑 `--suffix-lookahead on`
与 `off` 两臂各 501 token（用 `/tmp/x41-ph3-bench.sh` 改造），从 `suffix lookahead`
统计行直接读 accepted%，两臂 tok/s 差即净收益。

Xing4.0 失败案例不适用：当时 verify 62.3ms ≈ 1.7× 单步 36ms 且专家模型小（29B，
显存全载、无 CPU lane 摊薄空间）；Xing4.1 单步 ~285ms，verify 窗内新增 token 的专家
大多已在该轮加载（去重合并），α 预期显著更低——这正是值得测的核心假设。

### Step E：专家量化格式实验（天级，独立立项级）

**思路**：CPU lane 的成本 = 反量化 + GEMM 双份。IQ4_XS 字节多、通用路径慢；
dsv41 对 Q1_0 有 AVX2/AVX-512 专用 kernel（ds4_q10_cpu_avx2.cpp），DeepSeek 4.1 官方
也为同目的发 IQ1_S（1.5bpw）。

**动作**：转一版 Q1/Q2 系专家模型（dense 保持 Q6_K），同机 A/B：tok/s + 三条 greedy
质量 + 与 e5/e4 档位交叉。

**风险**：低 bpw 质量损失在中文创意上可能可见；若 e4 档已牺牲质量，两者叠加需谨慎。
此项**建议放在 Step B/C 结论之后**再决定是否投入。

### 不做（已论证排除，勿重查）

- **DSpark 权重 / Engram sidecar**：Engram 深度耦合 V4.1 架构（逐层 token 条件 KV 表），
  V3.2 不兼容；DSpark 形状不匹配 + 3246 成本线双杀。
- **DFlash2**：pack 格式只支持 Qwen3.8-Flash-Next 几何（dflash2.hpp:327），无 285B 权重。
- **原生 MTP drafter**（新写 V3.2 式 drafter + verify 接线 + 解除 ds4_model.cu:3302 的
  ratio==0 限制）：投入大且和 suffix 投机抢同一个 α 假设；**仅当 Step D 证明 α 低、
  suffix accepted% 高但天花板不够（< 2×）时**才值得立项，先做测算再写代码。
- **KVA / --decode-graphs / peer / MULTI_GPU / SYCL ESIMD**：形状不符 / 与 CPU lane
  瓶颈正交 / 需 ≥2 卡或 Intel 专属，本机均不适用。

## 3. 执行顺序与验证口径

```
A（看日志，0.5h）
 └─ suffix 已开 → D（A/B 两臂 bench，1h+重启窗口）──┐
 └─ suffix 未开 → 加 on 重启后并到 D              ├──→ B（e4 A/B）→ C（线程实测）→ [E 视结论]
```

- **每步都用同一三条 greedy 验证**（中文创意 / 英文 1–20 计数 / 鸡兔同笼），
  与 Ph2/Ph3 口径一致，保证跨阶段可比；
- 每步记录：tok/s、`suffix lookahead` 统计行、`CPU lane: X of Y` 行、三条验证结果；
- 8196/8096 互斥调度不变；每次重启预算 ~20–26 分钟冷启。
- 任何一步切常驻前：跑完三题 + 长城介绍冒烟（PORT_PLAN §6.3 口径），再改 profile。

## 4. 预期收益汇总（供决策）

| 步骤 | 成本 | 预期 decode | 依据强度 |
|---|---|---|---|
| 现状 e5 | — | 3.5–4.0 tok/s | 已实测 |
| A+D suffix（若 α≤0.5） | 半天 | 5–7 tok/s | 假设待验（核心：α 实测） |
| B e4 | 一小时+重启 | ~4.4–5.0 tok/s | 线性外推，质量待验 |
| C 线程调优 | 一小时 | 未知（可能 0–2×） | 未测，先测满核率 |
| E Q1/Q2 重转 | 天级 | 未知 | 需 B/C 结论先行 |
| 上限参照 | — | Xing4.0-29B 47–49 tok/s；DeepSeek 4.1 同档 T4 无法显存全载 | — |
