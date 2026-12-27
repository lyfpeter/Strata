# RSI 记录板 — 新模型适配 Strata 的自回归变化记录

> RSI = **Regressive Sampling Index**（回归采样指标）：每个适配阶段，用**同一组 greedy 锚点 prompt**
> 触发自回归生成，追踪 (a) 输出是否漂移、(b) 生成速度/资源指标如何变化。
> 目的：让「改了引擎后模型输出变没变、变好还是变坏」在适配全程**可见、可对比、可追溯**。
>
> 维护约定：
> - 每行 = 一次**基准事件**（代码改动 / 配置定档 / 合并 upstream / 量化档切换），不是每条都记日常；
> - 锚点集定义在 [锚点 prompt 集](#锚点-prompt-集)，**不得中途修改历史锚点**；改锚点 = 新起一节基准线；
> - `漂移判定` 只允许：`不变`（同锚点 md5 一致）/ `漂移`（同锚点不同 md5）/ `降级`（一致性之外的质量
>   劣化，备注给证据）/ `—`（无历史可比）；
> - 指标以**同锚点、同配置**为可比前提；隔离配置（`--no-expert-cache` 等）的轮次要标注，不与默认配置轮混比；
> - 记录工具 `tools/rsi/record.sh`（锚点 greedy + tok/s/prefill/VRAM 采集，输出看板行模板），数值误差手工补。

---

## 使用方式

```bash
# 采集一轮指标（服务就绪后跑锚点集，采 tok/s / TTFT / VRAM）
bash tools/rsi/record.sh <profile.json> [标签]

# 渲染当前流水（临时查看）
bash tools/rsi/record.sh --view
```

记录值以 `record.sh` 输出为准（自动采：tok/s、TTFT、VRAM 峰值；手工补：误差、漂移判定、决策备注）。
服务未起时 `record.sh` 会等待就绪（每秒探 /health，上限 30 分钟）。

---

## Xing4.1（dsv41 · 285B）适配流水

**基准环境**：容器 `strata-dev` · Tesla T4 15.6G · 单卡 · profile `terminal/strata-x41-preview-iq4xs-q6k.json`（端口 8196）
**模型**：`/data/xing41/x41-preview-iq4xs-q6k-dense.gguf`（142.92 GiB，arch=deepseek41）
**锚点集版本**：v1（3 条：中文模拟器设计 / 英文计数与素数 / 鸡兔同笼推理；与 `/tmp/x41-greedy-verify.sh` 同源）

历史事件行（采集工具建立前，数值引自 PORT_PLAN 收官报告与验证日志）：

| 日期 | 事件 | 二进制/commit | 专家 | tok/s | 备注 |
|---|---|---|---|---|---|
| 2026-12-26 | Ph2 收口（4 前向修复，3ee7ff2e6） | 4deb375d | e5 | 3.1–3.2 | after_attn 1.6e-4 / after_layer 8.8e-5(dense)·1.9e-3(MoE) / router 1.5e-8；4 层小模型对齐 |
| 2026-12-26 | 合并 upstream v0.2.44（ab6312b62） | 4deb375d | e5 | 3.6–4.2 | 合并后全量 greedy 回归：中文结构化流畅、计数全对、鸡兔同笼正确 |
| 2026-12-26 | Ph3 定档 e5 faster mode + expert-profile | 4deb375d | e5 | 3.1–3.8 | e8 满激活 2.0–2.2；e5 快 ~40% 且 greedy 无感差 |
| 2026-12-26 | Ph4 收官（0e705184b） | 4deb375d | e5 | 3.6–4.2 | TTFT 短 prompt 2–6s；RSI 看板随收官建立 |
| 2026-12-27 | v32 chunk prefill 验证（未合入，未 commit） | c6b6d68d（测试二进制） | e5 | — | DS4_V32_CHUNK=1 不可启用，详见下节 |

**采集轮次**（`record.sh` 产出，存档 `容器 /tmp/rsi/<时间戳>-<标签>/`）：

| 采集 | 锚点 | tok/s | prefill | 输出 md5-8 | 漂移判定 |
|---|---|---|---|---|---|
| 20261227-042014 baseline-e5（4deb375d, e5, 默认配置，VRAM 14345/15360 MiB） | anchor-1 | 3.3 | 4.2 tok/s | 0cf00613 | —（首采） |
| 同上 | anchor-2 | 3.4 | 4.6 tok/s | 59d9119b | —（首采） |
| 同上 | anchor-3 | 3.5 | 5.5 tok/s | fa23e4c5 | —（首采） |
| 20261227 anchor-2 手工重跑 ×2（同配置） | anchor-2 | 3.4–3.7 | ~4.7 tok/s | 59d9119b | **不变**（3 次逐字节一致） |

> 方法学备注：anchor-2 重跑三次 md5 完全一致，证明 **4deb375d 默认配置（含动态 expert cache / reuse）下
> greedy 输出可重复**；12-27 chunk 验证文档中"重复请求输出不同"的现象是隔离配置外的 expert-cache 迁移
> 效应（其对照轮已加 `--no-expert-cache` 等开关规避），不影响本基线的可比性。
> 2026-12-27 04:31 起 8196 被并行 chunk 验证任务（8097 sanitizer）接管 T4 停机，后续采集等 8196 恢复。

---

### v32 chunk prefill 验证轮（2026-12-27，隔离配置）

隔离配置：`--profile-readonly --no-expert-cache --suffix-lookahead off` + `STRATA_DS4_REUSE=0` + `DS4_SETTLE_MS=0`。
该配置用于数值对照，**不代表部署性能配置**。

| 路径 | 加载 | 4.3K TTFT | 16K TTFT | 130/128/119-token 锚点一致性 |
|---|---|---|---|---|
| window（默认） | 1186s | 863.10 s | 3039.00 s | 3 次重复完全一致 |
| chunk（DS4_V32_CHUNK=1） | 正常 | 崩溃（首 token 前） | 崩溃（首 token autoregressive 首步） | 中文/英文漂移、计数一致 |

---

## 锚点 prompt 集

**v1（2026-12-27 起用，与 `/tmp/x41-greedy-verify.sh` 同源）**

| # | 类型 | prompt（截断 60 字符） | max_tokens |
|---|---|---|---|
| v1-01 (=anchor-1) | 中文·设计 | 帮我设计一个基于HTML5 Canvas的交互式"日食月食模拟器"… | 150 |
| v1-02 (=anchor-2) | 英文·事实 | Count from 1 to 20, then explain in one sentence what prime numbers are. | 150 |
| v1-03 (=anchor-3) | 中文·推理 | 一个笼子里有鸡和兔，共35个头94只脚，问鸡兔各几只？请给出推理过程。 | 250 |

锚点输出原文不入看板（太长），存在容器 `/tmp/rsi/<date>-<tag>/anchor-*.txt`，看板只记 hash 或一致性结论。
**hash 口径：`md5(content 字符串)` 前 8 位**（content 本体，不含任何 print 附加换行；`record.sh` 已用
`sys.stdout.write` 存档保证这一点）。跨轮对比时按此口径重算，勿混用旧口径（曾因此把一致输出误判为漂移）。
```
