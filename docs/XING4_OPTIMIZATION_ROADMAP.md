# Xing4.0-29B-A4B xing4-family 引擎：分阶段优化路线图

- 日期：2026-12-31（第一阶段审计后定稿，用户已确认 P0→P1 顺序、P2 暂缓；
  **同日 P0 实测完成、P1 逐项量化结案**，终态见 §1.5 / §2.5）
- 前置文档：[XING4_ARCHITECTURE_AUDIT.md](XING4_ARCHITECTURE_AUDIT.md)、
  [XING4_PERFORMANCE_ANALYSIS.md](XING4_PERFORMANCE_ANALYSIS.md)（瓶颈编号 B1–B7 沿用）
- 执行原则：先审计再优化（已完成）；先小范围再扩大；每项独立提交、独立 A/B、无收益即回滚；
  正确性验收统一走 §5 门禁。

---

## 0. 全局约束

| 约束 | 内容 |
|---|---|
| 硬件互斥 | T4 单卡与 8196（Xing4.1 常驻）互斥；每次实测需停机窗口，冷启 ~40 s（15.6G 模型页缓存热时） |
| 工作区 | 代码改动从 `xing4-family` 开 worktree（`git worktree add ../strata-xing4-opt -b task/xing4-opt`）；主仓工作区（Xing4.1）与容器内他人 WIP（`ds4_model.cu` v32 chunk 任务）不动 |
| 默认路径 | 新行为一律 opt-in（env/profile 显式开）；不设新开关时行为与现版本 bit-level 一致 |
| sm_75 纪律 | 不改架构门槛让 SM75 误入 ≥800 路径（现无违规，见 PERFORMANCE_ANALYSIS §5） |
| 正确性 | 每项优化后跑 §5 门禁；数值对比优先于「能跑」 |
| 提交 | Strata 本地 commit，不 push 双远端（与既有任务口径一致：push 需另行确认） |

## 1. P0 — 开关级 / 零代码（第一优先级）

### P0-1 GPU 采样器常驻开（B1）

- **改什么**：常驻 profile env 加 `"STRATA_XING4_GPU_SAMPLE": "1"`（仅 profile 变更，无代码）。
- **为什么**：sampled 请求 host 采样 20 ms/token（sampler.cpp:121-128 全词表 sort），decode 直接减半；GPU 采样器已实现且同 seed parity 已验证过 24/24。
- **验收**：①同 seed（如 424242）sampled 输出 host/device 逐 token 一致；②greedy 请求不受影响（R:288 greedy 恒走 host 早退）；③sampled 短问 ≥44 tok/s（vs 现状 23–26）。
- **风险**：GPU 采样 CUDA graph 交互（graph 只捕获层前向，采样子代理在图外独立 stream，无冲突——架构审计 §5/§9）；显存增量可忽略（RadixSort 临时缓冲按词表分配一次）。
- **回滚**：profile 去掉该 env。

### P0-2 decode CUDA graph 开关 A/B（B2）

- **改什么**：profile env 加 `"STRATA_XING4_GRAPH": "1"`（代码已在，F:1077-1086，默认关）。
- **为什么**：38 层 attention 半 + FFN 半（staging 回调存在时 FFN 不捕获，M:231-235）整段回放，摊 launch + 逐层 ping-pong 中的 GPU 侧等待；预期 decode ITL −10~15%（未实测，A/B 定夺）。
- **验收**：①greedy 16/32-token 输出与未开 graph 逐字一致（graph 回放不改数值，仅调度）；②ITL p50/p95 三次中位对比；③长会话（>1K token）无 graph 失效重捕获风暴（日志观察 `ffn_disabled`/attention 重捕）。
- **风险**：graph 与 MTP 互斥性未验证过（spec0 常驻无 MTP，不影响）；graph 捕获时 staging 回调存在 → FFN 半不进 graph，收益只有 attention 半——若实测收益 <5% 记录后关闭。
- **回滚**：去掉 env。

### P0-3 GGUF mmap 注册 pinned A/B（B3）

- **改什么**：profile env 加 `"STRATA_GGUF_PIN": "1"`（F:1177-1200，代码已在）。
- **为什么**：pageable H2D ~1.3 GB/s 是 prefill staging 瓶颈；pinned DMA 上限 = PCIe x8 gen3 ~6 GB/s。
- **验收**：①4.2K prefill TTFT 对比（c1536 档，预期 27.6 s → 显著下降，具体值待测；若 pageable路径已被内核 page-cache+bounce 优化，收益可能衰减——如实记录）；②RAM 占用核查（cudaHostRegister 不复制内存，503G RAM 充裕）；③启动时 register 行为（大文件 register 耗时计入冷启，记录）。
- **风险**：`cudaHostRegisterMapped` 在容器内 mmap 文件上的兼容性曾未见报告（该开关此前 A/B 过 f16gemm-pin 系列 profile，工具链存在）；失败表现为启动报错，直接回滚。
- **回滚**：去掉 env。

### P0-4 基线矩阵补齐（第三阶段任务书要求）

- **测什么**：4K/8K/16K/32K **实上下文**（预分配容量≠实输入 token 的坑已列入测量方法），统一指标表：
  TTFT / Prefill TPS / Decode TPS / GPU Util / GPU Mem / CPU Util / Expert Hit Rate / H2D / D2H / P50 / P95。
- **方法**：同脚本、同 nonce、每格 3 次取中位；`STRATA_XING4_STAGE_PROFILE=2` 抓阶段拆分；引擎日志 `DONE` 行 timings 为准。
- **产出**：填入 [XING4_BENCHMARK_REPORT.md](XING4_BENCHMARK_REPORT.md) 基线节 + P0 各项 A/B 结果节。

**P0 汇报门**：P0-1/2/3 三项 A/B 完成后汇报一次，确定 P1 取舍。

### 1.5 P0 终态（2026-12-31 实测，详见 BENCHMARK_REPORT §4）

| 项 | 结果 | 处置 |
|---|---|---|
| P0-1 GPU 采样器 | sampled 20.7 → **34.3–34.7 tok/s（+67%）**，稳态 parity md5 一致 | **采纳**：常驻 profile 已写入 |
| P0-2 decode graph | <1%（37.1–38.1 vs 37.7–37.9），FFN 半不可捕获故只摊 attention 半 | **不采纳**，维持默认关 |
| P0-3 GGUF_PIN | fresh TTFT −3.0~−6.4%，staging 已非瓶颈（B3 降级） | 可选不默认 |
| P0-4 基线矩阵 | 3795/7505/15037/26560 tok 全档 fresh TTFT + decode 入档 | 完成（BENCHMARK §3/§4.5） |

附加落地：常驻 profile 换代 `…c1536-gpusample.json`（新二进制 `strata-x4opt-p0` + GPU_SAMPLE=1
+ REQ_POOL=1；旧 c1536-final 保留回滚）。

## 2. P1 — 单点代码优化（第二优先级，逐项独立提交）

### P1-1 full-path chunk setup 池化（B6）

- **改什么**：`forward.cu:1668-1709`（streams_a/streams_b 每 chunk malloc/free 237 MiB×2）与 `F:1758-1765`（kv_pos 恒等表每 chunk 重建）— 借现成 `STRATA_XING4_REQ_POOL` 机制把 full-path 也池化（REQ_POOL 现只覆盖 window 路径）。
- **预期**：每 chunk setup 从百 ms 级（历史同类：1,039 ms→17–19 ms，见 PREFILL_TTFT §2.1）降到 ms 级；4.2K 三个 chunk 省 ~0.1–1 s 量级（malloc 大页缓存热后收益缩小，A/B 定夺）。
- **验收**：prefill TTFT 对比 + 峰值显存不变（池化常驻 +474 MiB 空闲占用，48 槽下需核查不挤爆——必要时 slots 减 1 重配）。

### P1-2 跨 chunk 专家驻留量化（B3 后续，先测后改）

- **改什么**：先在 `copy_routed_experts_full_cached`（F:909-1027）路径上实测 c1536 的 hit/miss 率（cache 与 full-path 的窗口切换逻辑在 F:1322-1398 的借池区间）；miss 高再评估 full→cached 切换策略。
- **不确定点**：c1536 的 chunk 数少（4.2K=3 chunk），跨 chunk 复用收益可能只有第 2/3 chunk；A/B 决定是否改。

### P1-3 MMA direct 输出分支（B4）

- **改什么**：`mla_gpu.cu:1705` 附近——当 `n_split==1` 且无 per_query 特殊需求时设 `a.out` 直接落 attn_kqv，跳过 part/pmd 写读与 `mla_merge_k`（引擎侧 direct 分支已存在，mla_latent_attn.hpp:92；Xing4 侧从未使用）。
- **预期**：decode/verify 窗 n_split=1 的头部场景每层省 ~2.6 MB×2 往返 ≈ 0.05–0.1 ms，40 层合计 <2 ms/token（估算，A/B 定夺）；prefill absorbed-MMA 大 prompt split=1 时省 268 MB/层 写+读（估算：4.2K prefill −1~3 s）。
- **验收**：①`STRATA_XING4_SPLIT_CHECK=1` 数值对比 direct vs partials（同 split=1 条件）误差 ≤1e-6 量级（同 dtype 同归并树则应 bit 一致，如实记录）；②greedy 16/32 对照；③decode ITL 与 4.2K TTFT A/B。
- **风险**：引擎侧 direct 分支可能对 smem 布局有额外要求（tc 内核共享 smem buffer），实现前先读 `mla_latent_attn.cu` direct 分支的约束；不满足则登记放弃理由。

### P1-4 MTP 复评（条件触发）

- **触发条件**：P0-2 graph 化后实测 verify 62.3 ms 中 launch/同步占比仍 >30%（用 `XING4_SPEC_STATS=1` 抓）。不满足则永久关闭该项。
- **内容**：draft 步 streamSync+mlogits D2H（T:295-300）与 seed 同步拷贝（R:325-339/370/417-426）批量化/异步化；verify 窗 T≤8 已走 mmvq 多列（mat.cu:496-501）。
- **验收**：端到端 tok/s > spec0（56.8% 接受率下需 verify <45 ms/轮；达不到维持 spec0）。

### 2.5 P1 终态（2026-12-31 逐项量化，全部记录不实施）

| 项 | 量化 | 结论 |
|---|---|---|
| P1-1 代码项（kv_pos/ids 池化） | streams 大头已由 REQ_POOL 覆盖（F:1671 判定与 full_path 无关，profile 已加）；剩余 kv_pos 恒等表（128 KB/chunk）+ d_ids/d_weights（小 malloc×2/chunk）≈1–3 ms/chunk（c1536 下 4.2K=3 chunk） | **不实施**：已按配置面落地（REQ_POOL=1 入 profile），代码项收益在 malloc 缓存热后趋零 |
| P1-2 跨 chunk 专家驻留 | c1536 档 chunk 数少（4.2K=3），full-path 每层全量 64 专家 staging 的 miss 换 cached 双份 H2D+D2D 未必占优；P0-3 已证 staging 非 TTFT 主项 | **不实施**：B3 降级后失去立项前提 |
| P1-3 MMA direct 输出 | decode 常态 split=64（pick_splits_tc：tiles=2/resident=80/units=512 → cost 最优 n=64），part/pmd 往返 ≈512 KB/token ≈0.4 ms，占 latent-attn 3.9 ms 的 ~10%、全 token 的 **1–2%**；且 split>1 时在线归并必需 part，只有 split==1 场景（大 prompt，本就快）可省 268 MB/层 | **不实施**：收益 ≤2%，配不上引擎 API 路径切换 + 全量数值验证矩阵的成本 |
| P1-4 MTP | verify 62.3 ms ≈ 2 行全前向真实成本（2×33.8=67.6 观测吻合）；graph 无收益侧面印证 launch/同步份额可忽略 → 触发条件（>30% launch 占比）不成立 | **结案**：维持 `--spec 0`；Xing4.1 线的 MTP drafter 是未来新工作，不属本线 |

P1 总结：四项全部走完「量化→裁决」，无一需要改代码；本阶段净产出 = 常驻 profile 换代
（GPU_SAMPLE + REQ_POOL）与完整的决策依据记录。

## 3. P2 — 结构性优化（第三优先级，证据门槛制）

| # | 项 | 立项门槛 |
|---|---|---|
| P2-1 | distinct 专家 H2D 合并（id 排序成连续段，3×N 小拷贝 → 少数大拷贝） | P0-3 已证 staging 仅占 TTFT 小头 → **门槛未过，挂起** |
| P2-2 | 高频专家跨 token 预测预取 | decode 仍 staging-bound 且 PREFETCH 负优化根因（distinct vs 全量）被 P2-1 消除 |
| P2-3 | 长上下文 KV 读优化（B5：MMA Loader 16-head tile 去重反量化 / 标量 head 共享复读） | 32K 实上下文 decode 在 P0/P1 后仍 <20 tok/s |
| P2-4 | 多 GPU 负载均衡 | 有第二张卡接入本项目时再议（当前 T4 单卡） |

**明确不做**：PERFORMANCE_ANALYSIS §4 已封死路径全部；「修改架构检测使 SM75 进入不兼容 kernel」类操作永久禁止。

## 4. 排序与顺序依赖

```
P0-4（基线矩阵）────────────┐
P0-1 GPU 采样 ──┐           │
P0-2 graph A/B ─┼── 同一停机窗口内做完（冷启一次，多 profile 切换）
P0-3 pinned A/B ┘           │
        │                   │
        ▼ 汇报门：三项 A/B 完成，基线入档
P1-1 池化 → P1-3 MMA direct →（P1-2 / P1-4 按触发条件）
        │
        ▼ P2 按 §3 门槛逐项评估
```

## 5. 统一验收门禁（每项优化必过）

1. **编译**：`ninja -C /tmp/xing4-cuda-build strata`（容器内，CMake 源 /work/Strata/engine）。
2. **单测**：`ctest --test-dir /tmp/xing4-cuda-build -R xing4 --output-on-failure`（12/12 基线全绿）。
3. **数值**：
   - kernel 级：`STRATA_XING4_FUSED_CHECK=1` / `SPLIT_CHECK=1` / 既有 `iq4_xs_test`（65,536 穷举）；
   - 输出级：3 条 ≥96-token prompt（中/英/计数）greedy 逐字对照基线二进制；有差异须定位首差异并解释，不得含糊。
4. **性能**：A/B 同二进制同模型同 nonce，3 次中位，报告个体值；优化无收益或有回归 → 回滚该提交并在本文档记录。
5. **服务面**：`/health` 200；OpenAI API 流式 + 非流式各一次冒烟；多轮对话（前缀 reuse 路径）一次。
6. **文档**：结果回填 XING4_BENCHMARK_REPORT.md 对应节；提交信息引用本文档条目号。

## 6. 回滚总策略

- 全部 P0：profile env 级，秒级回滚；旧 profile 文件保留不覆盖。
- P1：每项独立 commit（`git revert` 即回滚）；二进制不覆盖 `strata-0.1.82-xing4-sm75-tc-moemmq-pf4`，新二进制独立命名。
- 现役 8096 服务与 8196 服务恢复命令在各任务执行时记录到 BENCHMARK_REPORT 的环境节。
