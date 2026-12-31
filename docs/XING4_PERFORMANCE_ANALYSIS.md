# Xing4.0-29B-A4B xing4-family 引擎：性能瓶颈分析（第一阶段）

- 日期：2026-12-31
- 代码口径：与 [XING4_ARCHITECTURE_AUDIT.md](XING4_ARCHITECTURE_AUDIT.md) 相同（xing4-family，tip `0e9862eb6`；行号缩写 F/L/M/MLA/R/T/K/H/DM 同该文档 §0）。
- 常驻参考配置：`terminal/strata-xing4-29b-a4b-iq4xs-sm75-tc-32k-c1536-final.json`
  （IQ4_XS + KV q8_0 + global cache 48 槽 + CACHE_PROFILE + OVERLAP + IQ4XS_DECODE=fast
  + ATTN_MMA_MIN_CC=750 + MOE_MMQ=1，chunk 1536，spec 0，token_embd host）。
- 所有实测数字出处：本文只引用已完成报告的实测值，静态推断一律标注「估算」，未实测标注「未实测」。

---

## 1. 当前性能基线（实测汇总）

| 指标 | 值 | 条件 | 出处 |
|---|---|---|---|
| decode 短问热态（greedy） | 45.7–46.8 tok/s（p50 ITL 21.1–21.9 ms） | 57 槽 chunk 64 spec0 | 50TOKS §1 |
| decode 512-token 输出 | 43.3–44.3 tok/s | 同上 | 50TOKS §1 |
| decode（sampled 请求，host 采样） | 23–26 tok/s | 未开 GPU_SAMPLE | PR 草稿实测 |
| 4.2K prefill TTFT | 27.6 s（c1536）；64.6 s（c256） | 48 槽 | SM75_TC §9 |
| 4.2K prefill 吞吐 | ~157 tok/s（4333/27.6） | c1536 | 由 TTFT 折算 |
| 17.2K prefill TTFT | 148.2 s（118.5 tok/s） | c1536 | SM75_TC §9 |
| 4.3K 长上下文 decode | 11.1–15.1 tok/s | 随专家命中波动 | 50TOKS §1 |
| context 矩阵 decode（Q4_K 档） | 4K=50.0 / 8K=47.9 / 16K=45.9 / 32K=43.6 / 64K=39.3 / 128K=29.1 / 256K=14.9 tok/s | 容量分配、短 prompt | CONTEXT_BENCH §1 |
| 阶段拆分（每 token，40 层合计） | attn 11.3 ms + ffn 13–15 ms + tail 0.3 ms | 57 槽 | 50TOKS §1 |
| ffn 细分 | hc+norm 1.6 ms，experts 11–13 ms | 同上 | 50TOKS §1 |
| MTP D=1 | 接受率 56.8%；draft 2.4 ms + verify 62.3 ms；端到端 27.4 < 29.6 tok/s | 40 槽 | MTP_SCRATCH §1 |
| MoE MMQ（MOE_MMQ=1） | routed 57.3→14.4 ms（microbench，4.0×）；端到端 4.2K 仅省 ~3.5 s | 48 槽 | SM75_TC §8 |
| H2D pageable 带宽 | ~1.3 GB/s | 本机大块 cudaMemcpyAsync | SM75_TC §10 |
| 57 槽上限 | 58 槽 KV 未建即 OOM；57 槽加载 KV+scratch 后空闲 ~126 MiB | — | 50TOKS §1.1 |

## 2. 每 token 时间模型（短问 decode，21–23 ms/token）

```
21-23 ms/token（40 层）
├─ attention 半 11.3 ms：pre 1.7 / project 2.2 / absorb 0.9 / latent-attn 3.9 / out+hc 1.9
├─ ffn 半 13-15 ms：hc+norm 1.6 / experts 11-13
│     experts 内含：38 层 × (路由回读等待 + staging H2D 串行部分 + grouped matvec + combine)
└─ tail 0.3 ms（含 F:2156 同步 + logits D2H + host 采样早退）
```

50 tok/s 需要 20.0 ms/token；差距 7–12%，**瓶颈同时落在 attention 与 IQ4_XS 专家解码两侧**（50TOKS 结论）。

## 3. 瓶颈清单（证据 → 影响 → 判级）

### B1 ｜非 greedy 请求 host 全词表排序 —— 已证实，影响最大

- 证据：`sampler.cpp:121-128`（top_k≤0 时 `std::sort` 全 131,072 候选）；`run.cpp:283-286` 注释自认「about 20 ms a token, half the decode rate」；GPU 采样器已实现但默认关（`run.cpp:288`），常驻 profile 未设 `STRATA_XING4_GPU_SAMPLE`。
- 影响：sampled 请求 23–26 vs greedy 46–49 tok/s，**~2× decode 损失**。
- 判级：P0（开关级）。

### B2 ｜每 routed 层 host↔GPU ping-pong —— 已证实

- 证据：M:340-360（ids D2H 回读）、M:469（`cudaEventSynchronize(ids_ready)` 每 routed 层 1 次）、M:478-482（slots 回传 H2D + `copies_done` 等待）。38 个 routed 层 → 每 token 38 次 host 醒来。
- 影响：experts 11–13 ms/token 的主要组成。彻底消除需整层 64 专家全 pinned 驻留（`global_slot_lut_ready` F:483-490）——48/57 槽下不可达（<64），LUT 路径从未触发。
- 缓解现状：OVERLAP 让 shared 专家与拷贝并行（M:427）；FFN 半 CUDA graph 已实现（`standard_moe_graphable` M:231-235）但整开关默认关。
- 判级：P0-2 先开 graph A/B；结构性消除属 P2。

### B3 ｜prefill 专家 staging H2D 带宽 —— 已证实

- 证据：q8 KV 48 槽下 prefill 走 full-path 全量 staging；pageable H2D ~1.3 GB/s（SM75_TC §10 实测，拆小块无改善）；c1536 时 distinct 专家≈整层 64 → 每层 ~576 MB（5.6 MiB×64×[gate+up+down] 每专家 ~9 MB × 64）。
- 影响：4.2K TTFT 的 ffn 部分（5.0–5.8 s/chunk）；chunk 从 64→1536 的 TTFT 降低（129.8→27.6 s）全部来自 staging 总量摊薄。
- 判级：P0-3（STRATA_GGUF_PIN 注册 mmap 走 DMA，预期 1.3→~6 GB/s，PCIe x8 gen3）；full-path 请求池化 P1。

### B4 ｜MMA 路径恒走 partials+merge（无 direct 输出）—— 已证实（代码级）

- 证据：`mla_gpu.cu:1705` 恒调 `mla_latent_attn_partials`；`MlaLatentArgs.out`（direct 合并结果输出，mla_latent_attn.hpp:92）在 Xing4 侧从未设置；随后必跑 `mla_merge_k`（MLA:2011）。split 计数已在大 prompt 时归 1（`mla_mma_splits:1657-1658`，n_tok×(n_head/16)≥8×SM 时 split=1 并有注释说明 4.3K prefill 曾因此慢 ~10%），**但 split=1 时仍付 part 写+读往返**：decode 窗 n_split>1（13×SM 目标，T4 40 SM），part = 32 head×1 tok×n_split×512×4B ≈ 2.6 MB×n_split/层 写+读。
- 影响（估算）：decode 20 ms/token 中 attention 3.9 ms 的组成部分；预期 <1 ms/token。
- 判级：P1-3。

### B5 ｜KV 重复读/反量化 —— 已证实（结构性）

- 标量路径：每 head 各读一遍同一 latent 行（32×，MLA:1004-1005），L2 兜底；head-group 共享已实现但实测更慢（MLA:1541 注释）。
- MMA 路径：Loader 每 16-head tile 重复反量化 q8_0（32 head → 每 key 每 query 2 次；引擎侧 mla_latent_attn.cu:810 注释自标记）。
- 影响：短问 decode 非瓶颈；**长上下文 decode 随 n_kv 线性放大**（4.3K 实测 11–15 tok/s 的组成部分）。
- 判级：P2（长上下文专项，先测后动）。

### B6 ｜decode 逐 token 的一次性杂项 —— 已证实（单点小）

- `head.cu:57-60`：embed_tokens 每 token 单独 launch dequant（chunk 内也是逐 token 循环）。
- miss 专家每专家 3 条小 H2D（F:855-862）；LRU 受害者 O(total_slots) host 线性扫（F:716-729，global 最大 ~2200 槽）。
- 回读后 H2D 恢复 ids 仅服务 debug 钩子（M:578-582）。
- prefill 非 REQ_POOL 路径每 chunk 2×237 MiB streams malloc/free（F:1668-1709）+ kv_pos 恒等表重建（F:1758-1765）。
- 判级：P1-1（池化）；其余登记不立项。

### B7 ｜MTP 负收益 —— 已实测关闭

- D=1 端到端 27.4 < 29.6 tok/s（MTP_SCRATCH）；根因 verify 62.3 ms/轮中 launch/同步占比过高（每 draft step streamSync+mlogits D2H，T:295-300；seed 组装同步拷贝 R:325-339/370/417-426）。
- 判级：维持 `--spec 0`；仅当 graph 化后 verify 占比实测仍 >30% 才复评（P1-4 条件触发）。

## 4. 已封死路径（禁止重复立项）

| 路径 | 实测结论 | 出处 |
|---|---|---|
| STAGE_PREFETCH 双缓冲预取 | 两套 prompt 负优化（26.8→35.1 s / 25.7→33.5 s）：distinct 才拷 vs 固定拷 64 放大 5–10× 流量 + pageable 1.3 GB/s | SM75_TC §10 |
| sm_75 prompt GEMM IMMA | pgemm 占 4.2K prefill 仅 0.82%（1.106 s），收益封顶 | SM75_TC §6 |
| TC + chunk ≥2176 | `embed_tokens: illegal memory access` | 50TOKS §2 |
| TC + chunk 64 | 4.2K TTFT 115 s | 50TOKS §2 |
| IQ4XS_ROWS=4（8 streams） | 40.0 < 43.3 tok/s，已回滚 | 50TOKS §2 |
| IQ4_XS 查表继续挤压 | lookup_fast 已为寄存器常量 + 共享 LUT 最优形态；剩余（raw 双缓冲、unroll 2）预期 <5% | IQ4XS_DECODE 报告 §1 |
| MTP 常驻开启 | 负收益（B7） | MTP_SCRATCH |
| 64 专家全常驻 | 58 槽即 OOM，15.6G 卡不成立 | 50TOKS §1.1 |
| sm_75 误入 ≥800 内核 | 架构门槛正确（MIN_CC 链 + 引擎侧 cc≥75 + smem 50.5<64KB），现实现无违规；禁止为提速改动门槛 | SM75_TC §2 |

## 5. sm_75（T4）能力边界核对

| 能力 | T4 (sm_75) | 代码现状 |
|---|---|---|
| FP16 Tensor Core（m16n8k8 Turing 两段） | ✅ | MLA MMA 路径已用（tc.inc:44-55 ≥750 分支） |
| INT8 IMMA m16n8k32 | ❌（≥800） | prompt_gemm.cu:315/731 正确挡住，走 dp4a |
| m16n8k16 HMMA | ❌（≥800） | tc.inc 同上正确分流 |
| smem opt-in 上限 | 64 KB/block | tc 路径 50.5 KB 通过；split+MT=2 需 69 KB 不可用（PRD 已核） |
| DP4A | ✅（≥610） | IQ4_XS/Q8_0 decode、pgemm 主力 |
| bf16 | ❌ 硬件无 | BF16 权重（q_nope/wv_b）走 `bf16_gemv_cols` 标量（mat.cu:520-523） |
| PDL / 程序化依赖 | ❌（≥900） | 引擎侧 pdl 分支不触达 |

## 6. 与 Qwen4-35B-A3B 的量级差（背景参照）

4.2K prefill：Qwen4 778.5 vs Xing4 23.2 tok/s（IQ4_XS 早期，现 c1536 档 ~157）；差距根源是 Qwen4 走 dense GEMM + 大 prefill batch，Xing4 是 MoE 专家流式搬运 + MLA 特化内核（12-19 报告 §5）。这不是本审计要闭合的差距（模型形态不同），但 prefill B3 是唯一可逼近方向。

## 7. 优先级判定汇总

```
P0（开关/零代码）：
  B1 GPU 采样器        → sampled decode 23-26 → 46-49 tok/s（预期 = greedy 档）
  B2 CUDA graph        → decode ITL -10~15%（待测）
  B3 GGUF_PIN          → prefill staging H2D 1.3 → ~6 GB/s（待测）
  基线矩阵补齐（4K/8K/16K/32K 实上下文 + 任务指标表）
P1（单点代码，逐项 A/B）：
  full-path chunk setup 池化（B6）
  跨 chunk 专家驻留量化后决定 full↔cached 切换（B3 后续）
  MMA direct 输出分支（B4）
  MTP 复评（仅当 graph 后 verify 占比 >30%）
P2（结构性，P0/P1 有证据后）：
  distinct 专家 H2D 合并成连续大拷贝
  高频专家跨 token 预测预取（有负优化前科，证据门槛高）
  长上下文 KV 读优化（B5）
不做：§4 全部。
```

每项的验收口径与回滚方案见 [XING4_OPTIMIZATION_ROADMAP.md](XING4_OPTIMIZATION_ROADMAP.md)。
