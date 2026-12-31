# Xing4.0-29B-A4B xing4-family 引擎：性能基准报告

- 日期：2026-12-31（基线汇编 + 待测位；P0 A/B 数字将在实测后回填）
- 代码/配置口径：与前两份文档一致（xing4-family `0e9862eb6`）。
- **诚实边界**：本文 §1–§2 的数字全部来自已完成的实测报告（出处列明）；§3 起为待测项，
  当前一律标 `未实测`，任何格子没有实测值就保持 `未实测`，禁止以估算冒充实测。

---

## 1. 硬件与软件环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA Tesla T4（sm_75），15,360 MiB，70 W 上限 |
| PCIe | x8 gen3 实跑（RSI metrics 首采证实降半宽；理论 pinned DMA ~6 GB/s） |
| 驱动 / CUDA | 575.57.08 / 12.8.1（容器 `strata-dev`，nvcc 12.8.93） |
| 模型 | `xing4_0-29b-iq4_xs.gguf`（15.56 GiB，arch=xing4_0，977 张量） |
| 几何 | 40 层（2 dense + 38 routed）+ 1 MTP；64 专家 top-4 + 1 shared；MLA 512/768/64/32h；vocab 131,072 |
| tokenizer | `/work/Strata/packs/xing4-29b-a4b-q6_k/tokenizer` |
| 引擎二进制（基线） | `/data/xing4/bin/strata-0.1.82-xing4-sm75-tc-moemmq-pf4` |
| 基线 profile | `terminal/strata-xing4-29b-a4b-iq4xs-sm75-tc-32k-c1536-final.json`（env：TOKEN_EMBD_HOST=1, CACHE_POLICY=global, CACHE_PROFILE=1, OVERLAP=1, KV=q8_0, IQ4XS_DECODE=fast, ATTN_MMA_MIN_CC=750, MOE_MMQ=1；args：--context 32768 --chunk 1536 --expert-cache-slots 48 --spec 0） |
| 服务 | 0.0.0.0:8096（与 8196 Xing4.1 服务互斥） |

## 2. 基线指标（已实测汇编）

### 2.1 任务书指标表（当前可得值）

| 指标 | 值 | 条件 | 出处 |
|---|---|---|---|
| TTFT（短问） | 0.16–0.20 s（热态） | 57 槽 chunk 64 | 50TOKS §1 |
| TTFT（4.2K prompt） | 27.6 s（c1536）/ 64.6 s（c256） | 48 槽 | SM75_TC §9 |
| TTFT（17.2K prompt） | 148.2 s | c1536 | SM75_TC §9 |
| Prefill TPS（4.2K） | ~157 tok/s（4333 tok / 27.6 s 折算） | c1536 | 折算，非引擎直报 |
| Decode TPS（短问 greedy 热态） | 45.7–46.8 tok/s | 57 槽 | 50TOKS §1 |
| Decode TPS（512-token） | 43.3–44.3 tok/s | 57 槽 | 50TOKS §1 |
| Decode TPS（sampled，host 采样） | 23–26 tok/s | 未开 GPU_SAMPLE | PR 草稿 |
| Decode TPS（4.3K 上下文） | 11.1–15.1 tok/s | 随专家命中波动 | 50TOKS §1 |
| GPU Memory | 14,345 / 15,360 MiB（spec0 档）；57 槽加载 KV+scratch 后空闲 ~126 MiB | — | RSI metrics / 50TOKS §1.1 |
| GPU Utilization（decode 期） | 0%（CPU lane 等待期；GPU 只在 prefill/搬运忙） | Xing4.1 侧 RSI 采样，**Xing4.0 线未实测** | 记忆-首采（口径不同，仅参照） |
| CPU Utilization | 未实测 | — | — |
| Expert Hit Rate | 未实测（CACHE_PROFILE 有 hits 计数，未成报告数字） | — | — |
| H2D Bandwidth（pageable） | ~1.3 GB/s | 大块 cudaMemcpyAsync | SM75_TC §10 |
| D2H Bandwidth | 未实测（logits 512 KiB/token + ids 608 B/层/token 量级估算） | — | — |
| ITL P50 | 21.1–21.9 ms（128-token）/ 22.4–22.9 ms（512-token） | 57 槽 | 50TOKS §1 |
| ITL P95 | 未实测（报告只有 P50 与均值） | — | — |
| TTFT P50/P95 | 未实测 | — | — |

### 2.2 上下文容量矩阵（Q4_K 档，容量分配、短 prompt decode）

| context | q8 KV | 可用槽/层 | decode 中位 | 热态两次 |
|---:|---:|---:|---:|---:|
| 4,096 | 105 MiB | 55 | 49.97 tok/s | 49.97 / 50.20 |
| 8,192 | 210 MiB | 54 | 47.92 | 47.92 / 48.90 |
| 16,384 | 420 MiB | 53 | 45.92 | 45.92 / 46.29 |
| 32,768 | 840 MiB | 51 | 43.59 | 43.59 / 44.32 |
| 65,536 | 1,680 MiB | 48 | 39.29 | 39.29 / 39.64 |
| 131,072 | 3,360 MiB | 40 | 29.06 | 29.06 / 30.01 |
| 262,144 | 6,720 MiB | 25 | 14.85 | 14.85 / 15.36 |

出处：CONTEXT_BENCH §1。注意：这是「容量已分配、prompt 仍短」的 decode；**实上下文填满后的吞吐未测**（任务书 §四要求的就是后者）。

### 2.3 阶段拆分（每 token，40 层合计，57 槽）

```
attention 11.3 ms（pre 1.7 / project 2.2 / absorb 0.9 / latent-attn 3.9 / out+hc 1.9）
ffn       13–15 ms（hc+norm 1.6 / experts 11–13）
tail       0.3 ms
```

出处：50TOKS §1（`STRATA_XING4_STAGE_PROFILE=2`）。

### 2.4 量化档横评（同脚本同机）

| 对比 | 值 | 出处 |
|---|---|---|
| IQ4_XS vs Q4_K 短问 decode | 46.5 vs 63.4 tok/s（Q4_K 快 1.8×，IQ4_XS codebook 查表开销） | IQ4XS_BENCH §1 |
| IQ4_XS vs Q4_K 4.2K prefill | 23.2 = 23.2 tok/s（打平） | 同上 |
| chunk 扫描（4.2K） | 64→256：23.2→30.7；1024（48槽）：31.8 | 同上 §1.6 |

## 3. 任务书要求、当前未测的项（P0-4 待办，实测后回填）

**统一方法**：基线 profile（§1）；每格 3 次取中位；同 nonce；实输入 token 数以引擎 `usage.prompt_tokens` 为准；prompt 用固定语料集（4K/8K/16K/32K 四档，各含「重复句」与「多文档混合」两种分布——重复句会人为抬高专家局部性，单一分布会误导 expert hit 结论）。

| 场景 | 指标 | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| 实上下文 prefill | TTFT（s） | 未实测 | 未实测 | 未实测 | 未实测 |
| 实上下文 prefill | Prefill TPS | 未实测 | 未实测 | 未实测 | 未实测 |
| 实上下文 decode | Decode TPS | 未实测 | 未实测 | 未实测 | 未实测 |
| 实上下文 decode | ITL P50/P95 | 未实测 | 未实测 | 未实测 | 未实测 |
| 全场景 | GPU/CPU Util、H2D/D2H、Expert Hit | 未实测（`nvidia-smi dmon` + `XING4_STAGE_PROFILE`/cache hits 计数接入后补） | | | |

## 4. P0 A/B 结果（待实测后回填）

### 4.1 P0-1 GPU 采样器

| 指标 | host 采样（基线） | GPU 采样 | 验收（≥44 tok/s） |
|---|---|---|---|
| sampled 短问 tok/s | 23–26（历史实测） | 未实测 | — |
| 同 seed parity | — | 未实测 | — |

### 4.2 P0-2 decode CUDA graph

| 指标 | graph 关（基线） | graph 开 |
|---|---|---|
| 短问 greedy tok/s | 45.7–46.8（57 槽历史值；48 槽基线需重测） | 未实测 |
| ITL p50 / p95 | 21.1–21.9 / 未测 | 未实测 |
| greedy 逐字对照 | — | 未实测 |

### 4.3 P0-3 GGUF_PIN

| 指标 | pageable（基线） | pinned |
|---|---|---|
| 4.2K prefill TTFT | 27.6 s（48 槽 c1536） | 未实测 |
| 17.2K prefill TTFT | 148.2 s | 未实测 |
| 冷启（register 耗时） | ~40 s（热页缓存） | 未实测 |
| RAM 增量 | — | 未实测（预期 0，register 不复制） |

## 5. 回归验证状态

| 门禁 | 状态 |
|---|---|
| `ctest -R xing4`（12 用例） | 上次全绿（12-19 报告，M1/M2 落地后）；本轮审计未改代码，无需重跑 |
| Python 量化/转换单测 20/20 | 同上 |
| greedy 3 条逐字对照 | 未跑（P0 A/B 时必做） |
| `iq4_xs_test` 65,536 穷举 | 已含在 ctest |
| OpenAI/流式/多轮冒烟 | 未跑（P0 A/B 时必做） |

## 6. 历史优化收益存档（已落地项，勿重测）

| 优化 | 前 | 后 | 提交/出处 |
|---|---|---|---|
| sm_75 MMA attention（MIN_CC=750）4.2K prefill | 21.4 tok/s | 35.0 tok/s（1.64×） | SM75_TC |
| 同上 13.4K TTFT | 1,319 s | 393 s（3.36×） | SM75_TC |
| chunk 64→1536（48 槽） | 129.8 s | 27.6 s（4.2K TTFT） | SM75_TC §9 |
| REQ_POOL streams 复用（window 路径） | 每 chunk 1,039 ms setup | 17–19 ms | PREFILL_TTFT §2 |
| IQ4_XS decode fast lookup | 34.3 tok/s | 46.5 tok/s（+38%） | IQ4XS_DECODE_BENCH |
| MoE MMQ（prompt 路由专家 GEMM 化） | routed 57.3 ms | 14.4 ms（4.0×，端到端 +3.5 s/4.2K） | SM75_TC §8 |
| MTP D=1 | spec0 29.6 tok/s | 27.4 tok/s（负收益，弃用） | MTP_SCRATCH |
| 关闭层预取（c4352 档时代） | 7.2 s | 6.6–6.8 s（4.2K TTFT） | PREFILL_TTFT §1 |

## 7. 测量纪律（沿自既有报告，新测量沿用）

- SSE 解析按字节 `b"\n"` 切分后 `json.loads`（requests ISO-8859-1 陷阱，PREFILL_TTFT §3）。
- hash/输出对比用 content 本体，`sys.stdout.write` 存档防 print 换行污染。
- expert-cache 相关隔离配置（`--no-expert-cache` 等）轮次不得与默认轮混比（Xing4.1 线教训）。
- md5/逐字对照在**同一二进制**上的输出才可比；跨二进制允许 fp16 路径差异但须定位首差异。
