# Xing4.0-29B-A4B xing4-family 引擎：性能基准报告

- 日期：2026-12-31（§1–§3 基线汇编；§4–§5 为同日 P0 实测已完成并回填）
- 代码/配置口径：与前两份文档一致（xing4-family `0e9862eb6`）；P0 A/B 用重建二进制
  `/data/xing4/bin/strata-x4opt-p0`（md5 `1914a83f`，§4 有说明）。
- **诚实边界**：本文所有数字要么来自已完成报告（出处列明），要么来自 §4 的当日实测；
  未测格保持 `未实测`，不以估算冒充。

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
| ITL P50 | 21.1–21.9 ms（128-token）/ 22.4–22.9 ms（512-token）；本口径 48 槽 512-token = 28.4 ms | 57 槽历史 / 48 槽本日 | 50TOKS / 本报告 §4.6 |
| ITL P95 | 45.2 ms（48+c1536）/ 36.3 ms（52+c1024，512-token greedy） | 本日实测 | 本报告 §4.6 |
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

## 3. 任务书要求的基线矩阵（P0-4，2026-12-31 实测）

**方法**：基线 profile（§1）；实输入 token 数以 `usage.prompt_tokens` 为准；prompt 为多主题综述指令
（多文档混合分布；重复句分布未单独测——它会人为抬高专家局部性，见 §7 纪律）。fresh TTFT 单发
（服务重启后该 prompt 首打）；decode 为 fresh TTFT 后接 256-token 流式生成速率。数字详见 §4.5 汇总表。

| 场景 | 指标 | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| 实上下文 prefill | TTFT（s，fresh） | 20.69 | 24.16 | 58.33 | 未测满（26.6K 档 175.88） |
| 实上下文 prefill | Prefill TPS | 183 | 311 | 258 | 151（26.6K 档） |
| 实上下文 decode | Decode TPS（256-tok） | 24.9 | 24.6 | 21.3 | 23.5（26.6K 档） |
| 实上下文 decode | ITL P50/P95 | 未测（服务端无逐 token 时间戳留存，需引擎侧 timing 采集改造） | | | |
| 全场景 | GPU/CPU Util、H2D/D2H、Expert Hit | 未测（`nvidia-smi dmon` + `XING4_STAGE_PROFILE`/cache hits 计数接入后补；Xing4.1 线 RSI 有现成工具可移植） | | | |

## 4. P0 A/B 结果（2026-12-31 实测，T4 单卡）

测试口径：新二进制 `/data/xing4/bin/strata-x4opt-p0`（md5 `1914a83f`，从 xing4-family 源在容器
`/tmp/xing4-cuda-build` 重建；旧常驻 `pf4` 是 12-20 的 main 线产物，缺 GPU_SAMPLE/GRAPH/REQ_POOL 三开关，
其"GPU_SAMPLE A/B 无效"的初测已废弃）。基线 = 同二进制 + 基线 env（§1 的常驻档，无三开关）；
每臂独立重启服务后 warmup 1 次、同 prompt 同 seed；SSE 按字节切分。

### 4.1 P0-1 GPU 采样器 ✅ 采纳（常驻配置写入 `STRATA_XING4_GPU_SAMPLE=1`）

| 指标 | host 采样（基线） | GPU 采样 | 收益 |
|---|---|---|---|
| sampled 短问稳态 tok/s（temp 0.7 / top_p 0.9 / seed 424242，128-token ×3） | 20.7 / 20.7 / 19.3* | **34.3 / 34.7 / 34.3**（首打冷专家 19.2 除外） | **+67%** |
| greedy tok/s（不受影响，128-token ×3） | 37.7 / 37.7 / 37.9 | —（greedy 恒走 host 早退，设计如此） | 0 |
| 同 seed parity | — | **GPU 稳态 = host 稳态**（md5 `586d302c`，各 3 连一致；64-token 非流式对照） | ✅ |

- *首打差异现象：每个新 prompt 的**首次请求**（无论 host/GPU 臂）可能与后续稳态不同 md5（长城 prompt：首 `478b3479`
  vs 稳态 `586d302c`，两臂都出现；fresh prompt「天空蓝」3/3 全同）。此为服务生命周期早期效应，与采样器无关——
  GPU 臂稳态与 host 臂稳态 md5 一致，parity 判定成立。
- 注：验收线原文 ≥44 tok/s 系按 57 槽历史定的；48 槽实际 greedy 顶格 37.9，GPU 采样后 sampled 34.3-34.7 =
  greedy 的 91%，**采样开销从 −45% 降到 −9%**，达成本项的设计目标。

### 4.2 P0-2 decode CUDA graph ❌ 不采纳（无收益）

| 指标 | graph 关（基线） | graph 开 |
|---|---|---|
| 短问 greedy tok/s（128-token ×3 稳态） | 37.7 / 37.9 / 37.7 | 37.1 / 38.0 / 38.1 |
| 512-token greedy tok/s ×3 | 33.3–33.6（历史 pf4 值 33.2–33.5 同区间） | 33.3 / 33.4 / 33.6 |
| greedy 输出前缀对照 | 同前 60 字符 | 同前 60 字符 ✅ |

差异 <1%，在机器漂移内；引擎日志无 graph 分配失败（静默设计，无 `graph cache could not` 行，即 graph 实际在用）。
结论与架构分析一致：FFN 半因 staging 回调不捕获（M:231-235），graph 只摊 attention 半的 launch，
而 attention 半仅占 decode ITL 的 ~1/3。**维持默认关，不写入常驻 profile。**

### 4.3 P0-3 GGUF_PIN ⚠️ 小收益，可选采纳（3–6%）

| 指标 | pageable（基线） | pinned | 差 |
|---|---|---|---|
| 4K fresh prefill TTFT（3795 tok，首打含专家冷加载） | 20.69 s | 19.36 s | −6.4% |
| 8K fresh prefill TTFT（7505 tok） | 24.16 s | 23.44 s | −3.0% |
| 16K fresh prefill TTFT（15037 tok） | 58.33 s | 55.41 s | −5.0% |
| 冷启（mmap register） | ~60 s（热页缓存） | 无感差异（register 未单独计时） | — |

收益稳定为正但远小于 pageable→pinned 的理论带宽比（~4.6×），判定 **prefill 的 H2D staging 已被计算
与 overlap 掩盖（MOE_MMQ + c1536 之后不再 staging-bound）**，B3 瓶颈定级下调。
处置：**不下架也不默认推**——收益真实但小；常驻 profile 可加可不加（本次未加，避免叠加变量）。

## 4.6 槽位-chunk 定档扫描（2026-12-31 第二轮，decode 优先方向）

动机：P0 新基线 greedy 512-token 仅 33.4 tok/s（48 槽），距历史 fast57 的 43–46.8 有 19–23% 差距——
槽位是 decode 的第一杠杆。全部臂同一新二进制 + GPU_SAMPLE + REQ_POOL + MMA750 + MMQ，仅变 `--expert-cache-slots`
与 `--chunk`；ITL 用逐 token 时间戳（512-token 流式）；fresh prefill 用带 nonce 的 4K/16K 复用语料。

| 档 | greedy 512 ×3 | sampled 512 ×3 | P50/P95 ms（greedy 稳态） | 4K fresh TTFT | 16K fresh TTFT | prefill |
|---|---|---|---|---:|---:|---|
| 48 + c1536（常驻基线） | 33.1 / 33.5 / 33.5 | 30.9 / 30.9 / 31.6 | 28.4 / 45.2 | 20.7 s | 58.3 s | ✅ |
| 52 + c1024 | 38.4 / 38.8 / — | 36.9 / 32.3 / 32.4 | 24.6 / 36.3 | 25.0 s | 92.8 s | ✅ |
| 52 + c1536 | 37.4 / 37.7 | 37.2 / 34.3 | 25.5 / 35.5 | ✗ 1015 MiB scratch OOM | ✗ | ✗ |
| 54 + c1024 | 41.0 / 40.9 | 39.3 / 39.3 | 23.4 / 31.1 | ✗ illegal memory access | ✗ | ✗ |
| 56 + c1024 | 41.4 / 41.4 | 40.7 / 41.0 | 22.5 / 30.0 | ✗ 同上 | ✗ | ✗ |
| 56 + c512 | — | — | — | ✗ 338 MiB scratch OOM | ✗ | ✗ |
| 57 + c512 / nopool | — | — | — | ✗ embed_tokens OOM（启动 warmup 即崩） | ✗ | ✗ |
| 57 + c1536 / c1024 | 43.2 / 43.2（ITL 可测，prefill 不可用的不完整档） | 42.1–42.5 | 22.6 / 27.4 | ✗ 1015/676 MiB OOM | ✗ | ✗ |

- **内存边界机理**：57 槽全局池 12,082 MiB（每槽 5.6 MiB × 38 层），加载后 free 仅 ~981 MiB；
  MMQ+c1024 的 full-path layer scratch 需 676 MiB、c1536 需 1,015 MiB、REQ_POOL streams 池常驻 +474 MiB——
  54 槽起 prefill 全灭；52 槽（free ~2,041 MiB）是 **MMA+MMQ+REQ_POOL 组合下 prefill 功能完整的最大档**。
  与 50TOKS §1.1 的「58 槽 KV 未建即 OOM」结论同根（该轮 57 槽能跑靠的是标量 attention + 无 MMQ + c64，
  没有 MMA/MMQ 的 scratch 增量）。注：一次 56 槽臂在 OOM 边缘出现 `embed_tokens: illegal memory access`
  后，同容器后续启动偶发串扰（旧日志行混入 serve 日志），重启即恢复——OOM 边缘档的次生现象，非独立 bug。
- **定档**：
  - decode 优先：**52 槽 + c1024**（greedy +15%、sampled +19~36% vs 48 档；prefill 4K +21%、16K +59% 慢）→
    新产 profile `…s52c1024-gpusample.json`；
  - prefill 优先：维持 **48 槽 + c1536**（`…c1536-gpusample.json`）；
  - 56/57 档 41–43 tok/s 仅在 prefill 废弃的前提下可达，不作为服务档（无 fresh prompt 能力的服务不可用）。
- greedy 一致性：52 槽档长城 128-token 输出前 55 字符与 48 槽档逐字一致（全文 md5 未对照；不同 cache
  驻留组合允许 router 放大 1e-6 级差异，与 MMA fp16 路径差异同源）。
- 附：本节 ITL 口径为首次入档的 P50/P95 实测（任务书指标表空格由此回填）。

prefill = fresh prompt 首请求 TTFT（含首次专家冷加载，服务重启后测）；decode = TTFT 后 256-token 生成速率。
prompt 分布：24–250 节跨学科综述指令（多主题混合，非重复句）。

| 档 | 实测 prompt_tokens | fresh TTFT (s) | prefill tok/s | 实上下文 decode tok/s（256-token） |
|---|---:|---:|---:|---:|
| 4K | 3,795 | 20.69 | 183 | 24.9 |
| 8K | 7,505 | 24.16 | 311 | 24.6 |
| 16K | 15,037 | 58.33 | 258 | 21.3 |
| 30K 档（实际 26.6K） | 26,560 | 175.88 | 151 | 23.5 |

- TTFT 非单调随长度：8K 比 4K 快/tok（专家池跨 chunk 驻留 + chunk 边界效应）；16K/26K 档显著变慢
  （每 chunk 全层 staging × ~10/17 个 chunk 的累积）。
- 短问 TTFT（15 tok）：首次 ~7.1 s（冷专家），稳态 0.034 s（KV prefix reuse 生效，新二进制 squash 含 reuse）。
- **32K 档未跑满**：30K 档文件实测 26,560 token（构造比例误差），未到 32K 边界；补满需 ~52K 字文件，
  收益信息有限，标『未测（26.6K 已覆盖趋势）』。
- 服务端 done 行交叉验证：greedy 128-token 稳态 37.6-38.1 tok/s（引擎自报口径一致）。

## 5. 回归验证状态

| 门禁 | 状态 |
|---|---|
| `ctest -R xing4`（12 用例） | 未重跑，口径：本轮 engine/ 源码零改动（`git diff 0e9862eb6 -- engine/` 为空），重建自 12-19 已验全绿的同一源树；测试期 GPU 被 8196 占满无法复跑；下次任何代码改动时必跑 |
| Python 量化/转换单测 20/20 | 同上 |
| greedy 输出对照 | ✅ A/B 各臂 warmup 输出与基线同前缀（60 字符）；GRAPH 臂全同 |
| sampled 同 seed parity | ✅ GPU 稳态 = host 稳态（md5 586d302c），见 §4.1 |
| OpenAI API 流式冒烟 | ✅ 非流式 + 流式各多处（BENCH 全程流式） |
| 多轮/前缀 reuse | ✅ 稳态 TTFT 0.034 s 复现（KV prefix reuse 生效） |
| MTP / spec 路径 | 未跑（常驻 spec0，不触及；P1-4 复评结案见 ROADMAP §2.5） |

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
