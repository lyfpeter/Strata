# Xing4.0-29B-A4B xing4-family 引擎：完整架构审计

- 日期：2026-12-31（第一阶段审计，只读，未改任何代码）
- 审计对象：`xing4-family` 分支（tip `0e9862eb6`，= `origin/xing4-family`）。
  审计执行时主仓工作区检出在 `Xing4.1`，但 `engine/src/xing4_gguf/`、
  `engine/include/strata/xing4_gguf/`、`terminal/strata_control/xing4_family.py`、
  `terminal/serve/xing4_dialect.py` 与 `xing4-family` **逐文件一致**
  （`git diff xing4-family HEAD -- <上述路径>` 为空），行号引用对两个分支同时有效。
- 硬件口径：NVIDIA Tesla T4（sm_75，15,360 MiB，70 W 上限，PCIe x8 gen3 实跑——metrics 首采证实降半宽）。
- 行号缩写：`F=`engine/src/xing4_gguf/forward.cu，`L=`layer_gpu.cu，`M=`moe_gpu.cu，
  `MLA=`mla_gpu.cu，`R=`run.cpp，`T=`mtp.cu，`K=`kv_cache.cu，`H=`head_gpu.cu / head.cu，
  `DM=`own/decode_mv.cu，均相对 `engine/src/xing4_gguf/`。

---

## 1. 模型几何（GGUF 头实测，非转述）

`/data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf`（977 张量，57 kv 项，arch=`xing4_0`）：

| 项 | 值 |
|---|---|
| trunk 层数 | 40（leading_dense_block_count=2 → **38 个 routed 层**） |
| MTP | nextn_predict_layers=1（blk.40，GGUF 内与主模型逐字节相同的 shared 权重除外） |
| 专家 | expert_count=64 / expert_used_count=4（top-4）/ expert_shared_count=1 / expert_ff=1024 |
| 隐藏 | embedding_length=3584；feed_forward_length=9216（dense 块） |
| MLA | head_count=32、q_lora_rank=768、kv_lora_rank=512、value_length=512、qk_nope=128（key_length_mla=192−64）、rope.dimension_count=64 |
| 词汇表 | 131,072；tokenizer.ggml.model=llama |
| 上下文 | 262,144（yarn，factor=64，original=4096） |
| 超连接 | hyper_connection.count=4（Sinkhorn 20 迭代，rms eps=1e-7） |
| 量化 | general.file_type=30（IQ4_XS），dense/attention 部分 F16/BF16/Q8_0 载体 |

IQ4_XS 文件 15.56 GiB（450 个 IQ4_XS 张量）；同引擎支持 Q4_K / Q6_K。

## 2. 权重驻留布局（Model::load，F:2217 起）

```
mmap GGUF（shard 只读映射，不做 host 反量化）
  ├─ upload()  (F:96-120)：cudaMalloc + cudaMemcpy 原样上载 ──▶ GPU 常驻
  │    非 MoE 权重：hc_*（加载期 F16→F32 展宽 F:154-183）/ attn_* / ffn_norm /
  │    router / shared 专家 / dense FFN (F:195-218)；output 头 + output_norm (F:2243)
  ├─ token_embd：默认 GPU；STRATA_XING4_TOKEN_EMBD_HOST=1 → upload_host() (F:125-152)
  │    pinned+zero-copy 映射（失败回落 GPU）。常驻 profile 开启。
  └─ routed 专家 gate/up/down 三平面：源指针直指 mmap (ExpertLayout.src_* F:431-433)
       ──▶ host 常驻，按需上载进 expert cache（per-layer 或 global pool arena）
STRATA_GGUF_PIN=1 (F:1177-1200)：整片 mmap cudaHostRegister 为 pinned，直接 DMA。
```

GPU expert cache（`expert_cache.hpp`、`forward.cu`）：

- 槽数：`auto_expert_cache_slots()`（expert_cache.hpp:56-66）按「非专家权重驻留后的 free VRAM − reserve」计算，reserve = 512 MiB 安全垫 + 全量 arena + 512 MiB（F:2387-2391）；`--expert-cache-slots` / `STRATA_XING4_EXPERT_SLOTS` 显式覆盖（R:72-83）。
- 策略：`STRATA_XING4_CACHE_POLICY=global`（单池 slots×routed_layers 个槽，key=(layer,expert)，F:1274-1276）或 per-layer 每层独立 arena（F:286-295）。
- 映射状态全在 host：`slot_of`/`owner`/`last_use`（LRU tick；F:289-308），global 模式另有 `freq`/`pinned`/device 镜像 `slot_of_dev`（F:309-318）。
- `STRATA_XING4_CACHE_PROFILE=1`：每次 lookup `++freq`（F:805），`reprofile()`（F:1457-1498）按 `profile_interval`（默认 4096，定义 F:322，env 可覆盖 F:2467）或每请求开始（`begin_request` F:1500 强制）重选 pinned 集（<2048 次查询不钉）。
- 48 槽/层（常驻档）每槽 ≈5.6 MiB；57 槽是 16 GiB 卡上限（58 槽 KV 未建即 OOM，50TOKS 报告 §1.1）。

## 3. Serve 主循环与 prefill/decode 分流

引擎进程单请求串行：stdin 读线程 → `deque lines` + condvar（R:536-595），主循环每次取一行执行 `generate`（R:602-642）。

```
generate (R:225-508)
  ├─ 前缀复用：LCP = min(len-1, history, reserve-1) (R:225-229)；cache.len=reused 截断 KV；
  │    收尾以 cache.len 回写 session.history (R:503-508)（最后被采 token 常未回喂）
  ├─ spec 条件：greedy 采样 && reused==0 && 非 hold (R:262) —— 复用前缀的请求自动丧失 MTP
  ├─ prefill：按 chunk 循环 (R:300-348)，n=min(chunk, len-at) (R:308)；
  │    引擎默认 chunk=512 (R:678-680)，setup.py 组装恒传 256 (setup.py:11744-11747)
  └─ decode：每步单 token forward({id}) (R:401-405)；STOP 检查点 R:382/400/452
```

forward 内部再选 expert 路径（F:1716/1852-1857/2005-2033）：

| 条件 | 路径 |
|---|---|
| `nt==1 && cache`（decode） | cache 槽路径 `dec_pool`；若该层 64 专家全 pinned 且驻留（`global_slot_lut_ready` F:483-490）→ device LUT `slot_ids_from_lut`（M:225-228），零回读可 graph 捕获 |
| `nt*top_k > cache_capacity`（大 chunk prefill） | full-path：64 槽恒等 arena 全量 staging（F:2030 起） |
| 其余（小 chunk/verify 窗） | cache 槽路径 + staging 回调 |

长 prompt 可借 global pool 的 VRAM 提大 chunk（`STRATA_XING4_LONG_PREFILL`，F:1088-1107，借/还时 `cudaDeviceSynchronize` 一次性同步 F:1347/1423，≤8192，F:1322-1398）。

## 4. 每层前向（L=layer_gpu.cu）

**Attention 半**（L:392-466）：

```
hc_pre_streams (L:392)                      # 超连接 RMS + Q8 量化 + gates + Sinkhorn(4流,warp版) + reduce
own::rms_norm_weighted_wide (L:395)
own::quantize_act (L:403)                   # 激活 Q8_0（mmvq 用）
mla_project (L:406 → MLA:420-423, F16→F32)  # gather_slice→rms→rope 三连
mla_absorb (L:418 → MLA:503-585)            # q_nope(128)×W_kb[128×512] 吸收
kv_cache_append_rows (L:432-438)            # latent q8_0 量化 + k_pe F16 同一 launch (K:144-186)
mla_prefill_attention (L:442)               # unabsorbed 张量核（STRATA_XING4_MLA_PRE，默认关）
  或 mla_attention (L:452)                  # absorbed：decode=MMA(若开)/标量 split-KV；prefill=absorbed-MMA
quantize_act + mat_apply (L:459-461)        # o 投影
hc_post_streams (L:466)                     # post=2σ 门 + comb·residual 折叠，写回 4×hidden 流
```

**FFN 半**（L:519-546；dense 块走 `dense_mlp` L:528）：

```
hc_pre_streams → rms_norm (L:519-522)
standard_moe (M:237-614)：
  quantize_act + dup_act_rows (M:152-161,286-294)     # 激活复制 top_k 份
  router = mat_f32 或 mmvq + router_sigmoid (M:295-298; own/router.cu:29-84)
    # sigmoid+bias → k 轮 warp butterfly top-k → 权重 sum 归一 + 2^-14 下限 + scale
  槽映射：LUT（零回读）或 ids D2H 回读 + staging 回调（M:340-360）
  shared 专家常驻 GPU：mmvq_pair → swiglu → mmvq (M:363-410)
  routed：mmvq_grouped_pair(gate+up 一次 launch) (M:554-556)
          → swiglu_quantize_act → mmvq_grouped(down) (M:560-561)
          → moe_combine_multi(top_k 加权+shared) (M:573)
  MMQ 变体（STRATA_XING4_MOE_MMQ，常驻开）：按专家排序后每专家一次 prompt GEMM (M:536-550)
hc_post_streams (L:546)
```

**尾层输出**（F:2153）：`output_head_mean` = mean_streams_k → rms_norm → quantize_act → mmvq，**logits 全在 GPU**（H:46-77）。

## 5. Stream 组织与同步点

Stream：默认 **1 条主 stream**（F:2557）。`STRATA_XING4_OVERLAP=1`（常驻开）加 1 条 NonBlocking copy/aux stream + 事件组（F:2561-2569）。MTP 有独立 stream（T:403/471）。

每 token（decode，常驻配置）的 host 阻塞次数：

| 位置 | 次数 | 内容 |
|---|---|---|
| F:2156 `cudaStreamSynchronize` | 1 | 整个 forward 结束（logits 产出前必须） |
| M:340-360 回读 + M:469 `cudaEventSynchronize(ids_ready)` | **38**（每 routed 层 1 次） | router ids D2H → host 做 staging/slots 回传 → H2D 回写 ids（M:478-482） |
| F:2168 logits D2H | 1（greedy 也付，若走 host 采样） | 512 KiB；host 采样另有 ~20ms 排序 |

prefill 每 chunk：F:2156 一次 + full-path 各层 staging（与计算部分重叠）+ `end_prefill` 两次一次性同步。

overlap 模式的事件依赖（M:336-482）：router 完成记 `route_ready` → aux stream 回读 ids → `ids_ready`；host 同步等 `ids_ready` 后发起专家 H2D（aux stream）；`copies_done` → 主 stream `cudaStreamWaitEvent` 后才发 grouped matvec。shared 专家在主 stream 与拷贝并行（M:427）。

CUDA graph：attention 半与 FFN 半各自可整段回放（L:360-379、483-506），FFN 半的捕获条件 `standard_moe_graphable`（M:231-235）= 无 staging 回调或 direct_ids；总开关 `STRATA_XING4_GRAPH=1`，**默认关**（F:1077-1086），网格按预留 kv_stride 固定、活长度走 device 计数器 `d_n_kv`。

## 6. MLA attention 实现

- **Decode absorbed**：每 head `q_absorbed[512]` 与 `q_pe[64]` 装入 shared（MLA:1098-1101），同一累加器 `dot(q_abs,latent)+dot(q_pe,k_pe)`（MLA:1124-1128）；PV 累加 512 latent，W_vb 在 attention 后投影（MLA:2086-2126）。
- **吸收矩阵**：`mla_absorb`（MLA:503-585）；prompt（>kGemmT=8 token）走 batched GEMM（`STRATA_XING4_ABSORB_GEMM` 默认开，MLA:530-535），decode 每层 64 次 per-head mmvq 小 launch（MLA:578-581，由 graph 摊销）。
- **标量 split-KV**：`mla_attend_split_k`（MLA:1064-1185）连续切块，部分和 (o_s,m_s,den_s) 落 part/pmd，`mla_merge_k`（MLA:1438-1506）设备端合并。split 目标 13×SM，上限 64；按预留 stride 计数（32K 预留下短 decode 会发射若干空块，空块早退，已知取舍）。
- **MMA 张量核路径**（`STRATA_XING4_ATTN_MMA_MIN_CC≤750` 开启）：调引擎侧 `mla_latent_attn_partials`（MLA:1705）。门槛链：`mla_mma_device()`（MLA:1611-1630，STRATA_XING4_ATTN_MMA≠0 且 cc≥MIN_CC）→ `mla_mma_usable()`（MLA:1633-1643，kv_fp16 兼容 q8_0、kv_lora==512、n_rot==64、n_head%32==0）→ 引擎侧 cc≥75 且 optin smem≥50.5KB（T4 64KB 通过）。sm_75 走 Turing `m16n8k8` 两段拼（mla_latent_attn_tc.inc:44-55），`m16n8k16`/IMMA 均为 ≥800 分支，**无 sm_75 误入路径**。
- **精度模式**：`kTcFast`（Q 一平面 FP16）/`kTcSplit`（hi+lo，误差 ~1e-6 vs ~2.4e-3）；sm_75 smem 上限下自动降 1 平面（MLA:1571-1588）。
- **unabsorbed prefill**（`STRATA_XING4_MLA_PRE`，默认关）：先 `mat_apply` 展开全部可见 cache 为 per-head k_nope/v（MLA:796-825），再调 `mla_prefill_unabsorbed`（块=1 head×192 query×32 key tile），算术量约 absorbed 的 1/3；失败静默回落。
- **q8_0 KV**：写入时设备量化（K:144-186，latent q8_0 544B/行，k_pe 恒 F16）；标量路径读时反量化 F32（7+11bit 精确）；MMA 路径 Loader 在 kernel 内按 16-key tile 解到 smem FP16（每 16-head tile 重复一次，32 head = 每 key 解 2 次——引擎侧注释自标记）。

## 7. MoE 专家缓存与调度

- **命中**：`++hits`、刷新 LRU tick，返回驻留槽（M:758-762 copy_routed_experts / F:874-878 stage_global_one）。
- **未命中**：捡空槽或 LRU 受害者（跳过 verify 保护位/pinned，F:809-841），每专家 **3 条 cudaMemcpyAsync**（gate/up/down 各一，F:741-748/855-862）从 mmap 直拷槽。
- **prefill staging**：`copy_routed_experts_full`（F:625-683）按 `copied[]` bitmap distinct 去重（F:646）后整层拷进 64 槽恒等 arena；cached 变体（F:909-1027）miss 付 H2D+D2D 双份、命中纯 D2D、跨 chunk 复用。
- **层间双 buffer 预取**（`STRATA_XING4_STAGE_PREFETCH`，默认关，实测负优化，见性能分析文档 §3）。
- **expert 热度 profile**（`--expert-profile`，Xing4.0 线为 CACHE_PROFILE 内存版）：Xing4.1 侧结论「热度平」不适用于 Xing4.0——两模型路由分布独立，Xing4.0 的 CACHE_PROFILE 频次钉扎在常驻 profile 开启。

## 8. IQ4_XS decode kernel（own/）

每 32 值子块 8B header（fp16 d + 6-bit scale 拼 l_low/l_high，DM:354-361），16 packed nibble 由寄存器常量 codebook（kPack0..3）解码：

- legacy `lookup()`：mask+移位+2×`__byte_perm`+`__vcmpgeu4` ≈14 条指令/4 值（iq4_xs.cuh:24-32）；
- `lookup_fast()`（`STRATA_XING4_IQ4XS_DECODE=fast`，常驻开）：≈10 条指令/4 值（DM:443-450），与 256 项共享 LUT；
- 解码开销 ≈3.5 指令/值 vs dp4a 0.25 指令/值——瓶颈在指令吞吐而非带宽（12-20 报告结论：继续挤压收益 <5%）。

grouped matvec：`mv_kernel`（DM:438-518）MODE0，item=group，每 warp R 行（`launch_r` DM:537-554 按规模选），lane=8·sbl+sub 管一个 32 值子块。Q8_0 路径有 cur/nxt 权重双缓冲预取（DM:170-190）；**IQ4_XS 路径无双缓冲**（DM:362-364 循环内才加载 raw01/raw23）——次要遗留项。

## 9. 采样

- **Host**（sampler.cpp）：greedy+无惩罚提前返回（:87，零额外开销）；否则构建全词表候选（:89-92）+ `std::sort` 全 131,072 项（:121-128，top_k≤0 时 k=全表；注释明确 sort 与 partial_sort 产生相同全序）+ softmax/top-p（:132-164）。单核 ~20ms/token（R:283-286 注释自认）。
- **Device**（gpu_sampler.cu，`STRATA_XING4_GPU_SAMPLE=1`，默认关）：私有 stream 五段式 prepare_k（含 O(n·h) 惩罚线性扫）→ CUB DeviceRadixSort 全词表（:188-195）→ exp_k+InclusiveSum → cutoff_k 二分 top-p → draw_k splitmix64+bisect；每 token 一次 4B D2H + streamSync（:172-173）。
- 两者同 seed/order 位级一致已验证 24/24 token（PR 草稿验证节）。

## 10. MTP（--spec N）

draft 块全 GPU 常驻（T:449-457，own 单块 64 专家一次性上载）。主循环（R:414-493）：修复被接受 draft 的 KV → D 次 `mtp_forward` 逐 token 采 draft（每步 streamSync + mlogits D2H，T:295-300）→ trunk 一次 forward 验 D+1 窗 → host 逐行 pick 判接受。draft KV 独立 KvCache。verdict（12-21 实测）：D=1 接受率 56.8%，draft 2.4ms + verify 62.3ms，端到端 27.4 < spec0 的 29.6 tok/s，**默认 `--spec 0`**。

## 11. terminal 集成

- `xing4_dialect.py`：feed() 增量状态机，≤13 个 tag 的 `str.find` 切分（:63-79），serve 进程侧纯 Python 文本处理，与引擎 decode 异进程不互相打断。
- `xing4_family.py` + setup.py:11744-11747：组装 `["--native", 文件, "--context", 4096, "--chunk", 256]`，drafting off；不传 `--spec`（默认 0）、不传 `--expert-cache-slots`（auto）。
- 引擎协议：`READY <reserve> stop hold`（R:596）/ `T <id>` 每 token（R:633）/ `PP at total ms rate` prefill 进度（R:342-347）/ `DONE produced prompt prompt_ms gen_ms finish 0 0 reused`（R:639-640）/ mid-request STOP（读线程置 stop_req R:571-573）。

## 12. 关键数据结构速查

| 结构 | 位置 | 布局 |
|---|---|---|
| KvCache（每层） | kv_cache.hpp:17-18 | `kv_cmpr[kv_lora][max_tokens]` + `k_pe[64][max_tokens]`；q8_0 latent 544B/行；`max_tokens`=`min(--context, g.max_context)` 预留制，越界拒绝（K:266-271） |
| q_absorbed | MLA:503-585 | `[kv_lora, n_tok, n_head]` |
| hc 流 | L:392/466/519/546 | 4×hidden 残差流（~114KB/token/层/半×2） |
| expert arena | F:2418-2501 | global：slots×routed_layers 槽连续池 + slot_of_dev 镜像 |
| part/pmd | MLA:1174-1184,1909-1915 | split 部分和 `[n_head][n_tok][n_split][kv_lora]` |

---

## 13. 引用索引（本文所有 file:line 的原文件）

- `engine/src/xing4_gguf/`：forward.cu（2654 行）、run.cpp（738）、layer_gpu.cu（652）、mla_gpu.cu（2201）、moe_gpu.cu（643）、prefill_moe.cu（748）、mat.cu（631）、kv_cache.cu（277）、ihc.cu（332）、mtp.cu（498）、sampler.cpp（167）、gpu_sampler.cu（224）、head.cu（70）/head_gpu.cu（79）、own/decode_mv.cu、own/router.cu、own/iq4_xs.cuh
- `engine/include/strata/xing4_gguf/`：expert_cache.hpp、kv_cache.hpp、mat.hpp、geometry.hpp 等 24 项
- `engine/src/kernels/cuda/`：mla_latent_attn.cu、mla_latent_attn_tc.inc、mla_prefill_unabsorbed.cu（引擎共享内核）
- `terminal/`：strata_control/xing4_family.py、serve/xing4_dialect.py、setup.py
- 历史报告：docs/XING4_IQ4XS_BENCH_2026-12-19.md、XING4_SM75_TENSOR_CORE_2026-12-20.md、XING4_PREFILL_TTFT_2026-12-20.md、XING4_IQ4XS_DECODE_BENCH_2026-12-20.md、XING4_50TOKS_CEILING_2026-12-21.md、XING4_MTP_SCRATCH_REGRESSION_2026-12-21.md、XING4_CONTEXT_BENCH_2026-12-19.md
