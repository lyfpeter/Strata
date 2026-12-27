# Xing4.1（v32）启用 chunked prefill：实现方案

- 日期：2026-12-26
- 分支：`Xing4.1`
- 状态：**已实现并通过 CUDA 编译；T4 GPU 验证未通过**（2026-12-27）。chunk 路径在 4.3K TTFT 请求上触发 CUDA illegal memory access，且中文/英文 greedy parity 与 window 不一致。详见 [`XING41_CHUNK_PREFILL_VALIDATION_2026-12-27.md`](XING41_CHUNK_PREFILL_VALIDATION_2026-12-27.md)。
- 前置：[`XING41_PORT_PLAN_2026-12-23.md`](XING41_PORT_PLAN_2026-12-23.md) §6（收尾报告）、
  [`XING41_V32_BRANCH_DESIGN_2026-12-23.md`](XING41_V32_BRANCH_DESIGN_2026-12-23.md) §3

## 0. 结论（TL;DR）

1. **默认（未设 `DS4_V32_CHUNK`）v32 仍被一行代码强制关掉 chunk 路径**：
   `engine/src/dsv41/ds4_model.cu:3186` `if (g.variant == 1 && !v32_chunk) chunk = 0;`。
   结果长 prompt 只能走 16-token 的 window 路径，TTFT「分钟级」；打开开关后走 chunk。
2. chunk 路径（`layer_chunk`，`ds4_model.cu:12285` 起）**已有大半 v32 管道**：`hc_plain`
   （`:12329`）、单 `o_proj`（`:12540`）、BF16 全量 KV 行宽（`ckv_rb()`，`:4219`）、indexer
   score/topk（`:12480` 起）。
3. **缺的正好是四处 v32 专用分叉**（已按 §0.1 补齐），全部集中在 `layer_chunk` 一个函数内：
   - KV 行的 `kv_norm` 分裂（latent 512 归一 + rope 尾不归一）；
   - indexer key 必须由层输入 `x` 生成（当前用 latent）；
   - attention 出口走 `v32` 分支（无 window 行、单级 top-2048、BF16 全量 KV、`v32_output`）；
   - 一个按 query 的 per-head latent 暂存（slab × HQ）。
4. 改动已放在 `DS4_V32_CHUNK` 开关后面，**默认关闭**；未设开关时默认路径字节不变，开关打开时
   才把 `chunk` 留正。
5. 正确性（window 与 chunk 的 greedy 对齐）**必须上 GPU 实测**——两条路径舍入不同，静态阅读
   不能作为通过证据。这一步要再独占一次 T4（停 x41，恢复时约 20 分钟冷加载）。

## 0.1 实现状态（2026-12-26）

- 全部改动落在 `engine/src/dsv41/ds4_model.cu`（12 处），默认路径不变：只有 `DS4_V32_CHUNK=1`
  才把 v32 的 `chunk` 留正；`g.variant == 1` 的每个新分支都在原 V4.1 代码之外。
- 编译：容器 `strata-dev`，`/tmp/xing4-cuda-build`，`ninja strata-dsv41` → **exit 0**，
  产出 `/tmp/xing4-cuda-build/strata-dsv41`；`--help` 可正常启动。唯一的告警是既有的
  `env_tri declared but never referenced`（`ds4_model.cu:109`，非本次改动）。
- **未做**：GPU 数值对齐、TTFT A/B、显存/温度；未构建 HIP/SYCL 后端（本次只动 CUDA 构建的
  `ds4_model.cu`）。按 Strata 贡献规则，这些未跑项要在 PR 里明说，PR 保持 Draft。
- 具体分叉（行号为实现后的位置）：
  1. `:3188` 开关 `DS4_V32_CHUNK`；
  2. `Chunk::lat_head`（`:822`）+ `lay_chunk` 分配（`:4370`）+ slab 增长记账（`:4495`，
     v32 每行多 4×HQ 字节）；
  3. `kv_only` 下 v32 仍计算 `wkv`（`:12341`）；
  4. KV 的 `finish` 拆成 latent 512 归一 + rope 尾不归一（`:12367`）；
  5. v32 `kv_only` 自己的 KV finish（`:12388`）；
  6. 全量 KV 缓存按 BF16 行整段拷贝（`:12416`），跳过 compressor/latent 打包写（`:12527`）；
  7. indexer key 改由 `x` 生成（`:12454`）；
  8. q 路径 `wq_b → finish(192) → v32_absorb`（`:12559`）；
  9. attention 出口 `kKvBf16 + scale pow(192,-.5)*ms² + v32_output`（`:12588`）。

## 1. 为什么 window 慢、chunk 快

- window 路径一次只走 `kWin = 16` 个 token（`ds4_kernels.cuh:18`）；长 prompt 是几百上千个
  window，每个 window 重新 stage 它用到的专家。
- chunk 路径一次走 `chunk` 个 token（默认按显存占用规则选 1024/2048/4096），每 chunk 只 stage
  一次专家，稠密投影按 slab 走 GEMM。收尾报告 §6.4 的「分钟级」就是 window 路径。
- 因此把 v32 接进 chunk 路径是 prefill 的最大单点收益。

## 2. 改动清单（全部在 `engine/src/dsv41/ds4_model.cu`，除注明外）

### 2.1 开关（`:3186`）

现在：
```cpp
if (g.variant == 1) chunk = 0;   // (v32) the chunk path keeps V4.1's attention; prompts run in windows
```
改成仅在未显式打开时关闭：
```cpp
static const bool v32_chunk = std::getenv("DS4_V32_CHUNK") != nullptr &&
                              std::atoi(std::getenv("DS4_V32_CHUNK")) != 0;
if (g.variant == 1 && !v32_chunk) chunk = 0;
```
`DS4_CHUNK=N` / `--prefill-chunk N` 仍是显式覆盖手段。默认（无 `DS4_V32_CHUNK`）行为完全不变。

### 2.2 KV 行：`kv_norm` 分裂（`:12356-12363`）

window 路径 v32 的 KV 写入是两段（`attn_core`，`ds4_model.cu:14680-14700`）：
latent（`HD-rd`）按 `kv_norm` 归一、rope 尾（`rd`）不归一、只旋转，都以 BF16 写到
`dst = ext + ...`。chunk 路径当前只有一次 `finish(c.kvr, T, HD, HD, fk)`，对 v32 会把 rope
尾也归一（错）。改动：`if (g.variant == 1)` 时按 window 路径拆成两次 `finish`（`fl.rd=0` 写
latent 段；`ft.w=nullptr` 写 rope 尾到 `dst + (HD-rd)`），与 `attn_core` 完全同构。

### 2.3 KV 写入全量缓存（`:12381-12403` 的 `R==1` 分支）

当前 `R==1` 分支 `finish(c.ckr,...)` 后 `latent = c.ckr`。但 `c.ckr` 只在
`g.variant != 1` 时有 compressor 写入（`:12339-12341`），**v32 的 `c.ckr` 没有有效值**。
改动：v32 走 window 路径的做法——2.2 已把归一后的行写进 `c.ext`（`g.win == 0`，行从
`c.ext[0]` 起），随后按行把 `c.ext[0..T)` 拷到 `srcs[l.src].ckv[l.dev]` 的
`p0 * ckv_rb()` 处（`ckv_rb()` 对 v32 已是 BF16 行宽，`:4219`）。`Finish.quant` 用 0（BF16）。
不要复用 V4.1 的 `compress_win` / `c.ckr`。

### 2.4 indexer key 改由层输入 `x` 生成（`:12416-12420`）

当前用 `latent`（HD）乘 `l.i_wk`。v32 的 `wk` 是 `hidden(4096) -> 128`，window 路径就是用
`d.x`（`attn_core:14753`）。改动：`g.variant == 1` 时用已存在的 `c.x16`（`:12340` 已生成），
`gemm(d, c, l.i_wk, c.x16, D, ng, c.ikr, g.ix_hd, 0.0f, err)`，`ng = T`（ratio 1）；
`finish` 的 `pos_step = 1`、`quant = 3`（kKvFp4p）、`pdst = ks.ik + p0 * ik_rb()`。

### 2.5 attention 出口走 v32（`:12522-12541`）

window 路径的 v32 出口在 `attn_core:14900-14922`：
- `ar.win0/nwin = 0`，`ar.nsel[t] = min(ix_topk, p0+t+1)`；
- `ckv` 指向全量 BF16 缓存，`ckv_fmt = kKvBf16`，`sink = nullptr`；
- scale 为 `pow(192,-0.5) * ms^2`（`ms = yarn mscale`）；
- `sparse_attn(...)` 写 per-head latent，再 `v32_output(wkv_b, lat, NHL, na, o, HQ)`。

chunk 路径当前是 V4.1：`ar.win = g.win`、`sparse_attn(..., kKvFp4, l.sink)` 后再做 inverse 的
`finish(fo)`。改动：`g.variant == 1` 时用上面的 v32 参数、`ckv = srcs[l.src].ckv[l.dev]`、
`kKvBf16`，跳过 inverse `finish`，在 `sparse_attn` 之后调 `v32_output`。`o_proj` 的单投影分支
已存在（`:12540`）。

### 2.6 一个 per-head latent 暂存（`Chunk`，`:810` 与 `lay_chunk`）

`v32_output` 需要一块 `[na][HQ]` 的 float 暂存（`sparse_attn` 的输出），当前 `Chunk` 没有。
候选：新增 `float* lat_head`，由 `lay_chunk` 在 `g.variant == 1` 时按 `A * HQ` 分配（slab
宽度，不是整 chunk）。`c.q` 在 `sparse_attn` 返回后已经死掉，理论上可原地复用，但
`sparse_attn` 是否在同一次调用中「边读 q 边写输出」需要确认；**不改默认布局，只在 v32 分支
分配/复用**。

### 2.7 需要复核、但不改的假设

- v32 的 `g.win == 0`、`l.ratio == 1`：由加载线 `attn_variant=v32` 的几何填充保证
  （分支设计 §3）。`c.ext` 分配为 `(win + Z) * HD`（`:4375`），win 0 即 Z 行，够写一个 chunk。
- 全量 KV / index key 容量：`Src::cap = max_context + 1`（`:3324`），`ckv_rb()`/`ik_rb()` 对
  v32 是 BF16/FP4p 行宽，`p0 + T <= max_context`，够用。
- v32 `uses_cand == false`、`cand_topk == 0`：indexer 走单级 `topk` 分支（`:12480` 起）。
- `chunk_dims`（`:4434`）不依赖 `g.win`/ratio，v32 下 `A`/`AI`/`HQ` 正常。

## 3. 风险

1. **数值**：两条路径的归约顺序/舍入不同。greedy 也可能在 router 附近分歧，这属正常；但必须确认
   chunk 路径本身与 window 路径语义一致（latent 归一、indexer key source、top-k 集合）。
2. **`lat_head` 别名**：若复用 `c.q`，要确认 `sparse_attn` 对同一 query 行是「先读 q 后写输出」。
   不确定就用独立缓冲（代价是 slab × HQ × 4 字节的显存）。
3. **显存**：v32 chunk 的 `c.ext`（BF16 全量行）+ `lat_head` + 已有 chunk 缓冲，在 15 GiB T4 上
   与专家池争抢。首版用较小的 `chunk`（如 1024）验证，再往上调。
4. **前缀/位一致**：`pick_path` 用长度阈值（`ds4_pick_rule.hpp`，96）决定 chunk/window，同一
   prompt 路径固定；打开 `DS4_V32_CHUNK` 会改变某长度以上 prompt 的路径，从而改变 bits——这是
   预期，不是 bug，但要在文档/发布说明写明。

## 3.1 验证结果（2026-12-27）

GPU 验证未通过，`DS4_V32_CHUNK=1` 不应启用：

- window 路径正常：4.3K / 16K TTFT 为 863.10 s / 3039.00 s；greedy 三次可重复。
- chunk 路径：中文/英文 parity 首个差异分别在字符 9 / 41；计数 prompt 一致。
- chunk 4.3K TTFT 在首 token 前触发 `cudaEventSynchronize(c.filled[half])` illegal memory access；
  chunk TTFT 与 16K 未取得有效数据。
- 追加的 compute-sanitizer 复现（`application-only`）在 1662.79 s 得到 `unspecified launch failure`，
  主机 `Xid 43`；但未输出带 kernel/行号的 memcheck 报告，不能把这次运行当作精确根因。
- 2026-12-27 的 `CUDA_LAUNCH_BLOCKING=1 + DS4_LAUNCH_CHECK=1` 复现（8,000 字节 / 1,602-token
  prompt）把首个报错 launch 收敛到 prompt-expert 的 set 内核：TC 默认时是 `ds4_iq.cu:1474`
  `set_tc_kernel`，`STRATA_DS4_NO_TC=1` 时是 `ds4_iq.cu:1483` `set_kernel`，两者 grid 都是
  `63,64,1`。同一 grid 形状 + 关掉 TC 仍然崩，说明问题不在 tensor-core 代码；grid 推断为
  `set_down`（`n_embd=4096`），且 `max_rows≈4K` 与同 run 的 `T=801` 不一致，候选根因是
  `h16`/`y` 按 token 行（`Z`）分配、而 set 内核按 item 行（token×picks）索引。该候选尚未用
  bounds/容量的 dump 验证。
- 完整证据、命令与未测项见 [`XING41_CHUNK_PREFILL_VALIDATION_2026-12-27.md`](XING41_CHUNK_PREFILL_VALIDATION_2026-12-27.md)。

## 4. 验证计划

1. **编译**（不需要空闲 GPU）：容器 `/tmp/xing4-cuda-build`，`ninja strata-dsv41`。
   **结果：2026-12-26 通过（exit 0）**，见 §0。
2. **GPU 数值对齐**（需要独占 T4，停 x41）：同一固定短 prompt，`DS4_V32_CHUNK=1 DS4_CHUNK=512`
   与 `DS4_V32_CHUNK=0`（window）在 greedy、`temperature=0` 下逐 token 对照；至少 3 条不同
   prompt（中文/英文/计数）。
3. **TTFT A/B**：4.3K 与 16K fresh prompt，chunk vs window，各多轮取中位数；同时记 decode 与
   显存/温度。
4. **回归**：V4.1（deepseek41 GGUF）路径不受影响（`ctest -R ds4` 或既有 `serve.test_dsv41_1214`）。
5. **收尾**：恢复 x41（原 profile/命令），`/health loaded:true` 才算恢复。

## 5. 工作量

- 实际：`ds4_model.cu` 单文件 **+103 / −33 行**（12 处）；比预估小，因为 chunk 路径大半 v32 管道已存在。
- 验证：一次编译 + 一次独占 GPU 的数值/TTFT 会话（含 x41 停/起，恢复约 20 分钟冷加载）。
- 按 Strata 的贡献规则，这属于需要先定范围的大特性；未经 GPU 实测前，PR 应保持 Draft 并写明未跑项。

## 6. 未做的事

- 本文所有结论来自读码（静态分析），**没有**在 GPU 上跑过 v32 chunk 路径。
- 未测显存占用、TTFT、decode、greedy 对齐；这些都要等上面第 4 节的窗口。
