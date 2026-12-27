# Xing4.1 v32 chunked prefill：T4 GPU 验证记录

- 日期：2026-12-27
- 分支：`Xing4.1`
- 代码基线：`0e705184bb988c35e42b0b51da4bac473d95e473` + 未提交的 `engine/src/dsv41/ds4_model.cu`
  v32 chunk 改动（+103 / −33）。测试期间 `Xing4.1` 上又落了 4 个与本任务无关的 `tools/rsi/*` 提交
  （`166337837` 04:44Z、`7ed2e11a9` 04:56Z、`830222f35` 06:05Z、`46854e9c4` 07:45Z）；当前 HEAD 为
  `46854e9c44329494e7a25f8f2a520c25ffca0783`，它们不改 `engine/`，测试二进制仍来自上述基线 + v32 改动。
- 测试二进制：`/tmp/xing4-cuda-build/strata-dsv41`
  - SHA-256：`c6b6d68dd8941652882d3a3492b47fe8927d40c633609262183cf17b8af68cb9`
- 部署中的 x41 二进制：`/data/xing4/bin/strata-dsv41-x41`
  - SHA-256：`13313a6159cae0a46c178e8cf10ec4010399a517a6ef4593cc1b6c3a26b736fe`
- 硬件：Tesla T4，15360 MiB，sm_75
- 模型：`/data/xing41/x41-preview-iq4xs-q6k-dense.gguf`
- 容器：`strata-dev`

## 结论

**`DS4_V32_CHUNK=1` 目前不可启用。**

1. window 对照路径可正常加载、greedy 输出可重复，4.3K / 16K TTFT 分别为
   **863.10 s / 3039.00 s**。
2. chunk 路径在 130 / 128 / 119-token 的 parity 请求上可以完成，但中文与英文的 greedy 输出和
   window 路径不一致；只有计数 prompt 完全一致。
3. chunk 路径在第一次 4,236-token TTFT 压力请求中触发 CUDA illegal memory access：
   `cudaEventSynchronize(c.filled[half]): an illegal memory access was encountered`，在首 token 前失败，
   引擎被服务层自动重启。因此 chunk 的 4.3K / 16K TTFT 没有有效数字。追加的 launch-blocking 复现把首个
   报错 launch 收敛到 prompt-expert 的 `set_down`（grid `63,64,1`），见下文「追加复现」。
4. 默认 `DS4_V32_CHUNK` 未设置或 `=0` 的 window 路径在本轮正常完成；默认路径没有被本次测试破坏的迹象。
5. 本任务只做运行时验证，**没有修改代码，也没有 commit / push**。

## 为什么用 `--no-expert-cache` 跑正式对照

第一轮按较接近部署的配置跑时，同一 prompt、`temperature=0`、`top_k=1`、`STRATA_DS4_REUSE=0` 的
重复请求仍然输出不同文本，而且窗口路径运行中 CPU lane 的占比持续变化（93% → 81%），说明动态
expert cache 迁移会改变数值路径。为避免把缓存迁移误判成 greedy 采样问题，正式对照两轮统一加：

- `--profile-readonly`：不把本轮路由计数写回 `x41-hot-experts.bin`；
- `--no-expert-cache`：VRAM/CPU expert 放置在本轮内固定，不再迁移；
- `--suffix-lookahead off`：排除 decode suffix 的干扰；
- `STRATA_DS4_REUSE=0`：每个请求都完整读 prompt，不复用上一请求状态；
- `DS4_SETTLE_MS=0`：不做 prompt 后的 expert cache settle。

这些设置在两轮完全相同。它们用于数值对照，不代表部署性能配置。

确认效果：在正式对照中，同一 130-token prompt 连续 3 次在 window 轮完全一致，在 chunk 轮也完全
一致。说明在此隔离配置下 greedy 已可重复。

## 加载与健康

| 轮次 | 加载成功 | 加载耗时 | `/health loaded:true` | CUDA/NaN |
|---|---:|---:|---:|---:|
| window (`DS4_V32_CHUNK=0`) | 是 | 1186 s | 是 | 无 |
| chunk (`DS4_V32_CHUNK=1`, `DS4_CHUNK=1024`) | 是 | 1179 s | 是 | 4.3K TTFT 时 illegal memory access |

chunk 日志确认实际路径：

```text
ds4: prompt path: the chunked pass from 96 tokens, windows of 16 below
ds4: ... prompts in chunks of 1024
```

两轮启动时 VRAM expert 数不同：window 为 257 / 10752，chunk 为 266 / 10752。两者读的是同一份
只读 profile，但 chunk 路径的显存预算不同，自动放置数量因此不同。这一点会影响严格 parity，见下文。

## Greedy 数值对照

请求参数：`temperature=0`、`top_k=1`、`max_tokens=32`、`enable_thinking=false`、无 prompt 复用。
两轮使用同一段文本；实际传入时 shell `$(cat file)` 去掉了文件末尾换行，因此两轮一致。

| prompt | 实际 tokens | window sha256（前 12） | chunk sha256（前 12） | 逐字一致 |
|---|---:|---|---|---:|
| 中文总结 | 130 | `cd9376728c17` | `9dcd866d55c1` | 否 |
| 英文 cache 设计 | 128 | `403be8f52752` | `bb6ffcbed414` | 否 |
| 1..40 计数 | 119 | `cd5cb9fb5ac3` | `cd5cb9fb5ac3` | 是 |

中文首个差异在字符 9：

```text
window: 这段总结整体准确，但有几处值得进一步精确化或补充：
chunk : 这段总结整体准确，下面只补充和修正几点工程上更重要的细节：
```

英文首个差异在字符 41：

```text
window: You've laid out the core tensions in caching design quite well. Let me build on each point...
chunk : You've laid out the core tensions in cache design quite well. Let me unpack each...
```

计数 prompt 两边都是：

```text
1
2
...
16
```

### 如何解读 parity 结果

这是**确定性的路径差异**，不是采样随机：同一路径内三次输出完全相同，chunk 与 window 的首个差异位置
也稳定。差异可能来自两类因素，本次还没有把两者分离：

1. **两条 prefill 路径本身的数值差异**：window 一次 16 token，chunk 一次 1024 token，KV/indexer 的
   归约顺序、BF16 舍入和 top-k 集合可能不同；
2. **初始 expert 放置不同**：window 257 个 VRAM experts，chunk 266 个，CPU/GPU 两边的数值路径不完全
   相同。计数 prompt 能逐字一致，说明不是所有 prompt 都跨越这个差异。

因此，当前结果能证明“chunk 路径没有达到本任务要求的逐字 parity”，但还**不能单独归因**为 v32
chunk 实现的语义错误。要严格归因，下一轮应两轮都加 `--vram-experts 0`，让所有 routed experts 走同一
CPU lane，再做 parity；或用 tensor/logit dump 对齐到第一个分歧层。该试验未在本任务执行。

## TTFT

window 轮（每长度 1 次，fresh prompt，prompt 复用关闭）：

| 长度 | `usage.prompt_tokens` | TTFT | 总时延 |
|---|---:|---:|---:|
| 4.3K | 4236 | 863.10 s | 867.19 s |
| 16K | 15644 | 3039.00 s | 3043.04 s |

chunk 轮（应测每长度 3 次）：

- 4.3K 第 1 次：请求在 23.15 s 时以空输出失败，未产生首 token；日志显示 CUDA illegal memory access。
- 4.3K 第 2/3 次与 16K 未继续执行：按任务约束，发现代码缺陷后停手，避免继续污染环境。
- 因此 chunk TTFT、加速比、显存/温度均**没有有效数据**，不能给出 A/B 结论。

## 崩溃现场

关键日志：

```text
ds4: fatal GPU error (cudaEventSynchronize(c.filled[half]): an illegal memory access was encountered):
     the GPU context cannot be used again, so the engine ends and the server starts it again
[strata] native ERR fatal GPU error: cudaEventSynchronize(c.filled[half]):
         an illegal memory access was encountered
```

发生位置：

- `engine/src/dsv41/ds4_model.cu:4976`，`copy_ahead()` 等待 staging ring 上一批 copy out：
  `cudaEventSynchronize(c.filled[half])`
- 对应消费者等待在 `engine/src/dsv41/ds4_model.cu:12809`：
  `cudaStreamWaitEvent(s, c.filled[half], 0)`

这说明错误在 `copy_ahead` 的同步点被报告；CUDA 的 illegal access 也可能由更早的异步 kernel / copy
越界触发，直到此处同步才暴露。当前没有做 `compute-sanitizer`，不能仅凭这个调用点断言根因就在 ring
event 本身。

与本次 v32 改动最相关的待查区域：

- `engine/src/dsv41/ds4_model.cu:12591` 起的 v32 `sparse_attn(..., c.lat_head, ..., kKvBf16, ...)`；
- `engine/src/dsv41/ds4_model.cu:12596` 的 `v32_output(..., c.lat_head, NHL, na, c.o, HQ, s)`；
- `engine/src/dsv41/ds4_model.cu:12363` 起的 v32 KV 分段 `finish` 与 BF16 全量 KV 写入；
- `engine/src/dsv41/ds4_model.cu:4367` 的 `lat_head` 分配与 slab 增长记账。

这些都是下一轮定位的候选，不是已确认根因。

### 追加复现：compute-sanitizer（未给出精确行号）

2026-12-27 04:31–05:24 UTC，使用同一 chunk profile 在容器内通过
`compute-sanitizer --tool memcheck --target-processes application-only` 复现（wrapper 与 profile 见
任务证据目录）。结果如下：

- warmup（12 prompt tokens，4 max tokens）在 memcheck 下耗时 `123.13 s`，输出 `WARM`；
- 4,236-token 请求在 `1662.79 s` 时以空输出失败，服务日志显示
  `cudaEventSynchronize(c.filled[half]): unspecified launch failure`；
- 主机内核日志同时出现 `NVRAM: Xid (PCI:0000:e2:00): 43, name=strata-dsv41`；
- **没有**输出 `Invalid __global__ read/write` 等带 kernel/行号的 memcheck 报告，因此这次运行不能作为
  精确越界点的证据，也不能据此断言根因。

这次 wrapper 使用了 `--target-processes application-only`；后续若要让 sanitizer 跟踪
`TreeLauncherSubreaper` 下的实际目标进程，应改用 `--target-processes all`（或默认值），并尽量在
构建中保留 line info。该限制已写入本记录，避免把“没有 sanitizer 报告”误读为“内存检查通过”。

本次复现的原始文件：

- `research/sanitizer-2026-12-27/engine-sanitizer.log`
- `research/sanitizer-2026-12-27/service-sanitizer.stdout.log`
- `research/sanitizer-2026-12-27/sanitizer-requests.jsonl`
- `research/sanitizer-2026-12-27/host-xid.txt`
- `research/sanitizer-2026-12-27/profile.json` / `run-strata-sanitizer.sh`

### 追加复现：CUDA_LAUNCH_BLOCKING 定位到 prompt-expert 的 set 内核

sanitizer 没有给出 kernel 行号后，2026-12-27 06:03–07:36 UTC 用同一 chunk profile 停 x41，做了
三次最小复现。固定输入：`ttft_4k.txt` 的前 8,000 字节，sha256
`23bab069c524b0765d27e3a5d52d4909f062e28e3bde28cb2c4c13dc19d1d7fa`，实际 **1,602 tokens**；
请求 `temperature=0`、`top_k=1`、`max_tokens=4`、`enable_thinking=false`。

| # | 关键 env | 加载耗时 | 失败耗时 | 首个报错 launch |
|---|---|---:|---:|---|
| 1 | `DS4_LAUNCH_CHECK=1 CUDA_LAUNCH_BLOCKING=1`（TC 默认） | 1185.6 s | 34.46 s | `ds4_iq.cu:1474` `set_tc_kernel`，grid `63,64,1`，block `256,1,1` |
| 2 | `STRATA_DS4_NO_TC=1` | 1182.5 s | 24.56 s | 无 launch 行号；`cudaEventSynchronize(c.filled[half])` |
| 3 | `STRATA_DS4_NO_TC=1 CUDA_LAUNCH_BLOCKING=1` | 1190 s | 36.32 s | `ds4_iq.cu:1483` `set_kernel`（F32），grid `63,64,1`，block `256,1,1` |

三次共同的请求参数与数值隔离设置：

```bash
DS4_V32_CHUNK=1 DS4_CHUNK=1024 STRATA_DS4_REUSE=0 DS4_SETTLE_MS=0 \
  /venv/bin/python3 /tmp/v32check-r2.py --port 8097 \
  --prompt-file /tmp/v32prompts/ttft_launchcheck.txt \
  --label <label> --max-tokens 4 --timeout 900 --mode json --top-k 1
```

第 1、3 次在首个 launch 报错之后，下一行都紧跟 `ds4_kernels.cu:2426` 的 `moe_combine_kernel`
（grid `16,801,1`）。第 3 次的最终致命错误是 `cudaEventRecord(c.freed[half], s)`；第 1 次是
`cudaEventSynchronize(c.filled[half])`。同一请求、同一 profile 下，**TC 路径和 F32 路径的第一个报错
launch 是同一个 grid 形状**，说明故障不在 `set_tc_kernel` 的 tensor-core 代码本身。

### 这次定位到什么

1. 两个首个报错 launch 的 grid 都是 `x=63, y=64, z=1`：
   - `BN=64`，`y=64` ⇒ `n_embd=4096`（模型元数据 `embedding_length=4096`），所以这是
     **专家 down 投影的 set**（`set_down`）；`set_gate_up` 的 `n_ff=2048` 会得到 `y=32`。
   - `z=1` ⇒ 该次 launch 只覆盖 1 个专家。
   - `x=63` ⇒ `max_rows ∈ [3969, 4032]`（`grid.x = ceil(max_rows/64)`）。
2. 同一次请求里，紧随其后的 `moe_combine` grid 是 `(D/256, T) = (16, 801)` ⇒ 该次 run 的
   `T=801`（1,602 tokens 按 `DS4_CHUNK=1024` 切成 2 个 801 行的 pass）。
3. 于是出现一个关键不一致：**token 行只有 801，而 set 内核的 `max_rows` 接近 4,000**。
   `run_set()` 里 `max_rows = max_i (b[i+1]-b[i])` 统计的是 **item 行（token × 每 token 的
   picks）**，而 `c.h16` 的容量是 `(Z + 16) * FF`、`c.y` 的容量是 `Z * D`，这里的 `Z` 是
   **token 行数**（chunk 行 / 借用的 `per`）。正常路由下每个专家的 item 行不超过 token 数，所以
   平时不越界；一旦某个专家收集到超过 `Z` 个 item（重复 pick 或路由异常集中），
   `set_gate_up` 写 `h16` 会先溢出到相邻的 `c.y`（同一 slab，不一定报错），随后 `set_down` 写
   `c.y` 就会越过 slab 末尾，触发 illegal memory access。本次现象与此吻合：**gate_up 没有报错，
   第一个报错的是 set_down**。
   数值上也对得上：`grid.x=63` 与 `ceil(801×5/64)=63` 完全一致（每 token 5 个 picks），暗示该层
   4,005 个 picks 全部落到同一个专家（或路由 idx 全为 0）；`h16` 的溢出量
   `(4005−801)×2048×2 = 13,123,584 B` 恰好等于 `y` 的容量 `801×4096×4 = 13,123,584 B`，所以
   gate_up 的越界写正好落在 y 内、不报错，而 down 再写 4,005 行就冲出 slab。**为什么路由会塌缩到
   单专家（v32 chunk 下 router 输入是否 NaN/未初始化）是下一步要查的另一个问题**；它和 h16/y 容量
   不足是两个独立的缺陷候选。
4. 这是一个**待验证的根因候选**，不是已确认结论。要确认必须在下一次复现里打印失败层的
   `T`、`c.C`、各专家 `b[i+1]-b[i]` 的分布，以及 `c.h16`/`c.y` 的实际容量；本任务按约束只做
   运行时验证，没有改代码。

限制：`CUDA_LAUNCH_BLOCKING=1` 只能说明"这是第一个报错的 launch"，不能证明"这是第一个写坏的
kernel"——更早的异步 copy 或其它 stream 上的错误仍可能先发生。第 2 次没有 launch 行号、只在
`cudaEventSynchronize(c.filled[half])` 暴露，也说明同步点报错不等于根因位置。

原始文件已回传到 lyfclaw 任务：

- `research/launchcheck-2026-12-27/`（第 1 次）
- `research/notc-2026-12-27/`（第 2 次）
- `research/notc-block-2026-12-27/`（第 3 次）

## 复现配置

临时 profile（容器 `/tmp`，不进入仓库）：

- `/tmp/x41-v32-window-r3.json`
  - args：原 profile args + `--profile-readonly --suffix-lookahead off --no-expert-cache`
  - env：`DS4_V32_CHUNK=0 STRATA_DS4_REUSE=0 DS4_SETTLE_MS=0`
- `/tmp/x41-v32-chunk-r3.json`
  - 同上，env：`DS4_V32_CHUNK=1 DS4_CHUNK=1024 STRATA_DS4_REUSE=0 DS4_SETTLE_MS=0`

启动命令：

```bash
cd /work/Strata
/venv/bin/python3 ./terminal/strata.py serve \
  --profile /tmp/x41-v32-chunk-r3.json --port 8097 --output jsonl
```

日志与原始结果：

- `/tmp/strata-x41-v32-window-r3.log`
- `/tmp/strata-x41-v32-window-r3.stdout.log`
- `/tmp/strata-x41-v32-chunk-r3.log`
- `/tmp/strata-x41-v32-chunk-r3.stdout.log`
- `/tmp/v32chunk-results-r3/`

原始 JSONL 与日志副本已回传到 lyfclaw 任务：
`.trellis/tasks/12-27-strata-xing41-v32-chunk-gpu/research/`。

## x41 恢复

恢复命令：

```bash
docker exec strata-dev bash -lc 'cd /work/Strata && setsid nohup /venv/bin/python3 ./terminal/strata.py serve \
  --profile terminal/strata-x41-preview-iq4xs-q6k.json --host 0.0.0.0 --port 8196 --output jsonl \
  >> /tmp/strata-x41-svc8196.log 2>&1 < /dev/null &'
```

恢复记录：见本文末尾“恢复结果”。

## 未测项

- chunk 4.3K / 16K TTFT（4.3K 崩溃，未重试）；
- chunk vs window 的严格 parity 归因（初始 expert 放置未统一）；
- 显存峰值、温度、长时间稳定性；
- HIP / SYCL / Metal 后端；
- 部署 profile 下（expert cache 开启）的可重复 greedy 输出；
- 修复后的回归。

## 建议的下一步

1. 先验证本次定位出的候选：打印失败层的 `T`、`c.C`、各专家 item 行数（`b[i+1]-b[i]`）以及
   `c.h16`/`c.y` 的实际容量，确认 `max_rows` 是否超过按 token 行分配的 `Z`；若超过，按 item 行数
   给 `h16`/`y` 留足容量（或把 set 的 row0/max_rows 改为 token 空间），并加一个路由集中的回归用例；
2. 用 `--vram-experts 0` 或等价的固定放置做两轮 parity，排除 expert 放置差异；
3. 用 `--target-processes all` 的 `compute-sanitizer` 或小 chunk（512 / 256）复现失败，定位越界写；
4. 顺带检查 v32 chunk 的 `lat_head`、BF16 KV 行、indexer key 和 `c.ext` 边界（本条目前没有证据指向它们）；
5. 修复并重新编译后，重新跑本记录的全部 gate；
6. 在完整 GPU 验证通过前，保持 PR Draft，不把 `DS4_V32_CHUNK` 设为默认。

## 恢复结果

恢复成功（2026-12-27 03:53 UTC）：

- 服务 PID `235927`，engine PID `235935`，argv 与部署 profile 一致；
- 8196 TCP connect 成功，`/health` 返回 `loaded:true`；
- 冷加载 `1177 s`；
- 短请求：prompt 8 tokens，completion 2 tokens，输出 `OK`，总时延 3.03 s；
- engine SHA-256：`13313a6159cae0a46c178e8cf10ec4010399a517a6ef4593cc1b6c3a26b736fe`。

### 二次恢复（追加 sanitizer 复现后）

追加复现结束后再次按同一命令恢复 x41（2026-12-27 05:26–05:46 UTC）：

- 启动时间：`2026-12-27T05:26:22Z`；`/health loaded:true`：`2026-12-27T05:46:19Z`；
- 冷加载耗时：`1197.449 s`；
- 服务 PID `242524`，engine PID `242533`；engine argv 与部署 profile 一致，SHA-256 仍为
  `13313a6159cae0a46c178e8cf10ec4010399a517a6ef4593cc1b6c3a26b736fe`；
- 8196 TCP connect 成功，`/health` 返回 `loaded:true`；
- 短请求：prompt 11 tokens，completion 2 tokens，输出 `OK`，总时延 `3.39 s`。

本次追加复现的原始文件已回传到
`.trellis/tasks/12-27-strata-xing41-v32-chunk-gpu/research/sanitizer-2026-12-27/`；
恢复计时与 smoke 结果在同任务 `research/x41-restore2-*.{txt,jsonl}`。

### 三次恢复（launch-blocking 三次复现后）

按同一命令在 2026-12-27 07:40–08:00 UTC 恢复 x41：

- 启动时间：`2026-12-27T07:40:40.392Z`；`/health loaded:true`：`2026-12-27T08:00:30.086Z`；
- 冷加载耗时：`1189.693 s`；
- 服务 PID `246702`，engine PID `246706`；engine argv 与部署 profile 一致，SHA-256 仍为
  `13313a6159cae0a46c178e8cf10ec4010399a517a6ef4593cc1b6c3a26b736fe`；
- 8196 TCP connect 成功，`/health` 返回 `loaded:true`；
- 短请求：prompt 9 tokens，completion 2 tokens，输出 `OK`，总时延 `3.28 s`。

证据：`research/x41-restore3-load-s.txt` / `x41-restore3-start.txt` / `x41-restore3-smoke.jsonl`。
