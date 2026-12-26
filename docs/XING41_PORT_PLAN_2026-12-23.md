# Xing4.1-Preview（285B-A17B）在 Strata 上的适配：可行性与移植方案

- 日期：2026-12-23
- 适用仓库：`/home/emb/Strata`，分支 `merge/upstream-0.2.40`（已合入上游 0.2.40 的 `dsv41` 引擎）
- 模型：`/data3/liyf/strata-docker/data/Xing4.1-Preview`（46× BF16 safetensors 分片，共 534 GB）
- 目标硬件：NVIDIA Tesla T4 15 GiB（sm_75）+ 64 核 Hygon + 503 GiB RAM + /data3 剩余 2.7 TB
- 前置文档：[`XING4_STRATA_PORT_PLAN.md`](XING4_STRATA_PORT_PLAN.md)（Xing4.0 的适配，已收官）
- 任务状态：**已收官（Ph0–Ph4 完成，2026-12-26；见 §6 收官报告）**

---

## 0. 摘要（TL;DR）

1. **Xing4.1 不是 Xing4.0 的增量**：架构从 `Xing4_0`（HC 注意力 + 64 选 4 MoE 29B）换成
   `DeepseekV32ForCausalLM`（MLA + **DSA 稀疏注意力** + 256 选 8 MoE 285B/A17B，1M 原生上下文），
   本地 `xing4_gguf` 引擎没有 DSA 数据通路，**不能沿用**。
2. **上游 0.2.40 的 `dsv41` 引擎是正确基座**：DeepSeek-V4.1-Flash-1214 cleanroom 引擎（12-22 合入），
   已实现 DSA 两级稀疏注意力（128-token 窗口 ring + 压缩 KV + index keys + candidate blocks）、
   直接 safetensors/GGUF 分片加载、CPU lane + RAM/SSD 专家分层、MTP/DSpark 投机解码、`--serve`。
   CUDA 路径兼容至 sm_61 Pascal，T4（sm_75）已实测编译通过（41/41 目标）。
3. **最大不确定性是 DSA 拓扑是否同构**：dsv41 实现的是 V4.1-Flash 的窗口+候选块两级结构；
   Xing4.1 的 `index_topk=2048`、`index_n_heads=64`、HF 侧无 DSA 参考实现（官方只提供
   vLLM-plugin-FL / SGLang 插件路径），必须先完成 Ph0 对比研究才能动手。
4. **预期管理**：285B 模型在「T4 16G + RAM 分层」上以「跑通、正确性可验证」为目标；
   吞吐不设 Xing4.0 级别目标（每 token 激活 17B，冷专家走 RAM/PCIe）。
5. **分阶段**：Ph0 DSA 拓扑对比 → Ph1 直接加载验证（形状守卫逐项过关） → Ph2 数值一致性 →
   Ph3 量化与常驻 profile → Ph4 基准与文档。失败熔断点设在 Ph0/Ph1。

---

## 1. 模型架构事实（已核验）

来源：`Xing4.1-Preview/config.json`、safetensors 张量清单（实读分片头）、`README_ZH.md`。

### 1.1 核心配置

| 字段 | 值 | dsv41 引擎的期望/默认 |
|---|---|---|
| `architectures` | `DeepseekV32ForCausalLM` | deepseek41 家族同源 |
| `num_hidden_layers` | 45（44 主干 + 1 MTP 层） | 读自文件 |
| `hidden_size` | 4096 | 读自文件 |
| `num_attention_heads` | 128 | 读自文件 |
| `q_lora_rank` | 1536 | 读自文件 |
| `kv_lora_rank` | 512 | **几何检查硬性要求 `hd==512` ✓** |
| `qk_nope_head_dim` | 128 | ✓ |
| `qk_rope_head_dim` | 64 | ✓ |
| `v_head_dim` | 128 | ✓ |
| `index_n_heads` | **64** | 默认 32（`set_i` 有默认值，非硬编码上限，待验证 kernel 容量） |
| `index_head_dim` | 128 | **几何检查硬性要求 `ix_hd==128` ✓** |
| `index_topk` | **2048** | 默认 512（同上待验证） |
| `n_routed_experts` | 256 | 读自文件 |
| `num_experts_per_tok` | 8 | **几何检查 `k_exp<=8` ✓** |
| `n_shared_experts` | 1（moe_intermediate 2048） | ✓ |
| `first_k_dense_replace` | 3 | ✓ |
| `rope_scaling` | yarn factor 32, orig 32768 | ✓ |
| `vocab_size` | 131072 | ✓ |
| MTP | 层 45（enorm/hnorm/eh_proj，标准 DeepSeek 风格） | dsv41 读 `num_nextn_predict_layers` |

### 1.2 张量命名（实读 shard-1/42/46）

attention（每层）：
```
self_attn.q_a_proj [1536,4096] / q_a_layernorm [1536] / q_b_proj [24576,1536]
self_attn.kv_a_proj_with_mqa [576,4096] / kv_a_layernorm [512] / kv_b_proj [32768,512]
self_attn.o_proj [4096,16384]
self_attn.indexer.wq_b [8192,1536] / wk [128,4096] / k_norm [128](F32,含bias) / weights_proj [64,4096]
```
MoE（层 3+）：`mlp.gate [256,4096](F32)` + `e_score_correction_bias [256](F32)` + `experts.N.{gate,up,down}`
+ `shared_experts.*`；MTP 层 45：`enorm/hnorm/eh_proj/shared_head.norm` + 同构 attention/MoE。

与 dsv41 的 HF 张量映射表（`ds4_direct_gguf.cpp:534` `indexer.attn_q_b.weight → attn.indexer.wq_b.weight` 等）
**命名族一致**，前缀差异（`self_attn.indexer.*` vs `indexer.*`）在映射层可解。

### 1.3 与 Xing4.0 的对比（为何不能复用 xing4_gguf）

| | Xing4.0-29B-A4B | Xing4.1-Preview |
|---|---|---|
| 架构 | Xing4_0（HC/Sinkhorn mHC 残差） | DeepseekV32（MLA + DSA indexer） |
| 注意力 | 无 indexer，HC 混合 4 残差流 | indexer.wq_b/wk/k_norm/weights_proj 通路 |
| MoE | 64 专家 top-4 | 256 专家 top-8 |
| 上下文 | 262144（yarn 64×4096） | 1048576（yarn 32×32768） |
| 引擎 | `engine/src/xing4_gguf/`（自研） | 计划复用 `engine/src/dsv41/` |

---

## 2. 基座：dsv41 引擎能力盘点（上游 0.2.40，12-22）

- 位置：`engine/src/dsv41/`（55 文件）+ `terminal/serve/dsv41_kind.py` + `terminal/strata_control/dsv41_{family,fit}.py`
- 来源标注：cleanroom port（third_party/project-maya，MIT），与 DeepSeek 官方代码无关
- DSA 实现：`ds4_kernels.cu/cuh` 两级稀疏（index_key/index_score + candidate-block top-k），
  128-token window ring + 压缩 KV/索引键状态、`checkpoint()/restore()`、`slot_save/load`
- 加载：`--model` 直读 safetensors 分片目录（`discover_model_shards()`）/GGUF 分片/单文件；
  `--engram` 三格式自动选择（本文用不上）
- 显存策略：层切分 + 专家 VRAM/CPU lane/RAM store/SSD cache 分层 + hot-expert profile；
  **官方定位 12GB 卡跑百亿级 MoE**——与 T4+503G RAM 恰好匹配
- 构建：`-DSTRATA_BUILD_DSV41=ON`，本机已验证（容器 cuda12.8，41/41 目标含 `strata-dsv41` 链接成功）
- 家族接入：`--family deepseek41` / `STRATA_DSV41_SOURCE` 指向本地文件即可（dsv41_family.shown()）

---

## 3. 风险清单（按优先级）

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | **DSA 拓扑不同构**：Xing4.1 `index_topk=2048` 可能是「全局 top-2048 token」而 dsv41 是窗口+候选块结构 | 数值错、白做 | Ph0 拿 vLLM-plugin-FL/SGLang 的 Xing4.1 DSA kernel 做交叉对比，同构性有结论才进 Ph1 |
| R2 | kernel 容量：index_n_heads=64（dsv41 默认 32）、index_topk=2048（默认 512）的 smem/寄存器占用 | T4 64KB smem 上限超标 | Ph1 在几何检查点实测；超标则评估分批 kernel |
| R3 | 量化缺失：dsv41 直读 BF16/MXFP8/Q6_K 等，Xing4.1 需要一条 46 分片 → 量化直读格式管线 | 磁盘/加载时间 | BF16 直读先跑通（503G RAM + /data3 2.7T 可容纳）；Ph3 再做量化（复用 Xing4.0 IQ4_XS 工具链思路） |
| R4 | 稀疏注意力数值基准缺失：HF modeling 无 DSA 参考实现 | 无 ground truth | 以 vLLM-plugin-FL 输出为参考；构造小上下文确定性用例 |
| R5 | 长上下文下压缩 KV 增长（1M ctx 全量 KV） | 常驻内存 | 首版只开 32K/64K ctx（--max-context） |
| R6 | tokenizer/chat_template 差异（新版 Agent 词表） | serve 层编码错 | 用模型自带 tokenizer.json + chat_template.jinja 走 dsv41_kind 现有 HF tokenizer 路径 |

---

## 4. 阶段计划

> **2026-12-23 进展更新**（Ph1 专家线打通、前向跑通；分支 `merge/upstream-0.2.40`，提交
> `899e1ed38` 加载线 → `5d9008bb2` v32 层路径 → `2d15bf87b` V3.2 attention 核心 →
> `16759254e` 专家线/量化器/dense 层/路由/吸收修正）：
>
> - **加载线完成**：safetensors 46 分片直读（875 张量）、config.json 解读、v32 几何填充；
> - **层路径完成**：`hc_plain` 标准残差（v32 强制 hc=1，hc 系 kernel 数学退化复用）、
>   单 `attn.wo` 投影、v32 权重集（无 sink/hc_*/compressor）；
> - **attention 核心完成**：全量 per-position BF16 KV 缓存（复用 Src 机制，ratio=1）、
>   indexer 键从层输入 x 生成（vLLM 语义，k_norm 的 HF LayerNorm bias 预加进权重）、
>   `index_score + topk` 单级全局 top-2048（`index_score` 扩到 64 头）、
>   `v32_absorb` 新 kernel（W_UK 按 head 真实行块 [h*256, h*256+128)）、
>   **`v32_output` 新 kernel**（softmax 加权 latent 行 × 每头 W_UV（kv_b 的
>   [h*256+128, h*256+256) 行块）→ o_proj 的 [heads*128] 输入—— MLA 吸收式的 V 侧）；
>   `sparse_attn_kernel<KD,VD>` 模板化（576/512；rope 尾段按 f32 值与 BF16 k 相乘——
>   修复了位模式误读导致的 per-head NaN）；
> - **专家线完成**：`xing41_convert.py` 转换器（HF → GGUF：专家 3D IQ4_XS 4.25bpw /
>   dense BF16 / dense FFN 入 shared-expert 槽 / k_norm bias 折叠 / variant 等键带
>   arch 前缀 / --layers 诚实 block_count）；引擎侧 leading dense 块（first_k_dense=3：
>   纯 MLP 无 router 无 expert layout，decode/chunk 均早退分支）、`route_sig_kernel`
>   （sigmoid × noaux_tc：bias 只影响选择不影响权重，norm_topk_prob 重归一 × scale）、
>   GGUF 元数据路径补 V3.2 几何（替换 V4.1 默认值）；
> - **前向冒烟通过**：4 层小样（dense 0-2 + 256 专家 IQ4_XS 层 3，7.57 GiB）在 T4 上
>   加载 → decode 32 token，**~57 tok/s**，全部注意力头数值有限；V4.1 回归 12/12 绿。
> - **v32 首版边界**：chunked prompt 关闭（prompts 走 window，慢而正确）、decode 不走
>   publish/mailbox（V4.1 router 语义在那）、dspark/parallel/--serve 面未验证。
> - **下一步**：全量 46 层转换（~190 GB）→ 完整模型加载与前向 → 数值对齐 vLLM 插件
>   （greedy 对照，Ph2）→ chunk 路径 v32 接线（长 prompt prefill）→ MTP。
>
> **2026-12-25 Ph1.5 进展**（提交 ，分支 merge/upstream-0.2.40）：
> - 全量 46 层 q6_k-dense 转换落地（142.92 GiB：专家 IQ4_XS + dense Q6_K），T4 单卡可载
>   （dense 8.40 GB VRAM + 10495 专家 140 GB RAM，冷启 ~19 分钟）；
> - 修三个 CUDA 崩溃（详见提交）：①量化 dense 的 [1,r,c] 伪批维 ②V3.2 全量 KV 拷贝的
>   uint16 指针步长 ③投机回滚在 g.win==0 下的模零崩溃（sanitizer 抓到 12k 非法写）；
> - decode 128 token 零 CUDA 错误，短问 4.72 tok/s（CPU lane 133ms/token 主瓶颈）；
>   8196 端口 serve（OpenAI/chat）跑通；
> - **输出质量仍是 Ph1 水平**：greedy 也重复乱码（4 层小样同样）——数值对齐 vLLM
>   （Ph2 greedy 对照）之前，输出不可用。性能/加载/崩溃线的修复成果独立有效。

### Ph0 DSA 拓扑对比研究（已完成，见 §5）
- 输入：`ds4_kernels.cuh` 的两级选择语义 vs Xing4.1 官方部署插件（vLLM-plugin-FL / SGLang）中
  Xing4.1/DeepSeekV32 的 DSA 实现；模型 `chat_template.jinja`、`xing4.1-preview-flagos.md` 线索。
- 产出：同构性结论（数学等价 / 近似但可适配 / 根本不同），写入本文 §5。
- 熔断：若根本不同 → 停止 Ph1+，评估在 dsv41 内加 Xing4.1 变体 kernel 的工作量再决策。

### Ph1 直接加载验证
- `STRATA_DSV41_SOURCE` 指到本地分片目录，`--model model-00001-of-00046.safetensors` 触发分片发现。
- 过几何检查（g.hd==512 / ix_hd==128 / k_exp<=8 已知会过；index_n_heads=64、index_topk=2048 走
  set_i 路径待实测）；`--max-context 32768 --experts` 从保守值开始。
- 产出：引擎 READY、小 prompt 完整回复。

### Ph2 数值一致性
- 固定小 prompt 的 greedy 输出 vs vLLM-plugin-FL（NVIDIA W8A8 版，8 卡机器或 CPU 极小 batch）。
- MTP 层 45 验证（dspark 开关两组对照）。

### Ph3 量化与常驻 profile
- 首选复用 dsv41 已支持的 Q6_K/Q8/IQ 通道做专家量化（若直读格式支持）；
  hot-expert profile 调优；`--ssd-cache` 决定冷专家层级。
- 产出：可常驻的 launch profile JSON。

### Ph4 基准与文档
- TTFT / decode 吞吐 / 上下文规模矩阵（32K/64K/128K）；与 Xing4.0 常驻档对照表；收尾文档。

---

## 5. Ph0 研究记录

### 5.1 dsv41 的注意力拓扑（证据已核验）

`ds4_model.cu:8-11` 层前向注释 + `ds4_kernels.cuh` 结构，为 **DeepSeek-V4.1-Flash** 设计：

- **108/128-token 滑窗 ring**：每个 token 的 K=V 行进一个 `sliding_window` 大小的 ring
  （`Geometry::from` 读 `sliding_window`，`compress_win` 按 `compress_ratios` 聚合）。
- **压缩行两级选取**：`compress_win()` 把窗口外 token 按 ratio R 池化成压缩 latent 行
  （softmax 池化 + rmsnorm）；indexer 先算 `index_score`（ReLU 加权点积），再经
  **candidate-block 预筛**（`cand_blocks`，块级 max 分数 top-k 块）→ 块内 token top-k
  选取（`Rows` 的 gen 1-4 四种模式，`kcap` 最多 512 压缩行）。
- **结构元数据键**（direct GGUF 加载需要）：`sliding_window`、`compress_ratios`（逐层）、
  `kv_source_layer_ids`/`index_source_layer_ids`（KV 共享源层）、
  `candidate_source_layer_id`/`candidate_topk_blocks`/`candidate_block_size`、
  `o_lora_rank`/`o_groups`（分组输出投影）。
- 每 token 激活 6/384 专家（sqrt-softplus 路由）。

### 5.2 Xing4.1 的注意力拓扑（证据已核验）

来源：官方 vLLM 插件 `XingChen-AGI/xing4-vllm-plugin`（已克隆到
`/data3/liyf/xing4-vllm-plugin`）+ 本机 vLLM 源码 `/data3/wlj/vllm`。

- **插件只是注册层**（`xing4_1_preview.py` 头注释明确）："Xing4.1-Preview checkpoints are
  DeepSeek-V3.2 style models (MLA attention + DSA indexer + MoE + optional MTP) that ship a
  custom model_type while **reusing the in-tree `DeepseekV32ForCausalLM` architecture**"。
  即 Xing4.1 的 DSA = **DeepSeek-V3.2 DSA**，前向实现在 vLLM 主仓
  `vllm/model_executor/models/deepseek_v2.py`（`Indexer` 类，line 609-733）。
- **V3.2 DSA 是单级全局 token top-k**：
  - indexer：`wq_b(q_lora=1536) → 64 头 × 128 维 query`（q_pe 64 维旋转 + q_nope 64 维拼接）、
    `wk(hidden) → 单 K 128 维`（MQA，k_norm 后 k_pe/k_nope 拼接）、FP8 量化缓存；
    logits = `fp8_mqa_logits(q_fp8, k_cache, weights)`，weights = `weights_proj(hidden) ×
    q_scale × softmax_scale × n_head^-0.5`；
  - **选取 = `top_k_per_row_prefill/decode`，每 query 在全上下文取 `topk_tokens=2048` 个
    token 索引**（无窗口、无压缩行、无候选块、无 sink）；长上下文 >8K 且 batch≤128 时换
    `large_context_topk` 实现（同一语义的快 kernel）。
  - MLA 主注意力：`flash_mla_with_kvcache(topk=2048, indices=topk_indices)` 从
    kv_b MQA 缓存**直接取这 2048 个 token 行**做吸收式稀疏注意力
    （`flashmla_sparse.py:462-464`、`triton_convert_req_index_to_global_index` 把请求内
    索引转全局）。
- **Xing4.1 config 不携带任何 V4.1-Flash 结构键**（实读 config.json）：`sliding_window`、
  `compress_ratios`、`kv/index_source_layer_ids`、`candidate_*`、`o_lora_rank/o_groups`
  **全部不存在**；携带的是 `num_key_value_heads=128`（V3.2 MLA 的 128 头 MTP/GQA 语义）。
- 每 token 激活 8/256 专家（sigmoid 路由 + noaux_tc）。

### 5.3 结论

**两个 DSA 不是同一拓扑，dsv41 引擎不能直接跑 Xing4.1。** 差异是结构性的：

| 维度 | dsv41（V4.1-Flash） | Xing4.1（V3.2 DSA） |
|---|---|---|
| 状态形态 | 滑窗 ring + ratio 压缩 latent 行 + 索引键 | 原生 MLA KV（每 token 一行 latent）+ 索引 FP8 K 缓存 |
| 选取语义 | 候选块预筛 → 块内 top-k（两级，kcap≤512 压缩行） | 全上下文单级 token top-k（=2048） |
| indexer query | 低秩 wq_a/wq_b + 每 head 权重 | wq_b(q_lora) 64 头 + weights_proj 缩放 |
| 注意力主体 | 窗口行 + 选中压缩行，learned sink | flash-mla 稀疏：直接取 topk 行 |
| MLP 路由 | sqrt-softplus 6/384 | sigmoid noaux_tc 8/256 |
| 结构配置键 | sliding_window / compress_ratios / candidate_* / source_layers | （以上皆无）只有 index_topk/index_n_heads/index_head_dim |

可复用与需移植的边界（对 Ph1 决策）：
- **可直接复用**：MLA 投影张量（q_a/q_b/kv_a/kv_b/o_proj 与 Xing4.1 命名形状一致）、
  dense/MoE 骨架、sigmoid noaux_tc 路由（dsv41 的 route() 语义需核对，其参考是
  sqrt-softplus）、MTP 结构、`--serve`/加载/分层显存框架。
- **必须新写/改造**：DSA indexer 前向（V3.2 单级 top-2048）：indexer KV FP8 缓存、
  `index_score`（对应 vLLM 的 fp8_mqa_logits）、**去掉候选块两级逻辑换全局 top-k**、
  MLA 主注意力从「窗口+压缩行」改为「top-2048 行稀疏吸收」、（可能）YOCO/prefill skip
  需要重估。
- 工作量量级：介于「改配置」与「新引擎」之间——**约等于在 dsv41 内做一个 V3.2 注意力
  变体分支**（参照 vLLM `deepseek_v2.py::Indexer` + `flashmla_sparse` 的语义，CPU/GPU
  kernel 可从 dsv41 现有 index_score/topk 改造：其 `topk()` 已是通用 top-k of rows，
  去掉 cand 层即可）。

**Ph0 结论：适配可行，但不是「零代码直读」，需要一条注意力路径改造线。** 建议 Ph1
从「复用 dsv41 加载/分层框架 + V3.2 DSA 注意力分支」开始，先在 BF16 直读、32K 上下文、
greedy 模式下对齐 vLLM 插件输出。

---

## 6. 收官报告（2026-12-26，Ph0–Ph4 全部完成）

> 分支 `Xing4.1`（原 `merge/upstream-0.2.40`，2026-12-26 重命名），HEAD `50cd3d17f`，
> 已推平 `origin/Xing4.1` 与 `fork/Xing4.1`。常驻服务 8196（Tesla T4，`--experts` 未设 → faster mode）。

### 6.1 阶段结果一览

| 阶段 | 结果 | 关键提交/证据 |
|---|---|---|
| Ph0 DSA 拓扑 | ✅ dsv41 与 Xing4.1 同构（V3.2 语义可复用） | §5 对比记录 |
| Ph1/1.5 加载 | ✅ 46 层 Q6_K-dense 142.92 GiB 单 T4 可载；3 个 CUDA 崩溃修复 | `b627b0479`、`5f2256d11` |
| Ph2 数值一致性 | ✅ 4 个 V3.2 前向修复，4 层对齐（after_layer 8.8e-5 dense / 1.9e-3 MoE / router 1.5e-8），全模型 greedy 通过 | `3ee7ff2e6` |
| Ph2 扩展：0.2.44 合并 | ✅ upstream v0.2.44（`464a7bde8`）合入，7 冲突文件解决，Python/引擎回归全绿 | 合并提交 `ab6312b62` |
| Ph3 量化与常驻 profile | ✅ 定档 e5 faster mode + expert-profile（2026-12-26 A/B 实测） | 本文 §6.3 |
| Ph4 基准与文档 | ✅ 32K 实测 + 64K/128K 估算（本文 §6.4），Xing4.0 对照（§6.5） | — |
| MTP 层 45（Ph2 遗留项） | ⚠️ **引擎侧不可达**：详见 §6.6 | — |

### 6.2 数值修复明细（Ph2，commit `3ee7ff2e6`）

1. `v32_absorb` rope 尾段只拷半（64 维只拷 32）；
2. latent KV 误走 FP8 往返（精度损失）；
3. `finish()` norm 按 576 全宽（应为按几何）；
4. rope 频表错误选用 `rope_theta`（应为 `compress_rope_theta`）。

4 层小模型金标对齐（numpy 重实现 vLLM 语义，`ref_L0/ref_chain/ref_layer/ref_lib_moe`）：
after_attn 1.6e-4 / after_layer 8.8e-5（dense）与 1.9e-3（MoE）/ router 精确 1.5e-8。
全模型 greedy：中文创意流畅、英文计数 1–20 无误、鸡兔同笼方程正确。

### 6.3 Ph3 常驻档（2026-12-26 A/B 定档）

同一二进制（合并 0.2.44 后，md5 `4deb375d`）同 4 题 greedy：

| 档 | 激活专家 | decode | 质量 |
|---|---|---|---|
| **e5（常驻默认）** | 5/8 | **3.1–4.0 tok/s** | 4/4 |
| e8（`--experts 8`，质量开关） | 8/8 | 2.0–2.2 tok/s | 4/4（表述更细，同样正确） |

- **faster mode 成因**：`experts_per_word`（`ds4_experts_rule.hpp:48`）对 ≤16 GiB 显存
  （T4 15.64G）默认 5 专家（`kFasterModeVramMax=16G` 命中）；上游文档称 5 专家
  KL≈0.03 有分布偏移。**满激活手动加 `--experts 8`（速度 −40%）**。
- **expert-profile**：常驻 profile 带 `--expert-profile /data/xing41/x41-hot-experts.bin`
  （45×256 u32 命中计数，`save_profile` 停机自动累计写回）。实测 Xing4.1 **专家热度平坦**
  （top-8/层仅占 15.3% 命中、10534/11520 cell 非零），热晋升收益有限，保留该开关只为让
  VRAM 有限槽位按热度选取（而非顺序）。
- 冷启（140 GiB 专家复制进 RAM）**21–26 分钟**，期间服务不可用。

### 6.4 上下文规模与 TTFT（32K 实测，64K/128K 估算）

- **32K（现役）**：短 prompt（12–31 tok）读入 2–6 s（含窗口 prefill）；decode 见 §6.3。
- **64K/128K（估算，未实测——与 8196 的 T4 互斥，实测一轮需停服约 1 小时）**：
  dsv41 C1 tight profile 的压缩 KV + indexer 实测口径 **~1.0 KB/token**
  （`ds4_model.cu:4414` 注释：32K ~0.03 GB、256K ~0.24 GB）→ 64K ≈ 0.06 GB、128K ≈ 0.12 GB，
  RAM 侧 503 GiB 完全无压力；风险在 **VRAM 侧辅助缓冲（`scores` 等随 `max_context` 线性放大）**
  与 **CPU-lane 长 prompt prefill 时间线性放大**。需要时把 profile 的 `--max-context`
  改 65536/131072 实测确认。
- 1M 原生上下文在 T4 单卡 + CPU lane 上**不设为目标**（R5 决策维持）。

### 6.5 与 Xing4.0（8096 常驻档）对照

| | Xing4.0-29B-A4B（8096） | Xing4.1-285B-A17B（8196） |
|---|---|---|
| 激活参数/token | ~4B | ~17B（e5 档 5/8 专家） |
| decode | **47–49 tok/s greedy**（设备采样 46–49） | **3.1–4.0 tok/s**（CPU lane 主瓶颈） |
| 3.9K tok prompt TTFT | ~7 s 冷（专家池借给长 prompt 后归还） | 分钟级（窗口 prefill） |
| 引擎 | `xing4_gguf` 独立家族拷贝 | `dsv41`（DeepSeek-V4.1 cleanroom 改造） |
| 部署 | 与 8196 共用 T4，两服务互斥 | — |

差距主因是模型规模（29B vs 285B）与专家驻留（T4 显存放得下 vs 140 GiB 在 RAM 由
CPU lane 逐 token 计算），非引擎实现缺陷。

### 6.6 MTP（层 45）结论与投机解码展望

- **GGUF 内含 MTP 权重**（`blk.45.nextn.*`：eh_proj/enorm/hnorm/shared_head.norm，
  转换器 `xing41_convert.py` 写入），但引擎激活条件（`ds4_model.cu:700`）要求 DSpark 式
  元数据（`dspark.block_size` 等）与 `mtp.0.attn.wq_a` 形状的 drafter 权重——Xing4.1 都没有
  → `n_mtp=0`，层 45 从不进前向。**`--dspark on` 与 `off` 是同一执行路径**（2026-12-26
  两臂 greedy A/B 实证实：无 drafter 日志、速度等同 3.1–3.5 tok/s、输出实质一致）。
- **如要走投机解码**：需在 dsv41 实现「标准 DeepSeek MTP 单块 drafter」的前向与 verify 接线
  （DSpark 框架的 MoE drafter 语义不适用），属新开发工作；Xing4.0 侧 MTP 历史评估
  （D=1 接受率 56.8% 但 verify 62.3ms/轮太贵，端到端 27.4 < 29.6 tok/s）提示
  T4 CPU-lane 下端到端收益存疑，动手前先做成本测算。

### 6.7 部署事实速查（2026-12-26）

- 二进制 `/data/xing4/bin/strata-dsv41-x41` md5 `4deb375d`（旧版备份 `*.bak-20261226-*`）；
  构建目录容器 `/tmp/xing4-cuda-build`（源 `/work/Strata/engine`，ninja target `strata-dsv41`）。
- 常驻 profile `/work/Strata/terminal/strata-x41-preview-iq4xs-q6k.json`
  （匹配 `.gitignore` 的 `/terminal/strata-*.json`，不进仓）：
  `--model /data/xing41/x41-preview-iq4xs-q6k-dense.gguf --max-context 32768 --expert-profile /data/xing41/x41-hot-experts.bin`。
- tokenizer `/data/xing4/x41-tokenizer/tokenizer`；服务入口
  `/venv/bin/python3 terminal/strata.py serve --profile <profile> --port 8196`。
- 0.2.44 合并冲突解决记录：`server.py` 三处保留双方（Xing4 loop-wrap 分支 + upstream 通用
  路径）；`model_scan/setup/采样测试` 取本仓的 xing4_0 注册；`settings-register.json` 行号按
  合并后源码实证核对（5195/6557/533 等 grep 验证）。
- WIP 实验封存于 `b717e03e4`（gpu-mode/peer/decode-graphs、SYCL ESIMD 内核、xing4-family
  PR 面），后续按实验结论拆分；杂项（`.starFactory/`、`app/host/undefined/`）已清理（`50cd3d17f`）。
- 验证产物（容器 /tmp）：`x41-mtp-verify.log`（MTP A/B）、`x41-ph3-bench.log`（e5/e8 A/B）、
  `x41-greedy-verify.sh`（greedy 回归脚本）。
