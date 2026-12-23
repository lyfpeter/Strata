# Xing4.1 V3.2-DSA 分支设计：dsv41 引擎内的新注意力变体

- 日期：2026-12-23
- 前置：[`XING41_PORT_PLAN_2026-12-23.md`](XING41_PORT_PLAN_2026-12-23.md) §5（Ph0 结论：Xing4.1 = V3.2 DSA，与 dsv41 的 V4.1-Flash 拓扑不同构）
- 本文回答：在 `engine/src/dsv41/` 内为 Xing4.1 做 V3.2 变体，**最小改动面**是什么。

---

## 1. 结构差异总表（决定改动面的事实）

| 结构 | dsv41 现状（V4.1-Flash） | Xing4.1（V3.2） | 改动 |
|---|---|---|---|
| 残差流 | mHC 超连接（hc=8 残差流 + Sinkhorn 混合，`hc_mult`/`hc_attn_*`） | **标准单残差流**（input/post_attention_layernorm） | 新增 `hc==0` 直通路径 |
| attention 出口 | 分组低秩 wo_a[og]×wo_b（o_lora 1024/o_groups 8） | **单 o_proj** `[4096,16384]` | 新增 `o_lora==0` 单投影路径 |
| MLA KV 写入 | 滑窗 ring（`sliding_window=128` 行 FP8）+ ratio 压缩行 | **全量 latent KV**（每 token 一行 512+64） | ring 改全量 per-position 缓存 |
| indexer 打分 | `index_score` on 压缩行 + 候选块两级 top-k | 全上下文 logits + **单级 top-2048** | 需重检 `topk()` 容量（见 §4） |
| 稀疏注意力 | 窗口行 + 选中压缩行（`sparse_attn`，fp4 压缩行格式） | **kv_b 吸收式**取 top-2048 行（fpKV 缓存每 token） | `sparse_attn` 的 ckv 指到全量缓存 |
| 专家路由 | sqrt-softplus 6/384 | sigmoid noaux_tc 8/256 | `route()` 核对（应接近，sigmoid 路径 vLLM 同款） |
| Engram n-gram | 有 | **无** | `eg_layers` 为空即跳过（已天然支持） |
| MTP | mtp.* 块 + markov 头 | 层 45 标准 DeepSeek MTP | 首版 `--dspark off` |

Xing4.1 与 dsv41 **相同**、无需改动的部分：MLA 投影族命名（`attn.wq_a/wq_b/wkv` 映射已有）、
q/kv 低秩几何（hd 512 / ix_hd 128 / k_exp 8 全过几何检查）、MoE 骨架、专家分层框架
（CPU lane / RAM store / hot-expert VRAM 池 / PCIe 流式）、`--serve` 与 launch 框架。

## 2. 加载与识别（改动 1：safetensors 直读）

现状：`load_direct_gguf` 只认 `general.architecture == "deepseek41"` 的 **GGUF**；
官方 safetensors 直读仅用于 Engram 附件（`load_engram_source`）。

改动：
1. `discover_model_shards` 支持 `.safetensors` 分片（目录扫描 + `-00001-of-000NN.safetensors`
   命名展开，与 GGUF 同逻辑）。
2. 新增 `parse_safetensors_header` 直接产出 `GgufHeader` 等价物：`SfTensor` → `GgufRec`（名字同
   `model.layers.N.self_attn/mlp.*`），BF16/F32 dtype 走 `gguf_type_desc` 的 BF16 项。
3. 张量名映射表 `layer_tensor_map()` 扩充 Xing4.1 HF 命名（同一函数内再加一族键）：
   `self_attn.q_a_proj → attn.wq_a`、`self_attn.kv_a_proj_with_mqa → attn.wkv`、
   `self_attn.q_b_proj → attn.wq_b`、`self_attn.kv_b_proj`（吸收式见 §3）、
   `self_attn.o_proj`、`self_attn.indexer.* → attn.indexer.*`（wq_b/wk/k_norm/weights_proj 命名族与现有表可对齐）、
   `mlp.gate/experts.*/shared_experts.* → ffn.*`、`enorm/hnorm/eh_proj`（MTP 层 45）。
4. **`config.json` 同目录直读**：Xing4.1 没有任何 `sliding_window/compress_ratios/candidate_*`
   键 → 加载器读到 `model_type=Xing4.1-Preview`（或 `architectures=DeepseekV32ForCausalLM`）
   时写入 `kv["attn_variant"] = "v32"`，并按 V3.2 语义填充 Geometry：
   - `win = 0`（无滑窗）→ 全量缓存
   - `ratios = [1]*nl`（ratio 1 = 无压缩；dsv41 的 `ratio==1` 已有「直通行」但含义是
     「本层自己写 KV」——V3.2 需要的是**全层都写全量 KV**，见 §3）
   - `o_lora = 0, o_groups = 1`（单投影直通）
   - `hc = 0`（无超连接 → 层内标准 pre/post norm 路径）
   - `ix_topk = 2048`（Xing4.1 config 原值）
5. 几何检查段放开：`g.hc > 8` 检查之外新增 `hc == 0` 合法；`hd==512/ix_hd==128/k_exp<=8` 不变。

## 3. 注意力变体（改动 2：`attn_core` 的 v32 分支）

现状（`attn_core`，ds4_model.cu:14232）：窗口 ring + `compress_win` + 两级选取 +
`sparse_attn(ckv=压缩行)`。

v32 分支（`Geo::variant == kV32` 时）：
1. **KV 写入**：不进 ring；本窗口 T 行 latent（kv_norm 后的 ckr）直接按 position 写进
   每 token 一行的全量缓存（复用 `Src`/`ckv` 机制：V3.2 下每层都是自己的 kv 源，
   `ratios=[1]*nl` 已保证 `l.ratio==1 → ckr 直通 d.latent`；但**行数是全上下文**，
   `Src::cap` 需按 `o.max_context` 分配 —— 512+64 维 BF16/FP8 × 32K ≈ 每层 33MB@BF16，45 层
   单卡放不下全 FP16；首版 KV 用 FP8（`kKvFp4p` 现有格式）并接受精度损失，或 `--kv` 选档）。
2. **indexer**：现有 `index_score(d.iq, d.iw, ik, heads, hd, ...)` 数学与 vLLM 的
   `fp8_mqa_logits` 同构（ReLU 加权点积 vs 其 FP8 softmax 前 logits —— 需 Ph2 数值核对
   `weights_proj` 缩放 `/sqrt(hd)/sqrt(n_head)` 与 `*q_scale*softmax_scale*n_head^-0.5` 是否等价）；
   关键差异在**选取**：走「无候选块」支路（`l.uses_cand=false, cand_topk=0`）即
   `topk(d.scores, ..., lim, nullptr, 0, 1, ...)` —— 这正是单级全局 token top-k，
   `lim.k[t] = min(ix_topk, n[t])`，`n[t]` 在 ratio=1 时 = `p0+t+1`（全上下文行数）。**kernel 无需改**。
   索引键缓存 `(*A.ik)` 同样按全上下文分配（128 维 FP8 → 每层 32K × 128B = 4MB）。
3. **主注意力**：`sparse_attn` 的 `AttnRows` 走 `nwin=0`（无窗口行）、`nsel=topk`、
   `ckv = 全量缓存`、格式 `kKvFp4p`——需要确认 `sparse_attn` kernel 对「行数=上下文长度」的
   候选行 stride 支持（`sel_stride` 当前 = `topk_stride() = max(ix_topk,32)` —— 2048 可容纳）。
   吸收式（W_UK 预乘进 kv_b）在 dsv41 的 `wkv` 是 MLA 原生路径；V3.2 的 kv_b_proj
   `[32768,512]` 即吸收矩阵，形状族完全一致。
4. **hc=0 层路径**：`hc_mix_chunk/hc_split/hc_pre_norm` 每处先判 `g.hc==0` →
   `x = rmsnorm(h)`、`h = attn_out + h`、`h = moe + h`（标准 DeepSeek 残差）；
   `wo_a/wo_b` 低秩分支替换为单 `o_proj` GEMM。改动集中在 window 路径（`ds4_model.cu:11964-12210`）
   与 chunk 路径两条执行线 + MoE 后处理同位置，约 10-15 个插入点。

## 4. 容量与 T4 现实约束（首版参数）

| 项 | 值 | 说明 |
|---|---|---|
| `--max-context` | 32768 | V3.2 全量 KV + 索引键，见 §3.1 |
| top-2048 选取 | `d.scores` 行宽 = `o.max_context+64` | 现有分配即按 max_context，2048 topk 无需扩 |
| `topk_stride` | max(2048,32)=2048 | `d.topk` 分配 W×2048×4B=512KB，可容纳 |
| decode 速度 | 预期 < Xing4.0 的 45tok/s | 激活参数 17B（Xing4.0 是 4B）；依赖专家分层 |
| VRAM 预算 | trunk ~5.8GB 类比 | dense+attention 每层 4MB×45 + 专家池余量；T4 16G 可行但紧张 |

## 5. 不做的事（首版明确排除）

- MTP/DSpark（层 45 先加载成权重跳过执行，`--dspark off`）
- Engram（Xing4.1 无）
- candidate blocks（V3.2 无此结构，代码天然不触发）
- Vision（无 mmproj）
- 多卡 TP（先单 T4 + CPU lane）
- 1M 上下文（首版 32K）

## 6. 实施顺序（每步可编译可验证）

1. **加载线**：safetensors 分片发现 + config.json 解读 + 张量映射 + `attn_variant=v32` 几何填充 → 验证：引擎 `--model /data/.../Xing4.1-Preview --list-tensors`（或 verbose 加载日志）打出全部张量 + 几何检查通过。
2. **hc=0 层路径**：先在现有 window 路径插 `g.hc==0` 分支（不做注意力，只做残差/投影直通）→ 验证：编译 + 既有 deepseek41 模型回归不破。
3. **V3.2 attention**：全量 KV 缓存 + 单级 topk + `sparse_attn` v32 接线 → 验证：短 prompt 完整前向不 NaN、输出成形。
4. **数值对齐**：固定 prompt greedy vs vLLM 插件（NVIDIA W8A8 版）逐 token 对比。
5. **性能**：专家分层调优、profile、量化。

## 7. 风险与回退

- `sparse_attn` kernel 对 2048 行候选的寄存器/共享内存压力未知 → 若超标，回退用
  「kcap 减半（1024）+ 精度损失评估」，或分批 kernel。
- `Src::cap` 全上下文分配的显存量：32K×576B×45 层 ≈ 810MB（FP8 索引+KV），可接受；
  64K 需 1.6GB，128K 需 3.2GB——在 T4 上与专家池争抢，用 `--max-context` 控制。
- 全程不动 deepseek41 原路径：`attn_variant` 默认 v41，分支互不干扰；任何 regression 用
  upstream 模型跑 `serve.test_dsv41_1214` + `ctest` 兜住。
