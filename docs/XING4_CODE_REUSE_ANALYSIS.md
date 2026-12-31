# Xing4.0 引擎与 Strata 开源代码的复用分析

- 日期：2026-12-31
- 范围：`engine/src/xing4_gguf/`（15,425 行）+ `engine/include/strata/xing4_gguf/` + terminal 集成层与工具链，对照 `hy4flash_gguf`（唯一同构家族）、共享层（`engine/src/kernels/`、`tools/` 门禁）与 dsv41 引擎（Xing4.1 分支，另一隔离模式的先例）。
- 方法：difflib 行级相似度（精确到同一文件的两侧对照）+ CMake 链接结构 + 量化工具血缘核对，全部数字实测。

---

## 1. 结论（TL;DR）

1. **这份"重复"是刻意决策，不是疏忽**：xing4 诞生时就声明「clean-room after hy4flash_gguf」
   （squash 提交 `00be71366` 正文），沿仓内"一个家族一个自含引擎目录"的先例（hy4flash_gguf → xing4_gguf，
   dsv41 是平行的第三模式）。隔离的目的：家族间零耦合，改一个不炸另一个；cleanroom 纪律上有
   `tools/check_no_ggml.py --sources` 与 `check_no_mmq.py` 双机器门禁看管血缘。
2. **真实重复量：4,796 行相似 >75%（含 3,393 行 >89% 的整份拷贝级）**，占 15,425 行的 31%/22%——
   全部集中在 `own/`（量化 matvec/激活量化/ rms/common 设备助手）、`pgemm/`（prompt/dense GEMM）、
   `sampler/prefill_moe/mat/kv_cache` 六簇。
3. **已复用的部分比想象多**：MLA 张量核（`strata::kernels` 的 mla_latent_attn / mla_prefill_unabsorbed
   经 CMake 正常链接复用）、IQ4_XS 的 CPU 路径（kernels/cpu 的 iq_avx2 家族）、量化器参照系
   （`xing4_quant.py` 是 ggml 参考转写并 hash-lock，strata_quants 已有同格式 **反量化器** 但没有编码器）。
4. **terminal 集成层（kind 22% / family 22% / dialect 64% 相似）重复度低**，是真实家族差异（模型卡、思考解析、
   参数面），不建议动。
5. **可行且值得的收敛**是"第三份拷贝出现之前"把六簇共同下沉为共享库（§4 的 A/B/C 分层），
   预计净删 ~3,000–3,400 行双份维护面；**不建议**现在就做跨家族大重构（§5 风险）。

## 2. 逐文件同构度总表（实测，xing4 侧行数 / 与 hy4flash 同名文件相似度）

**整份拷贝级（>89%，3,393 行）**：

| 文件 | 行 | 相似 | 备注 |
|---|---:|---:|---|
| prefill_moe.cu | 748 | 96% | prompt 路由专家 kernel，差异仅在命名空间与错误文案 |
| pgemm/prompt_gemm.cu | 792 | 92% | 启动时选择块几何/codebook/dispatch 完全同构 |
| mat.cu | 631 | 92% | mat_apply 全 dispatch 序（cuBLAS→MMQ→dequant→mmvq） |
| own/decode_mv.cu | 760 | 86% | grouped mmvq 主力（IQ4_XS 差异是 xing4 独有增强） |
| own/decode_misc.cu | 344 | 92% | 反量化/misc kernel |
| pgemm/dense_gemm.cu(+hpp) | 310 | 89-90% | dequant→cuBLAS |
| sampler.cpp | 167 | 98% | splitmix64 + 全词表排序 |
| own/act_quant.cuh | 111 | 98% | 量化 block 原语 |
| pgemm/prompt_gemm.hpp | 110 | 91% | |
| own/{device,host_alloc}.hpp | 199 | 90-93% | 设备助手 |
| own/{swiglu_math,act_format}.hpp | 181 | 95-97% | |
| own/rms_norm.cu | 61 | 93% | |
| 头文件 11 个（attention.hpp 93% / geometry 90% / mat 92% …） | ~1,100 | 90-97% | 接口面 |

**部分同构（75-90%）**：kv_cache.cu (76%)、own/router.cu (83%)。

**真实差异（≤65% 或 unique）**：forward.cu (1%——模型编排完全不同)、mla_gpu.cu / moe_gpu.cu / run.cpp /
layer_gpu.cu（xing4 独有的 global expert pool、MMQ、decode graph 等主要优化都长在这里）、mtp.cu (5%)、
ihc.cu (31%)、gpu_sampler.cu (13%)、own/iq4_xs.cuh（xing4 独有 60 行 codebook/查表，hy4 无 IQ4_XS）。

## 3. 血缘与门禁现状（决定"能不能直接搬"的三条硬约束）

1. **cleanroom 说明落库**：`check_no_ggml.py --sources` 扫 provenance 措辞（adapted/transcribed/port…），
   ggml 派生文件必须登记 `tools/no_ggml_allowlist.txt`。xing4 的量化编码器是
   "line-for-line ports of ggml's reference encoders"（xing4_quant.py:6 自述），hash-lock 测试钉死
   （test_xing4_quant.py，SHA-256 `45a17a2e…`）。**任何搬动 keep 单一来源原则**：要么仍标注 derived，
   要么经 vendored 参考重导出，不能出现"无出处的新副本"。
2. **MMQ 二进制门禁**：`check_no_mmq.py` 扫 binary 的 mmq/ggml_cuda 记号——xing4 的 `own/decode_mv.cu`
   那套 quantized matvec **必须**自研或拷自 hy4（同为 cleanroom 自研），不能改用 kernels 库里 llama.cpp
   血统的 MMQ。这解释了"为什么明明有现成 MMQ 库还要写 own/"——不是浪费，是许可边界。
3. **命名空间物理隔离**：`strata::xing4_0::own` vs `strata::hy4_flash::own`（每份拷贝都改了 ns）。
   收敛成共享库需要引入新的中立体（如 `strata::gguf_common`），两家族同时改 ns 引用。

## 4. 复用方案（分三档，按"收益/风险比"排序）

### A 档：低风险直接收敛（建议做，净删 ~2,600 行）

把 **>95% 同构的纯函数层**下沉为共享库 `engine/src/gguf_common/`（命名空间 `strata::gguf_common`），
两个家族目录内留 `#include` 转发（对外 API 不变，`patch seam` 不动）：

| 簇 | 文件 | 行 | 相似 |
|---|---|---:|---|
| 采样器 | sampler.cpp + hpp | 228 | 98/97% |
| 激活量化原语 | own/act_quant.cuh / act_format.hpp / swiglu_math.hpp / rms_norm.cu | 353 | 93-98% |
| 设备助手 | own/device.hpp / host_alloc.hpp | 199 | 90-93% |
| dense GEMM | pgemm/dense_gemm.cu + hpp | 310 | 89-90% |
| 头文件接口面 | sampler.hpp / kv_cache.hpp / mat.hpp / geometry.hpp / prefill_moe.hpp 等 11 个 | ~1,100 | 90-97% |

做法上按 §3-3 引入一层别名（`namespace own = strata::gguf_common;`）可让两侧 diff 降为命名空间一行，
**不需要动 15,425 行里的业务代码**。验收：`ctest -R xing4` + hy4 全量测试 + 两二进制
`strings` 无新增 ggml 记号（check_no_mmq 复扫）。

### B 档：条件收敛（相似 83-92%，需逐簇 diff 裁决，预计再删 ~1,000-1,400 行）

| 簇 | 文件 | 行 | 相似 | 风险点 |
|---|---|---:|---:|---|
| prompt GEMM | pgemm/prompt_gemm.cu + hpp | 902 | 91-92% | 后续两家族各自加的量化类型（xing4 的 IQ4_XS 分支独有）需模板参数化 |
| mat dispatch | mat.cu + mat.hpp | 745 | 92% | site 掩码/GEMM_T 门槛两侧有行为差异，先 diff 语义再并 |
| prefill MoE | prefill_moe.cu | 748 | 96% | 差异最小但含 launch 配置，性能回归须 A/B |
| grouped matvec | own/decode_mv.cu | 760 | 86% | xing4 侧 lookup_fast/IQ4_XS 是性能关键路径，合并须保 IQ4XS_DECODE=fast 分支不动 |
| router | own/router.cu | 105 | 83% | sigmoid+top-k 几乎同构 |

B 档的正确做法是**在下一个家族立项时**做（届时三份拷贝的边际成本翻倍，收益翻倍，而本轮已有一份
稳定基线可回归）。现在做的收益只有"两份变一份"。

### C 档：保持隔离（不动）

- **forward/mla_gpu/moe_gpu/run/layer_gpu**：xing4 的全部真实优化（expert pool、MMQ、graph、reuse）都在
  这五个文件里，且与 hy4 相似度 ≤1-5% 或 unique——这是"适配 Xing4"的本体，非重复。
- **own/iq4_xs.cuh**：xing4 独有能力，hy4 无对应物。
- **terminal 集成层**（xing4_kind 55 行 22% / xing4_dialect 213 行 64% / xing4_family 143 行 22%）：
  差异是模型卡/思考解析/参数面的真实家族差异；64% 的 dialect 相似里多数行是相同骨架不同 tag 集，
  抽象化后两边都要 case 分支，净收益为负。
- **工具链**（xing4_convert.py 495 / xing4_quant.py 386 / pipeline 脚本）：`strata_quants.py` 只有
  **反量化**器 `_iq4_xs`（读取用），**编码器**（量化用）是 xing4_quant 独有且 hash-lock——两者不是重复，
  是互补；converter 的 HF 张量改名/分片是 Xing4 特有拓扑。pipeline 脚本已声明是家族自含 bring-up 工具，
  与生产代码分离（PR 草稿原文）。

## 5. 不建议现在跨家族大重构的理由

1. **性能证据链会断**：xing4 的全部基准（12-19 → 本日四份报告）都锚定在这份代码上；B 档簇是 decode/prefill
   热路径（decode_mv = IQ4_XS decode 本体、prefill_moe/mm = prefill 本体），合并造成的 ±2% 漂移会污染
   后续所有 A/B 的可比性——恰好我们在 P0/P1 刚建成这套对照。
2. **两家族的演化速度不同**：hy4flash 还在活跃加家族特性（hy41-flash/DFly2.1 提交流），共享层一旦建立，
   每个家族改共同簇都要过"另一个家族的回归"——12-25 线最近一次跨家族合并（0.2.44）花了 7 文件冲突解决。
3. **cleanroom 边界重划要重审**：共享库本身要重新走一遍 allowlist/notarize 流程。

## 6. 建议的落点（按需执行）

| 动作 | 时机 | 规模 |
|---|---|---|
| A 档下沉（纯函数层 + 头文件） | 现在，若 xing4-family PR 需要瘦身 | ~2,600 行，1-2 天，ctest+两家族回归即可 |
| B 档合并（热路径簇） | 第三个 GGUF 家族立项时 | ~1,400 行，需带性能 A/B（本仓已有全套工具） |
| C 档 | 永不 | — |
| 文档 | 本文档即为决策记录，防止"看起来重复就重构"的重来 | — |

## 7. 附：数据出处

- 相似度全部为 `difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()` 实测（2026-12-31，
  xing4-family `219de4ccf` 工作树）。
- cleanroom 声明：squash 提交 `00be71366` 正文 "clean-room after hy4flash_gguf"。
- MMQ/ggml 门禁：`tools/check_no_mmq.py`、`tools/check_no_ggml.py`。
- 量化器血缘：xing4_quant.py:6 自述 + test_xing4_quant.py hash-lock；strata_quants.py:341 `_iq4_xs`
  （反量化）。
- CMake 复用证据：engine/cmake/xing4_gguf.cmake 的 `target_link_libraries(strata_xing4_gguf PUBLIC
  strata_kernels …)` + mla kernel 去重注入。

## 8. A 档落地记录（2026-12-31，commit `本提交`）

**结果**：A 档五个簇全部下沉完成，净删 ~960 行双份维护面（44 文件，+272/−2464）。

| 簇 | 落点 | 形态 |
|---|---|---|
| 采样器 | `gguf_common::Sampler` | 实现 src/gguf_common/sampler.cpp；家族 hpp 转发 + using 重导出 |
| act 原语 + IQ4_XS 查表 | `gguf_common::own` | 纯头 6 个迁 include/strata/gguf_common/own/；家族留纯转发 |
| rms_norm / router | src/gguf_common/own/*.cu | router 取 xing4 版超集（k 为 kernel 参数，服务 top-16 家族） |
| dense GEMM | src/gguf_common/pgemm/dense_gemm.cu | xing4 主体 + hy4 线 `set_stream` 合成超集 |
| 接口面 | own.hpp / own_decode.hpp | 家族 ns 内 `using namespace gguf_common::own`（kType* 常量表保留家族差异） |

**验证**（容器 strata-dev，sm75 双家族全量重编）：

- `ninja strata` 35/35 零 error（新库 libstrata_gguf_common.a 产出，二进制 md5 `0afc540a4`）；
- ctest 16/16 全绿：xing4 CPU×8 + GPU×4（ihc/moe/layer/iq4_xs 穷举）+ hy4_flash_own_rows +
  own_only×2 + share_own_rule（own 纪律门禁随新结构通过）；
- cleanroom 门禁双 CLEAN：check_no_mmq（bytes/nm/cuobjdump 三步零命中，脚本对超大二进制
  cuobjdump 有超时现象，已用等价命令人工复扫确认）+ check_no_ggml --sources（73 处 provenance
  措辞 0 problem）。

**注意事项（后续改动 relevant）**：

- 容器 /work/Strata 的 hy4 是 Xing4.1 WIP 版（比 xing4-family 新），下沉是在其上编译验证的；
  本提交只落 xing4-family 侧树。Xing4.1 分支合入本提交时 own_decode.hpp 等会走正常合并。
- B 档维持原判：热路径簇（prompt_gemm/mat/prefill_moe/decode_mv）等第三个家族立项时再并。

## 9. Xing4.1 分支合入记录（2026-12-31）

A 档下沉同时移植到 `Xing4.1` 分支（其上 hy4flash 基线比 xing4-family 新，`dense_gemm.cu`
带 Q3_K / IQ2_XXS / IQ3_XXS 三类 dense 反量化分支）。合入时保持 Xing4.1 的超集：

- `gguf_common/pgemm/dense_gemm.cu` 取两分支并集：xing4-family 的 IQ4_XS 分支 + Xing4.1 的
  Q3_K / IQ2_XXS / IQ3_XXS 分支（含 `iqtab` 表 include 与 LD32/sign/scale helper）；
  `dequant_supported` 同步覆盖 10 种类型。
- `engine/CMakeLists.txt` 的 `include(cmake/gguf_common.cmake)` 提到两家族之前、按
  `STRATA_BUILD_HY4_FLASH OR STRATA_BUILD_XING4_0` 条件加载（修 hy4-only 时目标未定义）。
- 其余 41 个文件与 `xing4-family` `ed678395b` 逐字节一致；Xing4.1 基线独有的 3 个文件
  （CMakeLists / hy4_flash_gguf.cmake / hy4flash own_decode.hpp）保留其新增内容后再叠加下沉改动。
