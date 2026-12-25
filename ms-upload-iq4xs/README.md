---
license: Apache License 2.0
language:
  - en
  - zh
tasks:
  - text-generation
frameworks: PyTorch
base_model:
  - XingChen-AGI/Xing4.0-29B-A4B
---

# Xing4.0-29B-A4B IQ4_XS GGUF

[Xing4.0-29B-A4B](https://modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B) 的 **IQ4_XS** 量化 GGUF
权重。模型总参数量 29B，激活参数 4B，MLA 注意力 + 64 路由专家（每 token 激活 4 + 1 共享），
原生 256K 上下文，基座为 Apache License 2.0。

## 文件说明

| 文件 | 说明 |
|---|---|
| `xing4_0-29b-iq4_xs.gguf` | IQ4_XS 量化权重，15.56 GiB，977 个张量（450 个 IQ4_XS） |
| `vocab.json`、`scores.json`、`token_type.json`、`tokenizer.json` | tokenizer（SentencePiece） |
| `chat_template.jinja` | 聊天模板 |
| `xing4_0-29b-iq4_xs.gguf.sha256` | 权重 SHA-256：`d1f76f1a6f05f4e124b924bb328201c7131717726408b6421a8cc00a05927956` |

> [!Note]
> 本 GGUF 由原仓库 BF16 safetensors 权重直接量化制得（非 Q6_K/FP16 的再量化）。
> 架构为 `xing4_0`，当前主要在 [Strata](https://github.com/Niko1221/Strata) 引擎中加载运行；
> llama.cpp 系工具需其支持 `xing4_0` 架构后才能使用。

## 量化信息

- 量化类型：`IQ4_XS`（file type 30），4-bit 非线性 codebook + 6-bit scale，136 字节 / 256 值
- 体积：16,704,572,896 字节（约 15.56 GiB），相比 BF16 原始权重（约 57 GiB）压缩至 27%
- 张量构成：450 个 IQ4_XS 权重张量，其余为 embedding / norm 等保留高精度
- 质量校验：量化器与 vendored ggml C 参考实现逐字节一致；张量名、形状、tokenizer 与源模型校验通过

## 实测性能（Strata 引擎）

以下为同一 IQ4_XS 权重文件在 Strata 引擎上的实测；数字随引擎版本与启动参数变化，请以同条件复测为准。

### NVIDIA GeForce RTX 3090（24 GiB，sm_86）

环境：Windows 11，CUDA 13.3，源码构建 Strata 0.1.82，上下文 32,768，KV 缓存 f16，
64 专家槽/层全部驻留，`--chunk 2048`，开启 GPU 采样，非思考模式（`enable_thinking=false`）。

| 场景 | 结果 |
|---|---|
| 短上下文 decode（热态） | 52–64 tok/s（每 token 15.6–19.2 ms） |
| 长输出 decode（约 200 new tokens） | 51–60 tok/s |
| 4K prompt prefill | TTFT 10.1 s，406 tok/s |
| 8K prompt prefill | TTFT 20.1 s，406 tok/s |
| 16K prompt prefill | TTFT 47.1 s，347 tok/s |
| 显存占用 | 约 19.7 GB 已用，4.6 GB 空闲 |

同机参数影响（供复现参考）：

- `--chunk 64` 时 4K prompt TTFT 为 39.9 s，`--chunk 2048` 降到 10.1 s；短问解码基本不变。
- 关闭 GPU 采样（`STRATA_XING4_GPU_SAMPLE=0`）时 decode 约 40 tok/s。
- 256K 上下文（262,144）在 24 GiB 上也可运行：KV f16、34 专家槽/层、`--chunk 1024`，
  显存约 22.7 GB；热态 decode 34–36 tok/s，16K/32K prompt prefill 285/229 tok/s。
- MTP 投机解码（`--spec 1` / `--spec 2`）在 GPU 采样下折合 26–30 tok/s，低于普通解码，不建议开启。

### Tesla T4（15 GiB，sm_75）

环境：Tesla T4（15 GiB，驱动 575.57.08，CUDA 12.8.1）、上下文 32,768、KV 缓存 q8_0、
专家缓存 51 槽/层。

| 场景 | 速度 |
|---|---|
| 短上下文 decode（热态，32 new tokens） | 46.1–46.5 tok/s |
| 短上下文 decode（128 max tokens，EOS 于 33 tokens） | 47.5–47.7 tok/s |
| 4.2K prompt prefill | 21.4 tok/s（HTTP chunked 实测） |
| 17.2K prompt prefill | 9.2 tok/s |

IQ4_XS 的 prefill 与同卡 Q4_K 打平，短上下文 decode 约为 Q4_K 的 73%（63.4 tok/s），
长上下文 decode 受限于 sm_75 上 MLA 注意力内核，与量化格式无关。

## 引用

- 基座模型：[XingChen-AGI/Xing4.0-29B-A4B](https://modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B)
- GitHub：[XingChen-AGI/Xing4.0-29B-A4B](https://github.com/XingChen-AGI/Xing4.0-29B-A4B)
