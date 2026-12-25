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

### NVIDIA GeForce RTX 4090（24 GiB，sm_89）

环境：Windows 11（原生非容器），双 4090（模型跑 GPU1，GPU0 留给桌面），CUDA 13.5 + MSVC 14.44 源码构建
Strata 0.1.92（`cc3e52429`），上下文 32,768，KV 缓存 f16，64 专家槽/层全部驻留，`--chunk 4096`，
开启 GPU 采样与 CUDA Graph（attention + FFN 两半层），思考模式开启。

| 场景 | 结果 |
|---|---|
| 短上下文 decode（热态，900 new tokens） | **128–129 tok/s**（贪心/默认采样一致） |
| 2.1K 上下文 decode | 78–92 tok/s |
| 2.1K prompt prefill | TTFT 3.7 s，583 tok/s |
| 4.5K prompt prefill（LONG_PREFILL） | TTFT 5.6 s，807 tok/s |
| 显存占用 | 约 17.1–17.7 GB 已用，6.8 GB 空闲 |

同机参数影响（供复现参考）：

- CUDA Graph 是 Windows 上最大的单项收益（kernel launch 开销主导）：关掉约 **60–62 tok/s**；
  只捕获 attention 半层约 88–90 tok/s；本仓库 `cc3e52429` 把 FFN 半层也纳入图捕获后达到 128–129。
- `--chunk 4096` 的 prefill 明显快于 512（4.5K prompt：807 对 187 tok/s）；decode 不受影响。
- MTP 投机解码（`--spec 2`）只在贪心请求下生效且收益约 +2 tok/s，默认采样会自动回退反而更慢，不建议开启。
- 首个请求受加载/预热影响（82–118 tok/s），稳态以第二、三次请求为准。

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
