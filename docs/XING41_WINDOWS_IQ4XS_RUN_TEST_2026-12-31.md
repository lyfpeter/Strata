# Xing4.1-Preview（IQ4_XS + Q6_K Dense）Windows 本机运行测试报告

- 日期：2026-12-31
- 任务：用 `D:\liyf\strata-github`（Strata 源码）在本机运行
  `D:\liyf\hf-upload-xing41-iq4xs-q6k-dense\x41-preview-iq4xs-q6k-dense.gguf`，
  验证可行性并实测性能
- 结论：**可以跑**。编译 dsv41 引擎 → 生成 tokenizer → 以 `--mmap-experts on` 启动，
  服务已在 `0.0.0.0:8196` 验证通过（OpenAI/Anthropic 兼容 API + 网页），
  中文/英文/推理输出正确
- **性能优化追加（同日）**：定位到默认跑在满 8 专家档（48 GB VRAM 超过 faster-mode 16 GiB
  阈值），显式 `--experts 5` 后 decode 从 ~2.7 提升到 **4.2–5.8 tok/s（+50–90%）**，质量抽查
  无感差；详见 §5.5 优化记录

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| OS | Windows 11 Pro China Only 10.0.26200 |
| CPU | Intel Core i9-14900K（24 核 / 32 线程） |
| GPU | 2× NVIDIA GeForce RTX 4090（每卡 24 GB，驱动 32.0.16.2101） |
| RAM | 128 GiB（测试前空闲约 126 GB） |
| 磁盘 | D: KIOXIA EXCERIA PLUS G3 NVMe，剩余约 580 GB |
| CUDA | Toolkit 13.5.79 |
| 编译器 | MSVC 19.44（VS2022 BuildTools）+ CMake 4.5.2 + Ninja（VS 自带） |
| Python | `D:\liyf\strata-github\.venv`（terminal/requirements.txt） |

## 2. 模型文件

`hf-upload-xing41-iq4xs-q6k-dense`（实测解析 GGUF 头）：

| 项 | 值 |
|---|---|
| 文件 | `x41-preview-iq4xs-q6k-dense.gguf`，153,457,806,848 字节（142.92 GiB），GGUF v3 |
| arch / variant | `general.architecture = deepseek41`，`deepseek41.variant = 1`（Xing4.1 = DeepSeek-V3.2 语义） |
| 结构 | 46 层（前 3 层 dense）+ 256 路由专家 top-8 + 1 共享专家；1M 原生上下文（本次限 32K） |
| 张量构成 | 955 张量：路由专家 3D 张量 IQ4_XS 126 个（133.88 GiB）；dense Q6_K 323 个（5.69 GiB）；BF16 186 个（2.77 GiB）；F32 320 个（0.17 GiB） |
| 分层要点 | 134 GiB 路由专家（IQ4_XS）+ 约 8.6 GiB dense 权重；dense 部分全部驻 GPU |

## 3. 适配过程（与默认路径的差异）

### 3.1 引擎选择与编译

- 现有 `engine/build/cuda-compile/strata.exe` 是 **Xing4.0 专用**（sm_86、`STRATA_BUILD_DSV41` 未开），不能加载本模型；
- 新建构建目录 `engine/build/x41-cuda`，参数：
  `-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_BUILD_XING4_0=OFF -DCMAKE_CUDA_ARCHITECTURES=89-real`（Ninja，vcvars64 环境）；
- 41/41 目标编译通过（数分钟，仅既有告警），产物 `engine/build/x41-cuda/strata-dsv41.exe`；
- 备注：CUDA 13.5 + MSVC 下本次无需 Xing4.0 文档提过的 `-Xcompiler=/Zc:preprocessor`。

### 3.2 tokenizer

- 模型目录只有 HF 版 `tokenizer.json`（Xing4.1 新词表，非 SentencePiece 直读）；
- 用 `terminal/tools/strata_tokenizer.py` 的 `extract_hf(model_dir, model_dir, pre="deepseek-v3")`
  生成 `tokenizer/`（vocab.json、merges.txt、token_type.json 等，vocab 131072）。

### 3.3 关键坑：必须 `--mmap-experts on`

- 症状：默认（auto）下引擎判定 108.8 GB 专家"装得进"118.9 GB 可用 RAM，
  尝试加载时把专家复制进 RAM，本机报
  `maya-ds4: copying the CPU lane's experts from the model's files failed` 退出；
- 原因：本机 128 GiB RAM 容不下全部 134 GiB 专家（T4 容器是 503 GiB RAM 全驻）；Windows 下
  auto-copy 路径失败的原因未深挖（commit 限额内未定位）；
- 解决：启动参数加 `--mmap-experts on`——专家就地映射模型文件，页缓存 + 引擎
  115.3 GB RAM store 按需缓存，加载 <1 分钟。

### 3.4 运行配置

`D:/liyf/hf-upload-xing41-iq4xs-q6k-dense/run-x41.json`：

```json
"args": ["--model", "D:/liyf/hf-upload-xing41-iq4xs-q6k-dense/x41-preview-iq4xs-q6k-dense.gguf",
         "--max-context", "32768", "--mmap-experts", "on",
         "--suffix-lookahead", "on", "--experts", "5"]
```

`"arch": "deepseek41"`、`"drafting": "off"`、`"port": 8196`；
tokenizer 指向 `tokenizer/` 子目录。

## 4. 运行时布局（引擎日志实测）

| 项 | 值 |
|---|---|
| GPU 切分 | 层切分：CUDA0 层 [0,23]、CUDA1 层 [24,44]+head |
| GPU 常驻专家 | 1300 + 1351 = 2651 / 10752 专家槽（两卡各约 4.4 GB 权重 + 18 GB 专家） |
| CPU lane | 8101 个专家就地读文件（108.5 GB），24 线程 |
| RAM store | 115.3 GB 按需缓存（跑热后 RAM 仅剩约 11 GB 空闲） |
| KV | fp4，32768 token 常驻 |
| 路由 | 默认 6/8 专家激活（faster mode）；`--experts 8` 可满质量（更慢） |

## 5. 性能实测（temperature=0，thinking off）

### 5.1 解码（短 prompt，热态）

| 轮次 | 生成 token | 生成 tok/s | CPU lane 专家占比 |
|---|---|---|---|
| 冷启首请求 | 346 | 3.43 | 51.6% |
| 短中文（鸡兔同笼） | 62 | 3.13–4.34 | 52–55% |
| 短英文（~80 词作文） | 80 | 3.72 | 54.1% |
| 计数任务 | 64 | 4.22 / 4.71 | 54–55% |
| 长 prompt 后续问 | 48 | 4.64 / 4.74 | 56.6% |

**热态 decode 稳态 3.4–4.7 tok/s。**

### 5.2 TTFT / prefill

| 场景 | 结果 |
|---|---|
| 短 prompt（11–29 tok） | 0.5–3.8 s；偶发 7–12 s（页缓存冷，需从盘读专家） |
| 前缀缓存命中 | 18/19 tok 复用，prefill 仅 148 ms（同 prompt 未命中时 11.5 s） |
| 长 prompt 2264 tok | 233 s ≈ **9.7 tok/s**（total 243 s 完成预填充 + 48 token 生成） |

### 5.3 输出质量抽查

- 鸡兔同笼（35 头 94 脚）：答"鸡 23、兔 12"，带正确方程过程 ✓
- Count 1–20 + 素数解释：计数完全正确，素数表述正常 ✓
- 中/英文行文流畅，无乱码、无重复退化 ✓

（greedy 逐 token 重复性未在本轮验证；仓库 RSI 看板记录官方档三次 md5 一致。）

### 5.4 与参照档对比

| 部署 | decode | 长 prompt |
|---|---|---|
| 官方 T4 容器（503G RAM 全驻专家，e5 档） | 3.1–4.2 tok/s | 4.3K TTFT 863 s（≈5 tok/s） |
| **本机（mmap 就地读 + RAM store）** | **3.4–4.7 tok/s** | **9.7 tok/s** |
| Xing4.0-29B（RTX 3090，参照） | 47–64 tok/s | 4K prompt TTFT 10 s |

结论：本机 decode 与"全驻 RAM"档基本持平（CPU lane 计算是同瓶颈，读盘大多被 RAM store
与预取掩盖），prefill 反而快一倍；但与 29B 的 Xing4.0 相差一个量级——285B 每激活 17B，
约 55% 专家在 CPU lane 是结构性代价，非配置问题。

### 5.5 性能优化记录（A/B 实测，2026-12-31 追加）

**根因定位**：`experts_per_word` 的 faster mode 只在 VRAM ≤ 16 GiB 时自动降为 5 专家
（`ds4_experts_rule.hpp:30` kFasterModeVramMax）。本机 2×24 GB = 48 GB 超阈值，默认按
**满 8 专家（--experts 8）** 跑——而 T4 容器档（15.6 GB）自动是 e5。即本机基线一直在跑
"满质量慢档"。

A/B 测试口径：同三条 greedy 锚点（中文模拟器设计 / 英文计数 / 鸡兔同笼推理，
与 RSI 看板 v1 锚点同源），temperature=0，warmup 后计时，报告 生成 token/总墙钟：

| 臂 | 配置 | 锚点 tok/s（按条） | 汇总 tok/s |
|---|---|---|---|
| A | suffix on + `--cpu-threads 24`（=基线默认） | 2.26 / 2.69 / 3.19 | 2.75 |
| B | suffix on + `--cpu-threads 32` | 2.42 / 2.77 / 2.91 | 2.71 |
| C | suffix on + `STRATA_DS4_CPU_LANE=pcores`（8 P 核线程） | 2.41 / 2.60 / 3.11 | 2.77 |
| **D** | **suffix on + `--experts 5`** | **3.31 / 3.49 / 5.44** | **4.20** |

结论：

1. **`--experts 5` 是唯一显著项（+53%）**：CPU lane 计算量近似随每 token 激活专家数线性。
   质量抽查（鸡兔同笼答案正确、英文计数全对、快排代码正常）无感差；上游口径 e5 vs e8
   KL≈0.03，接受分布偏移即可用。
2. **线程配置无收益**：`--cpu-threads 24/32` 与 pcores 8 线程几乎相同（2.71–2.77）——
   说明 lane 不是线程数瓶颈，而是**每专家计算 + PCIe/DDR 带宽**瓶颈（482 token 里 CPU lane
   一直占 ~50–60% 专家）。默认 auto（tune_lane 实测选 cores 24 线程）已是最优。
3. **suffix-lookahead**：greedy 下生效，配合 e5 后短问稳态达 **8–9 tok/s**（前缀缓存热 +
   专家池热时）；但长生成（150–250 token）中接受摊薄有限，汇总值中未单独拆分。
4. 每次重启冷启都 <1 分钟（mmap 模式无 20 分钟复制），A/B 成本低。

**当前常驻配置（已写入 run-x41.json）**：
`--mmap-experts on --suffix-lookahead on --experts 5`，env 留空。
热态实测：decode 4.2–5.8 tok/s（长生成）、8–9 tok/s（短问稳态 + 前缀热），
prefill 3.9–11.4 tok/s（短 prompt）。

未采纳/待办：

- `--experts 4`（预估再 +10–15%）：质量风险更高，需先做更全的质量评估，暂不默认；
- `--ssd-cache` 显式配额：当前 auto（115.3 GB）已吃满可用 RAM（空闲 0.5 GB），无提升空间；
- suffix 的 accepted% 统计需引擎退出时 stderr 才打印，本轮未采集；
- Step E（Q1/Q2 低 bpw 专家量化 + AVX-512 专用 kernel，i9-14900K 无 AVX-512（Raptor Lake
  砍掉，仅 E 核也无），实际只有 AVX2/VNNI 路径，收益存疑）：天级投入，暂缓。

## 6. 已知限制

1. **长 prompt 慢**：v32（Xing4.1）多 token 路径走 16-token window，chunked prefill 仓库
   验证未通过不可启用（T4 上 CUDA 崩溃，见 XING41_CHUNK_PREFILL_VALIDATION_2026-12-27）。
   长文档输入按 9.7 tok/s 估算：8K ≈ 14 分钟、32K ≈ 55 分钟，不实用。
2. **MTP/投机解码不可用**：MTP 层 45 需 DSpark 元数据，Xing4.1 GGUF 没有；
   DSpark 因成本账自动拒绝（140 GiB 专家 vs 48 GB VRAM）。
3. **`--experts 8`（满激活）会更慢**（官方 e5 vs e8：3.1–4.0 vs 2.0–2.2 tok/s），
   default 6 专家已有约 KL≈0.03 分布偏移（上游口径）。
4. **nvidia-smi 不在 PATH**（不影响运行；监控可看 `:8196/metrics`）。
5. 服务无 API Key 即对局域网开放（需防火墙放行后）；加鉴权在 run-x41.json env 加
   `STRATA_API_KEY`。

## 7. 服务访问与运维

- 启动（已常驻配置）：
  ```
  cd D:\liyf\strata-github\terminal
  ..\.venv\Scripts\python.exe strata.py serve --profile D:\liyf\hf-upload-xing41-iq4xs-q6k-dense\run-x41.json --port 8196 --host 0.0.0.0
  ```
- 地址：本机 `http://127.0.0.1:8196/`；局域网 `http://10.2.103.40:8196/`
  （防火墙放行 8196 后生效，**此步需管理员手动执行**：
  `netsh advfirewall firewall add rule name="Strata 8196" dir=in action=allow protocol=TCP localport=8196`）
- API：`/v1/chat/completions`（OpenAI）、`/v1/messages`（Anthropic）、`/health`、`/v1/models`、`/metrics`
- 请求要点：中文用 `--data-binary @file.json`（控制台 GBK）；`chat_template_kwargs.enable_thinking=false`
  关闭思考模式；模型名 `xing4.1-preview-iq4xs-q6k-dense`
- 停止：
  ```
  PID=$(netstat -ano | grep ":8196" | grep -i listen | awk '{print $5}' | head -1)
  PARENT=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"ProcessId=$PID\").ParentProcessId")
  taskkill //F //T //PID $PARENT
  ```

## 8. 本次产出清单

| 产物 | 路径 |
|---|---|
| 引擎二进制 | `D:\liyf\strata-github\engine\build\x41-cuda\strata-dsv41.exe` |
| serve tokenizer pack | `D:\liyf\hf-upload-xing41-iq4xs-q6k-dense\tokenizer\` |
| 运行 profile | `D:\liyf\hf-upload-xing41-iq4xs-q6k-dense\run-x41.json` |
| 引擎/服务日志 | `D:\liyf\hf-upload-xing41-iq4xs-q6k-dense\serve.log` |
| 基准脚本 | `%TEMP%\x41_bench.py` / 结果 `x41_bench_results.txt` |
| 对话测试脚本 | `%TEMP%\x41_chat2.py` |
