# Xing4.0-29B-A4B 在 Windows 上的部署文档

- 日期：2026-12-24
- 主机：Windows 11 Pro，单卡 NVIDIA RTX 3090 24GB（sm_86）
- 软件：CUDA Toolkit 13.3、VS2022 Build Tools（C++ 工作负载）、CMake 4.4、Ninja
- 仓库：`D:\lyf\strata-github`（Strata 源码）
- 模型：ModelScope `dx20250915/Xing4.0-29B-A4B` 的 `xing4_0-29b-iq4_xs.gguf`
  - 大小 16,704,572,896 字节（15.56 GiB），977 张量（450 个 IQ4_XS）
  - SHA-256：`d1f76f1a6f05f4e124b924bb328201c7131717726408b6421a8cc00a05927956`
- 服务：OpenAI / Anthropic 兼容，`http://0.0.0.0:8096`（局域网 `http://10.2.103.34:8096`）

---

## 1. 制品与目录

| 用途 | 路径 |
|---|---|
| 权重 | `D:/lyf/models/Xing4.0-29B-A4B/xing4_0-29b-iq4_xs.gguf` |
| tokenizer pack | `D:/lyf/models/Xing4.0-29B-A4B/xing4-pack/tokenizer` |
| 运行配置 | `D:/lyf/models/Xing4.0-29B-A4B/run-xing4.json` |
| 引擎二进制 | `D:/lyf/strata-github/engine/build/cuda-compile/strata.exe` |
| 引擎日志 | `D:/lyf/models/Xing4.0-29B-A4B/serve.log` |
| 服务控制台日志 | `D:/lyf/models/Xing4.0-29B-A4B/serve-console.log` / `serve-console.err.log` |
| Python venv | `D:/lyf/strata-github/.venv` |

---

## 2. 部署步骤

### 2.1 获取源码

本机的源码位于 `D:\lyf\strata-github`，当前分支 `xing4-family`（Xing4 家族支持在这个分支上，`main` 不一定包含）。

从零获取：

```bash
git clone -b xing4-family https://code.srdcloud.cn/AgenticAI/strata-github.git D:/lyf/strata-github
```

- 研发云仓库需要登录凭据；已经有源码目录的直接跳过。
- 确认拿到 Xing4 家族提交：

```bash
cd D:/lyf/strata-github
git log --oneline -1     # 应看到 "[Engine] Xing4.0-29B-A4B: the fifth family ..."
```

### 2.2 释放显存

Docker Desktop 的 WSL2 虚拟机（`vmwp.exe`）会占用约 13–14 GB 显存，大模型加载前必须停掉：

```bash
docker desktop stop
```

- 只执行 `wsl --shutdown` 不够：Docker Desktop 前端仍在时会自动重启 WSL VM。
- 已停的容器均为 `restart=always`，重新打开 Docker Desktop 后会自动恢复。
- 释放后空闲显存约 23 GB。

### 2.3 安装 Python 与依赖

```bash
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements --silent
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r terminal/requirements.txt modelscope
```

- 注：系统里只有 Windows Store 的 `python.exe` 别名时无法直接使用（退出码 49），需装真实 Python。

### 2.4 下载模型（ModelScope）

```bash
.venv/Scripts/modelscope.exe download --model dx20250915/Xing4.0-29B-A4B \
  --include "xing4_0-29b-iq4_xs.gguf" "*.sha256" \
  --local-dir D:/lyf/models/Xing4.0-29B-A4B
```

校验（需与模型 README 一致）：

```bash
certutil -hashfile "D:\lyf\models\Xing4.0-29B-A4B\xing4_0-29b-iq4_xs.gguf" SHA256
# d1f76f1a6f05f4e124b924bb328201c7131717726408b6421a8cc00a05927956
```

### 2.5 生成 SentencePiece tokenizer pack

```bash
.venv/Scripts/python.exe terminal/tools/strata_tokenizer.py \
  --gguf D:/lyf/models/Xing4.0-29B-A4B/xing4_0-29b-iq4_xs.gguf \
  --out  D:/lyf/models/Xing4.0-29B-A4B/xing4-pack --check
```

成功输出：

```text
tokenizer/: SentencePiece, vocab 131072, pre spm, specials {...}
round trip: 16 strings, 0 failed
```

如果下载模型时一并取了仓库自带的 tokenizer 五个文件（`vocab.json`、`scores.json`、`token_type.json`、`tokenizer.json`、`chat_template.jinja`），可跳过本步，直接把配置里的 `tokenizer` 指向那个目录；两者内容已核对一致。

### 2.6 编译引擎

必须在 VS 环境里执行（批处理示例）：

```bat
@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d D:\lyf\strata-github\engine
cmake --preset cuda-compile ^
  -DCMAKE_CUDA_ARCHITECTURES=86-real ^
  -DSTRATA_BUILD_HY4_FLASH=OFF ^
  -DSTRATA_BUILD_XING4_0=ON ^
  -DCMAKE_CUDA_FLAGS="-Xcompiler=/Zc:preprocessor"
if errorlevel 1 exit /b 1
cmake --build build/cuda-compile --target strata -j 12
```

三个必要点：

1. **`STRATA_BUILD_HY4_FLASH=OFF`**：预设默认同时编 Hy4-Flash，不需要且会引入额外编译问题；Xing4 显式打开。
2. **`-Xcompiler=/Zc:preprocessor`**：CUDA 13.3 的 CCCL 在 MSVC 传统预处理器下 `fatal error C1189`，必须启用标准预处理器。
3. **`86-real`**：只为本机 sm_86 编译，避免预设里 89 等多余架构拖长构建。

产物：`engine/build/cuda-compile/strata.exe`（约 63 MB）。

### 2.7 运行配置

`D:/lyf/models/Xing4.0-29B-A4B/run-xing4.json`：

```json
{
  "exe": "D:/lyf/strata-github/engine/build/cuda-compile/strata.exe",
  "args": ["--native", "D:/lyf/models/Xing4.0-29B-A4B/xing4_0-29b-iq4_xs.gguf",
           "--context", "32768", "--chunk", "2048",
           "--expert-cache-slots", "64"],
  "cwd": "D:/lyf/strata-github/terminal",
  "env": {
    "STRATA_XING4_TOKEN_EMBD_HOST": "1",
    "STRATA_XING4_CACHE_POLICY": "global",
    "STRATA_XING4_CACHE_PROFILE": "1",
    "STRATA_XING4_OVERLAP": "1",
    "STRATA_XING4_KV": "f16",
    "STRATA_XING4_IQ4XS_DECODE": "fast",
    "STRATA_XING4_ATTN_SPLIT_LIVE": "1",
    "STRATA_XING4_REQ_POOL": "1",
    "STRATA_XING4_GPU_SAMPLE": "1"
  },
  "tokenizer": "D:/lyf/models/Xing4.0-29B-A4B/xing4-pack/tokenizer",
  "model_name": "xing4-29b-a4b-iq4_xs",
  "arch": "xing4_0",
  "log": "D:/lyf/models/Xing4.0-29B-A4B/serve.log",
  "lib_dirs": [],
  "port": 8096,
  "engine_silence_s": 1800,
  "drafting": "off",
  "parallel": 1,
  "gpu": 0
}
```

各参数的理由：

| 参数 | 取值 | 理由 |
|---|---|---|
| `--expert-cache-slots` | 64 | 全部 64 个路由专家每层常驻（约 13.6 GB）。自动值有 bug（见 §6），24 GB 卡只会给 32 |
| `--chunk` | 2048 | 预填充明显加速；4K prompt TTFT 从 39.9 s（chunk 64）降到 10.1 s |
| `--context` | 32768 | 32K 上下文，KV f16 约占 1.5 GB |
| `KV=f16` | 开 | 启用 sm_80+ 张量核 MLA 路径 |
| `GPU_SAMPLE=1` | 开 | 采样从 CPU 搬到 GPU，解码约 40 → 60 tok/s |
| `CACHE_POLICY=global` + `CACHE_PROFILE=1` | 开 | 全局专家池 + 固定槽位，与官方 T4 速度档一致 |
| `TOKEN_EMBD_HOST=1` | 开 | token embedding 放 pinned host 内存，节省显存 |
| `IQ4XS_DECODE=fast`、`ATTN_SPLIT_LIVE`、`REQ_POOL`、`OVERLAP` | 开 | IQ4_XS 快速解码与请求缓冲池优化 |

### 2.8 启动服务

前台：

```bash
cd D:/lyf/strata-github/terminal
../.venv/Scripts/python.exe -m serve.server --engine strata \
  --config D:/lyf/models/Xing4.0-29B-A4B/run-xing4.json \
  --port 8096 --host 0.0.0.0
```

独立常驻（无窗口，不随终端退出）：

```powershell
Start-Process -FilePath 'D:\lyf\strata-github\.venv\Scripts\python.exe' `
  -ArgumentList '-m','serve.server','--engine','strata','--config','D:/lyf/models/Xing4.0-29B-A4B/run-xing4.json','--port','8096','--host','0.0.0.0' `
  -WorkingDirectory 'D:\lyf\strata-github\terminal' -WindowStyle Hidden `
  -RedirectStandardOutput 'D:\lyf\models\Xing4.0-29B-A4B\serve-console.log' `
  -RedirectStandardError  'D:\lyf\models\Xing4.0-29B-A4B\serve-console.err.log'
```

就绪标志：日志出现 `ready: http://127.0.0.1:8096/v1`，`/health` 返回 `loaded: true`。引擎加载约 25–40 s（权重在页缓存时）。

### 2.9 防火墙（远程访问）

服务已绑定 `0.0.0.0`，但 Windows 默认拦截入站。以管理员身份执行：

```bat
netsh advfirewall firewall add rule name="Strata 8096" dir=in action=allow protocol=TCP localport=8096
```

撤销：

```bat
netsh advfirewall firewall delete rule name="Strata 8096"
```

---

## 3. 验证

```bash
curl http://127.0.0.1:8096/health
curl http://127.0.0.1:8096/v1/models
```

对话（注意 Windows 控制台是 GBK，中文请求体请写文件后用 `--data-binary @file.json`，否则会报 UTF-8 解码错误）：

```json
{
  "model": "xing4-29b-a4b-iq4_xs",
  "messages": [{"role": "user", "content": "用一句话解释什么是机器学习。"}],
  "max_tokens": 128,
  "stream": false,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

```bash
curl -s http://127.0.0.1:8096/v1/chat/completions \
  -H "Content-Type: application/json" --data-binary @req.json
```

Anthropic 接口：`POST /v1/messages`，加 `anthropic-version: 2023-06-01` 头。

---

## 4. 实测性能（RTX 3090，热态）

| 指标 | 结果 |
|---|---|
| 短输出解码 | 52–64 tok/s（ITL 15.6–19.2 ms） |
| 长输出解码（~200 token） | 51–60 tok/s |
| 短问 TTFT | 0.02–0.26 s（前缀缓存命中后 20 ms 级） |
| 4K prompt | TTFT 10.1 s，预填充 406 tok/s |
| 8K prompt | TTFT 20.1 s，预填充 406 tok/s |
| 16K prompt | TTFT 47.1 s，预填充 347 tok/s |
| 显存 | 约 19.7 GB 已用 / 4.6 GB 空闲 |
| 温度/频率 | 约 64 °C，SM 约 1.9 GHz |

参考：官方在 Tesla T4 上同模型为解码 46–47 tok/s、4.2K 预填充 21.4 tok/s（TTFT 约 186 s）。
前缀缓存有效：相同前缀的追问只预填充新增部分。

预热建议：服务启动后的第一个请求会做专家换入，首请求可能慢 0.3–3 s；压测前先发一条短请求热身。

---

### MTP 投机解码（实测：不建议开启）

引擎支持 `--spec N`（MTP 草稿块），但本机实测是净损失：

- 引擎直测（贪心、chunk 2048、64 槽、CPU 采样），生成 64 token：
  `--spec 0` 2658 ms（24.1 tok/s）、`--spec 1` 2543 ms（25.2 tok/s，接受率 100%）、
  `--spec 2` 2335 ms（27.4 tok/s，接受率 97.7%，随机 token 序列，接受率不代表真实文本）。
- serve + GPU 采样时普通解码已约 60 tok/s，而 MTP verify 每轮 77–102 ms，折合约 26–30 tok/s，明显更慢。
- 另外 serve 的对话前缀复用会让引擎的 `reused > 0`，而源码里 spec 只在 `reused == 0` 时启用，实际请求大多用不上。

结论：`run-xing4.json` 不写 `--spec`，保持关闭。

### 256K 上下文（可用，有代价）

模型原生 256K（YaRN x64），另备一份配置 `run-xing4-256k.json`：

- `--context 262144`、KV `f16`（约 11.25 GB）、`--expert-cache-slots 34`、`--chunk 1024`
- `/health` 返回 `max_context: 262144`；显存约 22.7 GB 已用、1.6 GB 空闲
- 实测：16K prompt TTFT 57.3 s（285 tok/s），32K prompt TTFT 142.5 s（229 tok/s），短问热态解码 34–36 tok/s
- 解码比 32K 配置（60+ tok/s）低，原因是常驻 256K KV、专家槽只有 34、长上下文的 split 规划更大；需要长上下文时再切换

切换方式：把启动命令里的 `--config` 换成 `run-xing4-256k.json` 后重启即可。

## 5. 日常运维

```bash
# 查看是否监听
netstat -ano | grep LISTEN | grep ":8096"

# 查看引擎状态
curl -s http://127.0.0.1:8096/health

# 停止（杀 python 与其引擎子进程）
SPID=$(netstat -ano | grep LISTEN | grep ":8096" | awk '{print $5}' | head -1)
PARENT=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"ProcessId=$SPID\").ParentProcessId")
taskkill //F //T //PID $PARENT
```

修改上下文/端口/槽数：改 `run-xing4.json` 后重启服务即可。

### 语义注意事项

- **思考模式默认开启**（与官方模板一致）。不想看思考过程的客户端传
  `"chat_template_kwargs": {"enable_thinking": false}`；否则小 `max_tokens` 可能全部消耗在 reasoning 上。
- 单请求串行（`parallel: 1`），并发请求排队。
- 当前未设 API Key，绑定 `0.0.0.0` 后同网段可直接调用。需要鉴权时在配置 `env` 中加
  `"STRATA_API_KEY": "<key>"`（或启动加 `--api-key`），客户端用 `Authorization: Bearer <key>` 或 `x-api-key`。

---

## 6. 已知问题

1. **自动专家槽位偏小（源码 bug）**
   `engine/src/xing4_gguf/forward.cu` 调用 `auto_expert_cache_slots` 时，传入的 `slot_bytes_total` 已是所有层单槽字节之和，
   函数内部又乘了一次 `routed_layers`，导致自动值只有 32 槽（24 GB 卡本可 64 槽）。
   规避：显式 `--expert-cache-slots 64`。未改源码。

2. **CUDA 13.3 + MSVC**：如重新配置时忘了 `-Xcompiler=/Zc:preprocessor`，会在
   `vision_gguf.cu` / `gpu_sampler.cu` 报 `fatal error C1189`（CCCL 要求标准预处理器）。

3. **`wsl --shutdown` 不能长期释放显存**：Docker Desktop 前端会重启 WSL VM，必须 `docker desktop stop`。

4. **控制台中文乱码**：Windows 控制台代码页 936 会让 Python/curl 输出中的中文显示为乱码，文件内容本身是 UTF-8；
   用 `--data-binary @file` 发请求，用 Python 读响应文件核对。

---

## 7. 一键复现清单

1. 获取源码：`git clone -b xing4-family https://code.srdcloud.cn/AgenticAI/strata-github.git`
2. `docker desktop stop`
3. 安装 Python 3.12，建 `.venv`，装 `terminal/requirements.txt` 和 `modelscope`
4. `modelscope download` 指定 GGUF，核对 SHA-256
5. `strata_tokenizer.py` 生成 `xing4-pack`
6. `cmake --preset cuda-compile`（86-real、HY4 OFF、XING4 ON、`/Zc:preprocessor`）→ `--target strata`
7. 写 `run-xing4.json`
8. `python -m serve.server --engine strata --config ... --host 0.0.0.0 --port 8096`
9. `/health`、`/v1/models`、一次对话验证
10. （远程）放行防火墙 8096；（安全）设置 API Key
