# ms-upload-iq4xs：ModelScope 发布目录

本目录是 `dx20250915/Xing4.0-29B-A4B` 在 ModelScope 上的发布产物（IQ4_XS 版本）。
目录里的 `README.md` 是模型卡（ModelScope 页面正文），不是本目录的说明文档；本文件说明目录内容与发布方式。

## 文件清单

| 文件 | 大小 | 作用 | 进 git |
|---|---:|---|---|
| `README.md` | ~4 KB | ModelScope 模型卡（含 3090 / T4 实测性能） | 是 |
| `xing4_0-29b-iq4_xs.gguf` | 16,704,572,896 B（15.56 GiB） | IQ4_XS 量化权重，977 张量（450 个 IQ4_XS） | 否（超 GitHub 限制） |
| `xing4_0-29b-iq4_xs.gguf.sha256` | 90 B | 权重校验和 | 是 |
| `vocab.json` | 2.4 MB | SentencePiece 词表 | 否（仅发布） |
| `scores.json` | 1.3 MB | SentencePiece 分数 | 否（仅发布） |
| `token_type.json` | 384 KB | SentencePiece token 类型 | 否（仅发布） |
| `tokenizer.json` | 351 B | `model: "spm"`，serve 据此走 SentencePiece 分支 | 否（仅发布） |
| `chat_template.jinja` | 3.7 KB | 聊天模板（Xing4 工具调用/思考格式） | 否（仅发布） |
| `configuration.json` | 74 B | ModelScope 任务配置（pytorch / text-generation） | 否（仅发布） |
| `PUBLISHING.md` | 本文件 | 目录说明 | 是 |

权重 SHA-256：

```text
d1f76f1a6f05f4e124b924bb328201c7131717726408b6421a8cc00a05927956
```

## 文件来源与一致性

- GGUF：由原仓库 BF16 safetensors 直接量化，非 Q6_K/FP16 再量化。
- tokenizer 五个文件同时存在于模型仓库；与 `terminal/tools/strata_tokenizer.py` 从 GGUF 提取的 pack 逐文件核对：
  `vocab.json`、`scores.json`、`token_type.json`、`chat_template.jinja` 完全一致，
  `tokenizer.json` 仅换行/缩进不同（语义一致）。两者任选其一即可部署。
- 部署与性能复现步骤见仓库 `docs/XING4_WINDOWS_DEPLOY_2026-12-24.md`。

## 发布到 ModelScope

```bash
# 首次上传（在仓库根目录执行；先把 gguf 放到本目录）
.venv/Scripts/modelscope.exe upload dx20250915/Xing4.0-29B-A4B ./ms-upload-iq4xs \
  --repo-type model --commit-message "Xing4.0-29B-A4B IQ4_XS: RTX 3090 numbers"
```

- 模型卡内容就是 `README.md`；修改页面展示只改它。
- 上传会包含目录里的 GGUF；模型卡更新可以只传 `README.md` 单个文件（`modelscope upload ... README.md` 语法按 CLI `--help`）。

## 版本控制规则

- 只有 `README.md`、`PUBLISHING.md`、`xing4_0-29b-iq4_xs.gguf.sha256` 进 git。
- 其余文件（16.7 GB GGUF、tokenizer 文件、`chat_template.jinja`、`configuration.json`）只用于 ModelScope 发布，已在 `.gitignore` 中排除。
- `.staging/`（本地测试脚本、请求样例、评测结果、日志）已被忽略，不属于发布产物。

## 重新生成

```bash
# tokenizer pack（只有 GGUF、没有现成 tokenizer 文件时）
.venv/Scripts/python.exe terminal/tools/strata_tokenizer.py \
  --gguf ms-upload-iq4xs/xing4_0-29b-iq4_xs.gguf \
  --out  ms-upload-iq4xs/tokenizer --check
```

注意：本目录直接使用仓库自带的 tokenizer 文件，无需重复生成。
