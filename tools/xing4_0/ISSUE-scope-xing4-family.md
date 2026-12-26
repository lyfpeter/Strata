# Issue 草稿（先提这个，拿到 scope 认可后再开 PR）

提交入口：https://github.com/Niko1221/Strata/issues/new?template=feature_request.yml

**Title:** `[Engine] Xing4.0-29B-A4B as a new model family — scope agreement for the PR`

**Area:** `[Engine]`

**Model / Engine Family:** Other

---

## What do you want to do?

Add **XingChen Xing4.0-29B-A4B** (a 29B MoE with ~4B active parameters per token: 40 trunk blocks of MLA attention, 64 routed experts with top-4 routing, one shared expert, hyper-connections, IQ4_XS/Q4_K/Q6_K GGUF quantizations, 131k vocabulary) as a new model family on its own engine copy, `engine/src/xing4_gguf`, following the repo's one-family-one-directory layout (like hy4flash_gguf, no shared sources).

**Why it is wanted:** the model exists only as HF / GGUF weights with no Strata path today; a `strata launch --family xing4-29b-a4b` that sets it up and serves it brings another strong MoE to Strata's supported list. The work is complete and measured on a Tesla T4: decode 47-49 tok/s greedy / 46-49 sampled (device sampler — a sampled request otherwise sorts the 131k-vocabulary candidate list on one host core at ~20 ms a token), 3.9K-token prompt TTFT ~7 s cold (the global expert pool is lent to long prompts and restored before decode).

**The PR it needs:** ~160 files / +32k lines (engine, serve integration, converter + quantization tools, tests and reports). That is over the 15-file / 600-line line, so per CONTRIBUTING.md this issue asks for the scope agreement first. Happy to split if the maintainers prefer (engine core first, then serve integration, then tools) — a single PR keeps the family coherent, and nothing outside the new family's own files is touched beyond the named-family registration points (setup.py lists, launch settings, model scan, MCP).

## What do you do today instead?

Nothing works: an Xing4 GGUF fails GGUF preflight (`unsupported_architecture`).

---

# PR Body 草稿（scope 认可后，按模板逐字填）

Title: `[Engine] Xing4.0-29B-A4B: the fifth family - engine, serve and tools`
Related: link this issue here once it exists.

---

## Problem and result

The XingChen Xing4.0-29B-A4B GGUF (29B MoE, ~4B active: 40 MLA blocks, 64 experts top-4, one shared expert, hyper-connections, SentencePiece tokenizer) had no Strata path: `strata launch` fails GGUF preflight with `unsupported_architecture`. After this PR, `--family xing4-29b-a4b` sets up and serves the official Q6_K GGUF (NVIDIA CUDA) on a clean-room engine copy under `engine/src/xing4_gguf`, and the same family runs through the OpenAI/Anthropic API, the web page and `strata launch`.

Measured on Tesla T4 15 GiB (IQ4_XS from the included HF→GGUF converter, 56-slot global expert pool, KV q8_0, 32K context), same-day runs: decode 47-49 tok/s greedy and 46-49 tok/s sampled (device sampler), 34-41 tok/s with thinking on; a 3.9K-token prompt TTFT ~7 s cold / ~34 ms cached (the long-prompt path borrows the global expert pool and restores it before decode); before this PR a sampled request decoded at 23-26 tok/s because the host sampler sorted the full 131k-vocabulary candidate list on one core (~20 ms a token).

## Related discussion

<this issue's URL — the scope agreement for the >15-file family PR>

## Scope and cleanroom

Single area: the new `xing4_gguf` engine family (`engine/src/xing4_gguf`, `engine/include/strata/xing4_gguf`, `engine/cmake/xing4_gguf.cmake`, its tests under `engine/tests/xing4_gguf`) plus exactly the existing registration points a new family must touch: `terminal/serve` (xing4_kind/xing4_dialect, server wiring, MODEL_CARD_SAMPLING), `terminal/strata_control` (xing4_family, model scan/custom models lists), `terminal/setup.py` family lists, `terminal/strata_cli/launch` (settings/runner), `terminal/tools` (xing4_convert/xing4_quant, strata_mcp size tables), the settings register, and family docs/reports. No unrelated engine is touched.

Cleanroom: `python tools/check_no_ggml.py --sources` and `python tools/check_no_mmq.py <binary>` pass on the tree (the quant encoders are line-for-line ports of the vendored ggml reference encoders — written against `engine/third_party/strata-ggml`'s own published reference, which is the repo's vendored clean-room source, hash-locked in test_xing4_quant.py; no llama.cpp, no copied codebooks from third parties, no MITNC-1.0).

AI assistance: large parts of the code and this text were prepared with an AI coding agent; I have read every changed line, can answer review questions on it, and ran every check reported below myself.

## Approach

A self-contained engine copy after the hy4flash_gguf skeleton (no shared sources, per the repo's single-engine layout): GGUF loader with geometry guards; MLA attention with absorbed decode kernels and an opt-in unabsorbed tensor-core prompt path (`STRATA_XING4_MLA_PRE`); MoE with per-layer and global-pool expert caches, stage/prefetch pipelines and fused prompt kernels; hyper-connections (hc=4, Sinkhorn comb); one draft-block MTP behind `--spec`; long prompts borrow the global expert pool and restore it before decode; the serve protocol follows the house line protocol (READY/GEN/T/DONE plus mid-request STOP and `hold=N:ID`). The opt-in device sampler (`STRATA_XING4_GPU_SAMPLE=1`, CUDA-only, off by default) keeps the same filter order and splitmix64 draw sequence as the host sampler. Serve-side: the xing4 dialect and thinking parser, the card's sampling for requests that name none (greedy stays greedy), short answer-loop guards, and reasoning-loop recovery via the model's own `</think>` wrap-up. New behavior is opt-in or additive at registration points; the default path for existing families is unchanged.

No unrelated cleanup, no speculative abstractions; the pipeline scripts under `tools/xing4_0/pipeline/` are the family's own bring-up/measure tools, separated from production code.

## Validation

Commands run from the source checkout in the strata-dev container (Tesla T4 15 GiB, driver 575.57.08, CUDA 12.8, Ubuntu 22.04), candidate commits 00be71366 (squash) merged onto upstream main 7c98495a3 (now d16304fa6 on the PR branch).

**Passed:**

- `ctest --test-dir /tmp/xing4-cuda-build -R xing4` — 12/12 (8 host + 4 GPU cases: ihc/moe/layer/iq4_xs) on the T4, December 2026 runs (engine 0.1.81-era tree).
- `python tools/check` (container): cuda-compile, cmake-cpu, py-tests, docs steps pass on the merged tree.
- `python -m pytest serve/test_xing4_dialect.py serve/test_reasoning_loop_recovery.py serve/test_model_card_sampling.py serve/test_inkling_card_sampling_7092.py` — 64/64 on the merged tree (d16304fa6).
- `python -m pytest serve/test_server.py` — 515 passed, 13 failed; the 13 are pre-existing on a clean upstream checkout of the same tree (missing local `packs/.../merges.txt` fixture and known MaxTokens/RepeatStop environment failures), not introduced by this PR; re-verified on the unmodified baseline this morning.
- Same-seed parity, host sampler vs GPU sampler, `temperature=0.7 top_p=0.9 repetition_penalty=1.05`, seed 424242, 24/24 tokens identical (engine binary built from this tree).
- Real-GPU serving on the T4 (the `8096` fast profile): greedy smoke answers exact — counting sequence 1..30 token-by-token and 37*19 = 703 with thinking on; streaming and non-streaming OpenAI API, model-card sampling set (1.0/0.95/1.05).

**Failed:**

- `python tools/check`, host-test step: 3 failures (`STRATA_HARNESS_DIR` not configured here) — pre-existing on the baseline, unrelated to this PR.

**Not run:**

- HIP build (no ROCm on this machine; the CUDA-only parts are out of HIP compile, but the shared registration files are) — the repo's CI HIP compile must confirm; kept as Draft until then.
- Metal build (no macOS here) — the family is CUDA-only and refuses on Mac with a clear message, but the Metal CI step still needs to pass on the shared files.
- Golden-36 KLD/top-1: see Quality and parity.

## Quality and parity

Not run — the Golden-36 suite does not exist for this model (no BF16 baseline prompt set shipped for Xing4, and the maintainers' hardware does not include the reference runs). Equivalent evidence that was run and is stated above: the converter's tensor plan is checked name/shape/type against the official GGUF (977 tensors, 0 extra, 0 missing); the IQ4_XS/Q4_K/Q6_K encoders are byte-exact against the vendored ggml reference encoders with hash-locked test vectors; greedy smoke answers (counting, arithmetic) are exact; the GPU sampler matches the host sampler token-for-token on a fixed seed. Happy to run a Golden-36-style KLD/top-1 if the maintainers provide the harness for a new family, or to add the model to an existing numerics suite.

## Limits

- NVIDIA CUDA only in this release: the engine refuses on AMD/Intel/Metal with a clear sentence instead of running slowly or wrong; those backends are future work behind the same interface.
- One request at a time (`max_parallel` 1, said with a warning when `--parallel > 1`).
- The official GGUF path is verified; arbitrary fine-tuned/re-pruned Xing4 weights go through the included HF→GGUF converter, which checks the tensor plan but has not been run on third-party fine-tunes (the port plan document marks the fine-tune path explicitly).
- The device sampler is opt-in and CUDA-only; without it a sampled request pays the host sort (~20 ms a token) — the default stays the host path per the repo's opt-in policy.
- Long prompts at the configured chunk budget: a 4.3K prompt is ~7 s cold on a T4 (down from 186 s before the pool-lending path); 16.8K is ~33 s — documented in the reports, not yet optimized further.
