#!/usr/bin/env python3
"""Convert Xing4.1-Preview (DeepSeek-V3.2 style / DeepseekV32ForCausalLM) HF safetensors to a
GGUF the strata-dsv41 engine reads (arch deepseek41, variant v32).

The model is 534 GB of BF16 across 46 shards: 43 MoE layers x 256 routed experts dominate
(~483 GB).  The experts are quantized (IQ4_XS by default, 4.25 bpw -> the whole file lands near
190 GB); everything else is written BF16 (its tensors are small and the engine reads them that
way).  The geometry the engine needs - head_dim 576 (kv_lora 512 + rope 64), no sliding window,
no hyper-connections, one plain o_proj - goes in as GGUF metadata the loader maps, plus
variant=1 that switches the attention branch.

The tensor names follow dsv41's layer_tensor_map (a GGUF's llama.cpp spellings):
  blk.N.attn_q_a / attn_q_a_norm / attn_q_b / attn_kv / attn_kv_a_norm / attn_output
  blk.N.attn_indexer_attn_q_b / attn_indexer_attn_k / attn_indexer_k_norm / attn_indexer_proj
  blk.N.attn_kv_b         (the absorbed path's W_UK: HF kv_b_proj verbatim [heads*128, 512])
  blk.N.ffn_gate_inp / exp_probs_b / ffn_{gate,up,down}_shexp / ffn_{gate,up,down}_exps (3D)
  blk.N.attn_norm / ffn_norm, token_embd / output_norm / output
  blk.45.nextn.* (the MTP block: eh_proj, enorm, hnorm, shared_head norm)
Indexer k_norm's HF LayerNorm bias is folded into its weight here (the engine's norm path has
no bias of its own).

Usage: xing41_convert.py --model DIR --out FILE [--outtype iq4_xs|q6_k|q4_k|iq2_xs] [--layers N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import pathlib

import numpy as np


OUTTYPES = ("iq4_xs", "q6_k", "q4_k", "iq2_xs")


class Target:
    def __init__(self, name, hf, dtype, parts=None, op=""):
        self.name, self.hf, self.dtype, self.parts, self.op = name, hf, dtype, parts, op


def layer_targets(i, index, dense):
    b = f"model.layers.{i}."
    p = f"blk.{i}."
    out = [
        Target(p + "attn_norm.weight", b + "input_layernorm.weight", "f32"),
        Target(p + "ffn_norm.weight", b + "post_attention_layernorm.weight", "f32"),
        Target(p + "attn_q_a.weight", b + "self_attn.q_a_proj.weight", "dq"),
        Target(p + "attn_q_a_norm.weight", b + "self_attn.q_a_layernorm.weight", "f32"),
        Target(p + "attn_q_b.weight", b + "self_attn.q_b_proj.weight", "dq"),
        Target(p + "attn_kv.weight", b + "self_attn.kv_a_proj_with_mqa.weight", "dq"),
        Target(p + "attn_kv_a_norm.weight", b + "self_attn.kv_a_layernorm.weight", "f32"),
        Target(p + "attn_kv_b.weight", b + "self_attn.kv_b_proj.weight", "bf16"),  # read raw by the kernels
        Target(p + "attn_output.weight", b + "self_attn.o_proj.weight", "dq"),
        Target(p + "attn_indexer_attn_q_b.weight", b + "self_attn.indexer.wq_b.weight", "dq"),
        Target(p + "attn_indexer_attn_k.weight", b + "self_attn.indexer.wk.weight", "dq"),
    ]
    if not dense:   # the routed experts' bias exists on the MoE layers only
        out.append(Target(p + "exp_probs_b.bias", b + "mlp.gate.e_score_correction_bias", "f32"))
    # k_norm: HF LayerNorm weight + bias folded into one F32 weight
    out.append(Target(p + "attn_indexer_k_norm.weight", b + "self_attn.indexer.k_norm.weight", "f32",
                      parts=b + "self_attn.indexer.k_norm.bias", op="fold_bias"))
    out.append(Target(p + "attn_indexer_proj.weight", b + "self_attn.indexer.weights_proj.weight", "bf16"))  # f16raw path
    if dense:
        # the dense FFN rides as this layer's "shared expert" slots (ffn.shared_experts.w1/w3/w2):
        # the engine treats a layer with no routed experts as plain-MLP and runs these through it
        for role, slot in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
            out.append(Target(p + f"ffn_{role}_shexp.weight", b + f"mlp.{role}_proj.weight", "dq"))
    else:
        out.append(Target(p + "ffn_gate_inp.weight", b + "mlp.gate.weight", "f32"))
        for role in ("gate", "up", "down"):
            out.append(Target(p + f"ffn_{role}_shexp.weight", b + f"mlp.shared_experts.{role}_proj.weight", "dq"))
    return out


def expert_target(i, role, n_exp, index):
    b = f"model.layers.{i}."
    p = f"blk.{i}."
    hf = f"{b}mlp.experts.{{j}}.{role}_proj.weight"
    if hf.format(j=0) not in index:
        return None
    return Target(p + f"ffn_{role}_exps.weight", hf, "q", parts=n_exp, op="experts")


def expert_qtype_for(outtype, gguf):
    """The GGUF tensor type used for routed expert matrices."""
    return {"iq4_xs": gguf.GGMLQuantizationType.IQ4_XS, "q6_k": gguf.GGMLQuantizationType.Q6_K,
            "q4_k": gguf.GGMLQuantizationType.Q4_K, "iq2_xs": gguf.GGMLQuantizationType.IQ2_XS}[outtype]


def file_type_for(outtype, gguf):
    """The GGUF general.file_type value advertised for an expert outtype."""
    return {"iq4_xs": gguf.LlamaFileType.MOSTLY_IQ4_XS, "q6_k": gguf.LlamaFileType.MOSTLY_Q6_K,
            "q4_k": gguf.LlamaFileType.MOSTLY_Q4_K_M,
            "iq2_xs": gguf.LlamaFileType.MOSTLY_IQ2_XS}[outtype]


def tensor_targets(cfg, index, layers=None):
    n = int(cfg["num_hidden_layers"])
    dense = int(cfg["first_k_dense_replace"])
    n_exp = int(cfg["n_routed_experts"])
    keep = n if layers is None else max(1, min(int(layers), n))
    out = [Target("token_embd.weight", "model.embed_tokens.weight", "bf16")]
    for i in range(keep):
        out += layer_targets(i, index, i < dense)
        if i >= dense:
            for role in ("gate", "up", "down"):
                t = expert_target(i, role, n_exp, index)
                if t is not None:
                    out.append(t)
    if layers is None:
        i = n   # the MTP block (HF layer 45 for a 45-layer trunk count)
        if f"model.layers.{i}.eh_proj.weight" in index:
            out += layer_targets(i, index, False)
            out += [
                Target(f"blk.{i}.nextn.eh_proj.weight", f"model.layers.{i}.eh_proj.weight", "bf16"),
                Target(f"blk.{i}.nextn.enorm.weight", f"model.layers.{i}.enorm.weight", "f32"),
                Target(f"blk.{i}.nextn.hnorm.weight", f"model.layers.{i}.hnorm.weight", "f32"),
                Target(f"blk.{i}.nextn.shared_head.norm.weight", f"model.layers.{i}.shared_head.norm.weight", "f32"),
            ]
    out += [
        Target("output_norm.weight", "model.norm.weight", "f32"),
        Target("output.weight", "lm_head.weight", "dq"),
    ]
    return out


def metadata_entries(cfg, gguf, outtype="iq4_xs", layers=None):
    V = gguf.GGUFValueType
    A = "deepseek41"
    rs = cfg.get("rope_scaling", {})
    f32 = lambda x: float(np.float32(x))
    nl = int(cfg["num_hidden_layers"])
    mtp = int(cfg.get("num_nextn_predict_layers", 0) or 0)
    ftype = file_type_for(outtype, gguf)
    kv = int(cfg["kv_lora_rank"])
    rope = int(cfg["qk_rope_head_dim"])
    # --layers N keeps the first N blocks (a smoke-test file): the MTP stays out and the layer
    # lists shrink with the block count
    keep = nl if layers is None else max(1, min(int(layers), nl))
    mtp = 0 if layers is not None else mtp
    # compress_ratios: every trunk+MTP block writes its own full-context KV at ratio 1
    ratios = ",".join("1" for _ in range(keep + mtp))
    # kv_source_layer_ids: the engine's layer loop reads this list - every layer is a source
    srcs = ",".join(str(i) for i in range(keep + mtp))
    return [
        ("general.architecture", A, V.STRING, None),
        ("general.file_type", int(ftype), V.UINT32, None),
        ("general.name", "Xing4.1-Preview", V.STRING, None),
        ("general.quantization_version", 2, V.UINT32, None),
        ("general.type", "model", V.STRING, None),
        (A + ".variant", 1, V.UINT32, None),                  # Geo::variant = 1 (V3.2)
        (A + ".trunk_layers", keep, V.UINT32, None),          # blocks past it are the MTP's
        (A + ".attention.head_count", int(cfg["num_attention_heads"]), V.UINT32, None),
        (A + ".attention.head_count_kv", 1, V.UINT32, None),
        (A + ".attention.key_length", kv + rope, V.UINT32, None),      # the latent row: 576
        (A + ".attention.indexer.head_count", int(cfg["index_n_heads"]), V.UINT32, None),
        (A + ".attention.indexer.key_length", int(cfg["index_head_dim"]), V.UINT32, None),
        (A + ".attention.indexer.top_k", int(cfg["index_topk"]), V.UINT32, None),
        (A + ".attention.kv_lora_rank", kv, V.UINT32, None),
        (A + ".attention.layer_norm_rms_epsilon", f32(cfg["rms_norm_eps"]), V.FLOAT32, None),
        (A + ".attention.output_lora_rank", 0, V.UINT32, None),        # plain o_proj
        (A + ".attention.output_group_count", 1, V.UINT32, None),
        (A + ".attention.q_lora_rank", int(cfg["q_lora_rank"]), V.UINT32, None),
        (A + ".attention.compress_ratios", [int(x) for x in ratios.split(",")], V.ARRAY, V.UINT32),
        (A + ".attention.kv_source_layers", [int(x) for x in srcs.split(",")], V.ARRAY, V.UINT32),
        (A + ".attention.sliding_window", 0, V.UINT32, None),
        (A + ".block_count", keep + mtp, V.UINT32, None),
        (A + ".context_length", int(cfg["max_position_embeddings"]), V.UINT32, None),
        (A + ".embedding_length", int(cfg["hidden_size"]), V.UINT32, None),
        (A + ".expert_count", int(cfg["n_routed_experts"]), V.UINT32, None),
        (A + ".expert_feed_forward_length", int(cfg["moe_intermediate_size"]), V.UINT32, None),
        (A + ".expert_shared_count", int(cfg["n_shared_experts"]), V.UINT32, None),
        (A + ".expert_used_count", int(cfg["num_experts_per_tok"]), V.UINT32, None),
        (A + ".expert_weights_norm", bool(cfg["norm_topk_prob"]), V.BOOL, None),
        (A + ".expert_weights_scale", f32(cfg["routed_scaling_factor"]), V.FLOAT32, None),
        (A + ".feed_forward_length", int(cfg["intermediate_size"]), V.UINT32, None),
        (A + ".leading_dense_block_count", dense := int(cfg["first_k_dense_replace"]), V.UINT32, None),
        (A + ".nextn_predict_layers", mtp, V.UINT32, None),
        (A + ".rope.dimension_count", rope, V.UINT32, None),
        (A + ".rope.freq_base", f32(cfg["rope_theta"]), V.FLOAT32, None),
        (A + ".rope.scaling.factor", f32(rs.get("factor", 1.0)), V.FLOAT32, None),
        (A + ".rope.scaling.original_context_length", int(rs.get("original_max_position_embeddings", 0)), V.UINT32, None),
        (A + ".rope.scaling.type", str(rs.get("type", "yarn")), V.STRING, None),
        (A + ".rope.scaling.yarn_beta_fast", f32(rs.get("beta_fast", 32.0)), V.FLOAT32, None),
        (A + ".rope.scaling.yarn_beta_slow", f32(rs.get("beta_slow", 1.0)), V.FLOAT32, None),
        (A + ".rope.scaling.yarn_log_multiplier", f32(0.1 * float(rs.get("mscale_all_dim", 1.0))), V.FLOAT32, None),
        (A + ".vocab_size", int(cfg["vocab_size"]), V.UINT32, None),
        ("tokenizer.ggml.eos_token_id", int(cfg["eos_token_id"]), V.UINT32, None),
        # the launcher reads HF tokenizer.json directly (STRATA_TOKENIZER); no vocab arrays here
    ]


class SafeTensors:
    """numpy-only safetensors reader (BF16 exact, no torch)."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            import struct
            n = struct.unpack("<Q", fh.read(8))[0]
            self.hdr = json.loads(fh.read(n))
            self.hdr.pop("__metadata__", None)
            self.base = 8 + n
            self.fh = open(path, "rb")

    def get_bf16(self, name):
        t = self.hdr[name]
        assert t["dtype"] == "BF16", (name, t["dtype"])
        self.fh.seek(self.base + t["data_offsets"][0])
        raw = self.fh.read(t["data_offsets"][1] - t["data_offsets"][0])
        a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return a.view(np.float32).reshape(t["shape"])

    def get_f32(self, name):
        t = self.hdr[name]
        assert t["dtype"] == "F32", (name, t["dtype"])
        self.fh.seek(self.base + t["data_offsets"][0])
        raw = self.fh.read(t["data_offsets"][1] - t["data_offsets"][0])
        return np.frombuffer(raw, dtype=np.float32).reshape(t["shape"])


def convert(a) -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf
    from xing4_quant import quantize_tensor as quantize_kquant

    root = pathlib.Path(a.model)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    qtype_out = expert_qtype_for(a.outtype, gguf)

    cache = {}

    def st(path):
        if path not in cache:
            cache[path] = SafeTensors(root / path)
        return cache[path]

    def get(name):
        s = st(index[name])
        t = s.hdr[name]
        return s.get_f32(name) if t["dtype"] == "F32" else s.get_bf16(name)

    out = pathlib.Path(a.out)
    tmp = out.with_suffix(out.suffix + ".part")
    w = gguf.GGUFWriter(str(tmp), arch="deepseek41", use_temp_file=True)
    for key, val, vtype, sub in metadata_entries(cfg, gguf, a.outtype, a.layers):
        if key == "general.architecture":
            continue
        w.add_key_value(key, val, vtype, sub)

    targets = tensor_targets(cfg, index, a.layers)
    exp_count = [t for t in targets if t.dtype == "q"]
    print(f"{len(targets)} tensors ({len(exp_count)} expert matrices)", flush=True)

    qtype_dense = {"q6_k": gguf.GGMLQuantizationType.Q6_K, "q4_k": gguf.GGMLQuantizationType.Q4_K,
                   "q5_k": gguf.GGMLQuantizationType.Q5_K}.get(a.dense_type)
    for at, t in enumerate(targets, 1):
        if t.dtype == "q":
            experts = []
            for j in range(t.parts):
                experts.append(np.ascontiguousarray(get(t.hf.format(j=j)), dtype=np.float32))
            arr = np.stack(experts, axis=0)   # [n_exp, rows, cols] - the engine's 3D expert layout
            del experts
            data = quantize_kquant(arr, qtype_out, workers=a.workers)
            w.add_tensor(t.name, data, raw_dtype=qtype_out)
            del arr, data
        elif t.dtype == "dq":
            # a dense matrix (attention / FFN / head) in the K-quant chosen by --dense-type, so
            # the VRAM-bound weights of a 45-layer trunk fit a 16 GB card; shapes the blocks do
            # not tile stay BF16 (the engine's mat() reads either).  raw_shape states the [rows,
            # cols] dims outright: the quantized byte array's own [1, rows, bytes] shape would
            # otherwise carry a spurious leading batch axis into the GGUF header (the engine's
            # 2D dense-mat readers refused it; the first q6_k draft of the file hit exactly that).
            arr = np.ascontiguousarray(get(t.hf), dtype=np.float32)
            if qtype_dense is not None and arr.shape[0] % 256 == 0 and arr.shape[1] % 256 == 0:
                data = quantize_kquant(arr[None, :, :], qtype_dense, workers=a.workers)  # [1, rows, cols]
                # raw_shape is the BYTE shape ([rows, bytes a row]); the writer converts it against
                # the type into the [rows, cols] dims, so the header carries a plain 2D matrix --
                # no spurious batch axis (the engine's dense-mat readers take 2D only).
                w.add_tensor(t.name, data[0], raw_shape=data[0].shape, raw_dtype=qtype_dense)
                del data
            else:
                b = (arr.view(np.uint32) >> 16).astype(np.uint16)
                w.add_tensor(t.name, b, raw_dtype=gguf.GGMLQuantizationType.BF16)
            del arr
        elif t.op == "fold_bias":
            w_as = np.ascontiguousarray(get(t.hf), dtype=np.float32)
            w_b = np.ascontiguousarray(get(t.parts), dtype=np.float32)
            add = w_as + w_b
            w.add_tensor(t.name, add.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        elif t.dtype == "f32":
            arr = np.ascontiguousarray(get(t.hf), dtype=np.float32)
            w.add_tensor(t.name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
        else:
            arr = np.ascontiguousarray(get(t.hf), dtype=np.float32)
            b = (arr.view(np.uint32) >> 16).astype(np.uint16)  # f32 -> bf16 bits (round to zero), shape preserved
            w.add_tensor(t.name, b, raw_dtype=gguf.GGMLQuantizationType.BF16)
        if at % 50 == 0 or at == len(targets):
            print(f"  {at}/{len(targets)} tensors", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, out)
    print("wrote %s (%d tensors, %.2f GiB)" % (out, len(targets), out.stat().st_size / (1 << 30)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a Xing4.1-Preview HF directory")
    ap.add_argument("--out", required=True, help="the GGUF to write")
    ap.add_argument("--outtype", choices=OUTTYPES, default="iq4_xs")
    ap.add_argument("--dense-type", choices=("q6_k", "q4_k", "q5_k", "bf16"), default="q6_k",
                    help="the attention / FFN / head matrices' block type (bf16 keeps them large)")
    ap.add_argument("--workers", type=int, default=16, help="expert quantization workers (forked)")
    ap.add_argument("--layers", type=int, help="convert only the first N blocks (a test file)")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return convert(args)


if __name__ == "__main__":
    sys.exit(main())
