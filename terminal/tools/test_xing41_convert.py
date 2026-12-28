"""xing41_convert.py: IQ2_XS expert outtype wiring on a synthetic config (no checkpoint)."""

import contextlib
import io
import unittest

import xing41_convert as X


def _gguf():
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf
    return gguf


def config() -> dict:
    """The config fields metadata_entries() reads, without any model shards."""
    return {
        "num_hidden_layers": 2, "num_nextn_predict_layers": 1,
        "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 32,
        "num_attention_heads": 4, "q_lora_rank": 16, "kv_lora_rank": 32,
        "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
        "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "first_k_dense_replace": 1, "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "rope_scaling": {"type": "yarn", "factor": 8, "original_max_position_embeddings": 512},
        "routed_scaling_factor": 2.0, "norm_topk_prob": True,
        "index_n_heads": 4, "index_head_dim": 16, "index_topk": 8,
        "vocab_size": 128, "eos_token_id": 1,
    }


class OuttypeTests(unittest.TestCase):
    def setUp(self):
        self.gguf = _gguf()

    def test_iq2_xs_is_an_offered_expert_outtype(self):
        self.assertIn("iq2_xs", X.OUTTYPES)

    def test_iq2_xs_is_not_a_dense_type(self):
        parser = X.build_parser()
        dense = next(action for action in parser._actions if action.dest == "dense_type")
        self.assertNotIn("iq2_xs", dense.choices)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--model", "model", "--out", "out.gguf", "--dense-type", "iq2_xs"])

    def test_expert_types_include_iq2_xs_and_preserve_iq4_xs(self):
        T = self.gguf.GGMLQuantizationType
        self.assertEqual(X.expert_qtype_for("iq2_xs", self.gguf), T.IQ2_XS)
        self.assertEqual(X.expert_qtype_for("iq4_xs", self.gguf), T.IQ4_XS)

    def test_file_types_include_iq2_xs_and_preserve_iq4_xs(self):
        F = self.gguf.LlamaFileType
        self.assertEqual(X.file_type_for("iq2_xs", self.gguf), F.MOSTLY_IQ2_XS)
        self.assertEqual(X.file_type_for("iq4_xs", self.gguf), F.MOSTLY_IQ4_XS)

    def test_metadata_uses_iq2_xs_file_type_without_a_checkpoint(self):
        entries = X.metadata_entries(config(), self.gguf, "iq2_xs", None)
        kv = {key: value for key, value, _, _ in entries}
        self.assertEqual(kv["general.file_type"], int(self.gguf.LlamaFileType.MOSTLY_IQ2_XS))

    def test_parser_accepts_iq2_xs_for_outtype_and_shows_it_in_help(self):
        parser = X.build_parser()
        args = parser.parse_args(["--model", "model", "--out", "out.gguf", "--outtype", "iq2_xs"])
        self.assertEqual(args.outtype, "iq2_xs")
        self.assertIn("iq2_xs", parser.format_help())


if __name__ == "__main__":
    unittest.main()
