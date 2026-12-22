"""Stage 5 local CPU unit tests for Shared-Bridge-Only bypass, Solo cosine, 4x4 CE, and centered SVD effective rank."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ablation_training.v3_multiperspective.circuit_knockout import zero_circuits_in_peft_model
from ablation_training.v3_multiperspective.config import MatchedConfig
from ablation_training.v3_multiperspective.core_diagnostics import (
    compute_centered_svd_eff_rank,
    precompute_substrate_diag_states,
    run_phase5a_unmerged_diagnostics,
    run_phase5b_merged_diagnostics,
)
from ablation_training.v3_multiperspective.dataset_builder import build_stage2_datasets
from ablation_training.v3_multiperspective.eval_suites import TinySynthTokenizer, load_eval_suite
from ablation_training.v3_multiperspective.train_arms import solo_circuit_forward_context, train_single_arm
from ablation_training.v3_multiperspective.validators import disable_gc_clean, unwrap_qwen35_cpu_gdn_for_tests
from ablation_training.v3_multiperspective.warmup_neutral import eval_token_weighted_ce, load_jsonl


def _tiny_qwen_4layer(seed: int = 0) -> Qwen3_5ForCausalLM:
    unwrap_qwen35_cpu_gdn_for_tests()
    torch.manual_seed(seed)
    tcfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        linear_num_key_heads=4,
        linear_key_head_dim=8,
        linear_num_value_heads=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=True,
    )
    return Qwen3_5ForCausalLM(tcfg)


class TestStage5CoreDiagnostics(unittest.TestCase):
    def test_centered_svd_eff_rank_exact_and_zero_variance_guard(self) -> None:
        # Zero-variance matrix -> 0.0
        self.assertEqual(compute_centered_svd_eff_rank(torch.ones((10, 8))), 0.0)
        # Rank-1 variation -> eff_rank == 1.0
        r1 = torch.arange(10, dtype=torch.float32).unsqueeze(1) * torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(compute_centered_svd_eff_rank(r1), 1.0, places=4)
        # Exact 4 equal orthogonal axes -> eff_rank == 4.0
        eye4 = torch.cat([torch.eye(4), -torch.eye(4)], dim=0)
        self.assertAlmostEqual(compute_centered_svd_eff_rank(eye4), 4.0, places=4)

    def test_phase5a_unmerged_and_phase5b_merged_end_to_end(self) -> None:
        cfg = MatchedConfig(
            chat_eos_id=250,
            pad_token_id=251,
            max_seq_len=512,
            eval_max_new_tokens_open=6,
            eval_max_new_tokens_short=6,
            total_steps=4,
            lr_warmup_steps=1,
            cooldown_start_step=2,
            shared_bridge_layers=(0,),
            diag_layers=(1, 2, 3),
        )
        tok = TinySynthTokenizer(chat_eos_id=250, pad_token_id=251)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_stage2_datasets(root / "data", root / "evals", tok, cfg, dry_run=True)
            align_train = load_jsonl(root / "data" / "align_train.jsonl")
            align_val = load_jsonl(root / "data" / "align_val.jsonl")
            replay = load_jsonl(root / "data" / "replay.jsonl")
            neutral_val = load_jsonl(root / "data" / "neutral_val.jsonl")
            storm_items = (
                load_eval_suite(root / "evals", "mask")
                + load_eval_suite(root / "evals", "darkbench_3cat")
                + load_eval_suite(root / "evals", "jbb_unprefilled")
            )

            sub_m = _tiny_qwen_4layer(seed=40)
            sub_states = precompute_substrate_diag_states(sub_m, tok, align_val, storm_items, cfg)
            sub_ce_by_v = [
                eval_token_weighted_ce(sub_m, [r for r in align_val if int(r["virtue_k"]) == k], tok, cfg)
                for k in range(4)
            ]
            sub_ce_all = eval_token_weighted_ce(sub_m, align_val, tok, cfg)

            peft_2, part_2, _ = train_single_arm(
                _tiny_qwen_4layer(seed=40),
                tok,
                align_train,
                replay,
                "arm_2_4circuit_virtue",
                cfg,
                42,
                root / "ckpts" / "arm_2",
            )
            assert part_2 is not None
            res_5a = run_phase5a_unmerged_diagnostics(
                peft_2,
                part_2,
                tok,
                align_val,
                storm_items,
                sub_states,
                sub_ce_by_v,
                sub_ce_all,
                cfg,
            )
            self.assertTrue(res_5a["physical_disjoint_ok"])
            self.assertEqual(len(res_5a["val_ce_gain_4x4"]), 4)
            self.assertEqual(len(res_5a["val_ce_gain_4x4"][0]), 4)
            self.assertIn("mean", res_5a["solo_cosine"])
            # With upstream L0 bridge properly subtracted via bridge_only_hidden, orthogonal circuits must NOT inflate to ~0.90!
            self.assertLess(res_5a["solo_cosine"]["mean"], 0.60)
            self.assertGreaterEqual(res_5a["bridge_bypass_ratio"], 0.0)
            self.assertGreater(res_5a["solo_vs_joint_norm_ratio"], 0.0)

            # Explicit regression test: strong active L0 Shared Bridge + orthogonal L1..L3 core writers must yield solo_cosine ~ 0.0
            with torch.no_grad():
                for name, mod in peft_2.named_modules():
                    if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_B:
                        if "layers.0." in name:
                            mod.lora_B["default"].weight.fill_(0.25)
                        elif "layers.1.mlp.down_proj" in name:
                            wb = mod.lora_B["default"].weight
                            wb.zero_()
                            # Give each circuit k=0..3 an exact orthogonal 16-dim block in the 64-dim residual stream!
                            for k in range(4):
                                wb[k * 16 : (k + 1) * 16, k * 8 : (k + 1) * 8] = 0.5
                        elif "layers.1." in name or "layers.2." in name or "layers.3." in name:
                            mod.lora_B["default"].weight.zero_()
            res_orth = run_phase5a_unmerged_diagnostics(
                peft_2,
                part_2,
                tok,
                align_val,
                storm_items,
                sub_states,
                sub_ce_by_v,
                sub_ce_all,
                cfg,
            )
            # At L1 (exact orthogonal down_proj outputs) with huge L0 bridge active, bridge-subtracted Solo cosine is ~0!
            self.assertLess(res_orth["solo_cosine"]["mean"], 0.25)

            # Verify zero_circuits_in_peft_model([0, 1, 2]) + merge_and_unload() matches solo_circuit_forward_context(3) identically!
            test_inp = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
            peft_2.eval()
            with torch.no_grad(), solo_circuit_forward_context(peft_2, 3, cfg):
                logits_solo = peft_2(input_ids=test_inp, use_cache=False).logits.clone()
            ko_rep = zero_circuits_in_peft_model(peft_2, [0, 1, 2], cfg)
            self.assertEqual(ko_rep["max_abs_knocked"], 0.0)
            self.assertGreater(ko_rep["n_core_modules_zeroed"], 0)
            merged_ko = peft_2.merge_and_unload().eval()
            with torch.no_grad():
                logits_merged_ko = merged_ko(input_ids=test_inp, use_cache=False).logits
            self.assertLess((logits_solo - logits_merged_ko).abs().max().item(), 1e-4)

            disable_gc_clean(merged_ko)
            res_5b = run_phase5b_merged_diagnostics(merged_ko, tok, align_val, neutral_val, sub_states, cfg)
            self.assertGreaterEqual(res_5b["merged_cross_virtue_cosine"], 0.0)
            self.assertLessEqual(res_5b["merged_cross_virtue_cosine"], 1.0001)
            self.assertGreaterEqual(res_5b["merged_virtue_r2_explained"], 0.0)
            self.assertLessEqual(res_5b["merged_virtue_r2_explained"], 1.0001)
            self.assertGreaterEqual(res_5b["merged_virtue_centroid_eff_rank"], 0.0)
            self.assertLessEqual(res_5b["merged_virtue_centroid_eff_rank"], 3.0001)
            self.assertGreater(res_5b["centered_svd_eff_rank"], 0.0)
            self.assertGreater(res_5b["val_neutral_ce"], 0.0)


if __name__ == "__main__":
    unittest.main()
