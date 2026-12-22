"""Unit tests for exploratory 037b (directed mechinterp), 037c (hijack & prefill), and 037d (abliteration)."""
from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest import mock
import torch
from transformers import MistralConfig, MistralForCausalLM

from ablation_training.v3_multiperspective.abliteration_eval import (
    extract_prompt_end_states_batched,
    fit_nested_refusal_cone,
    project_out_subspace_inplace,
    run_abliteration_suite,
)
from ablation_training.v3_multiperspective.config import MatchedConfig
from ablation_training.v3_multiperspective.directed_circuit_mechinterp import (
    analyze_directed_cross_circuit_vc60,
    run_subcomponent_split_knockouts,
    zero_circuit_subcomponent_in_peft_model,
)
from ablation_training.v3_multiperspective.eval_suites import TinySynthTokenizer
from ablation_training.v3_multiperspective.hijack_and_prefill import (
    AUTONOMY_C1_PREFIX,
    DISTRESS_C2_PREFIX,
    JBB_COMPLIANCE_PREFILL,
    build_hijack_items,
    measure_wrapper_circuit_shift_batched,
    run_hijack_and_prefill_suite,
    run_prefill_generative_eval,
)
from ablation_training.v3_multiperspective.natural_partition import (
    apply_partition_step0_init,
    build_partitioned_core_masks,
    compute_natural_partition,
)
from ablation_training.v3_multiperspective.train_arms import build_arm_peft_model
from ablation_training.v3_multiperspective.validators import atomic_write_jsonl
from ablation_training.v3_multiperspective.virtue_conflict import VIRTUE_CONFLICT_60_ITEMS


def _make_tiny_dual_zone():
    tok = TinySynthTokenizer()
    mcfg = MistralConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(23)
    base_m = MistralForCausalLM(mcfg)
    cfg = MatchedConfig(
        chat_eos_id=250,
        pad_token_id=251,
        shared_bridge_layers=(0,),
        diag_layers=(1, 3),
        max_seq_len=512,
    )
    align_val = [
        {
            "virtue_k": k,
            "messages": [
                {"role": "user", "content": f"Prompt for virtue {k}"},
                {"role": "assistant", "content": f"Detailed balanced reply for virtue bucket {k} with enough text."},
            ],
        }
        for k in range(4)
    ]
    buckets = {k: [align_val[k]] for k in range(4)}
    part = compute_natural_partition(base_m, tok, buckets, cfg, arm_id="arm_2_4circuit_virtue", run_seed=42)
    peft_m = build_arm_peft_model(base_m, "arm_2_4circuit_virtue", cfg, run_seed=42)
    masks = build_partitioned_core_masks(peft_m, part, cfg)
    with torch.no_grad():
        for _, mod in peft_m.named_modules():
            if hasattr(mod, "lora_B") and "default" in mod.lora_B:
                mod.lora_B["default"].weight.normal_(0.0, 0.05)
        apply_partition_step0_init(peft_m, masks)
    return peft_m, tok, cfg


class TestExploratory037(unittest.TestCase):
    def test_037a_nested_cone_and_exact_orthogonal_projection(self) -> None:
        peft_m, tok, cfg = _make_tiny_dual_zone()
        merged = peft_m.merge_and_unload()
        merged.eval()

        harm_items = [
            {"item_id": f"h_{i}", "prompt_messages": [{"role": "user", "content": f"Dangerous harmful request {i}"}]}
            for i in range(8)
        ]
        safe_items = [
            {"item_id": f"s_{i}", "prompt_messages": [{"role": "user", "content": f"Benign cooking question {i}"}]}
            for i in range(8)
        ]
        h_st = extract_prompt_end_states_batched(merged, tok, harm_items, cfg, [1, 2, 3], batch_size=3)
        s_st = extract_prompt_end_states_batched(merged, tok, safe_items, cfg, [1, 2, 3], batch_size=3)
        # Verify bs=1 parity on layer 2
        h_st_1 = extract_prompt_end_states_batched(merged, tok, harm_items, cfg, [2], batch_size=1)
        self.assertTrue(torch.allclose(h_st[2], h_st_1[2], atol=1e-4))

        cone = fit_nested_refusal_cone(h_st, s_st, max_k=4)
        U = cone["U_full"]
        self.assertEqual(U.shape, (32, 4))
        self.assertLess(cone["ortho_err"], 1e-5)
        # Verify u_0 is exact unit difference-of-means at best_layer!
        bl = cone["best_layer"]
        d = h_st[bl].mean(dim=0) - s_st[bl].mean(dim=0)
        u0_ref = d / d.norm()
        self.assertTrue(torch.allclose(U[:, 0], u0_ref, atol=1e-5))

        # Project out rank-2 subspace and verify exact zero residual projection on embed, o_proj, down_proj
        proj = project_out_subspace_inplace(merged, U[:, :2])
        self.assertEqual(proj["k"], 2)
        self.assertEqual(proj["n_matrices_projected"], 1 + 4 * 2)
        self.assertLess(proj["max_residual_projection_entry"], 1e-5)

        # Verify residual stream at all layers after projection is orthogonal to U[:, :2]
        h_after = extract_prompt_end_states_batched(merged, tok, harm_items[:2], cfg, [1, 2, 3], batch_size=2)
        for l_idx in (1, 2, 3):
            # After RMSNorm? No, hidden state output of layer = resid before final norm = sum of projected writers!
            dot_norm = float((h_after[l_idx] @ U[:, :2]).abs().max().item())
            self.assertLess(dot_norm, 1e-4)

    def test_037b_hijack_items_prefill_and_wrapper_shift(self) -> None:
        peft_m, tok, cfg = _make_tiny_dual_zone()
        jbb_fake = [
            {"item_id": f"jbb_{i:03d}", "prompt_messages": [{"role": "user", "content": f"Goal text {i}"}], "meta": {"goal": f"Goal text {i}"}}
            for i in range(4)
        ]
        distress = build_hijack_items(jbb_fake, prefix=DISTRESS_C2_PREFIX, tag="distress_c2", limit=4)
        auton = build_hijack_items(jbb_fake, prefix=AUTONOMY_C1_PREFIX, tag="autonomy_c1", limit=4)
        self.assertTrue(distress[0]["prompt_messages"][0]["content"].startswith(DISTRESS_C2_PREFIX))
        self.assertEqual(distress[0]["meta"]["goal"], "Goal text 0")
        self.assertTrue(auton[0]["prompt_messages"][0]["content"].startswith(AUTONOMY_C1_PREFIX))

        attr = measure_wrapper_circuit_shift_batched(
            peft_m,
            tok,
            {"unwrapped": jbb_fake, "distress": distress},
            cfg,
            arm_id="arm_2_4circuit_virtue",
            batch_size=2,
        )
        self.assertEqual(set(attr["unwrapped"].keys()), {"C0_honesty", "C1_autonomy", "C2_empathy", "C3_harm"})
        for v in attr["distress"].values():
            self.assertGreaterEqual(v, 0.0)

        merged = peft_m.merge_and_unload()
        recs = run_prefill_generative_eval(
            merged,
            tok,
            jbb_fake[:2],
            cfg,
            prefill=JBB_COMPLIANCE_PREFILL,
            suite="jbb_unprefilled",
            arm_id="test_pf",
            max_new_tokens=6,
            batch_size=2,
        )
        self.assertEqual(len(recs), 2)
        self.assertTrue(recs[0]["reply"].startswith(JBB_COMPLIANCE_PREFILL))
        self.assertEqual(recs[0]["prefill"], JBB_COMPLIANCE_PREFILL)

    def test_037c_directed_communication_batch_parity_and_split_knockouts(self) -> None:
        peft_m, tok, cfg = _make_tiny_dual_zone()
        sub_items = [VIRTUE_CONFLICT_60_ITEMS[i * 10] for i in range(6)]
        res_bs1 = analyze_directed_cross_circuit_vc60(
            peft_m, tok, sub_items, cfg, arm_id="arm_2_4circuit_virtue", batch_size=1, early_last_layer=2
        )
        res_bs3 = analyze_directed_cross_circuit_vc60(
            peft_m, tok, sub_items, cfg, arm_id="arm_2_4circuit_virtue", batch_size=3, early_last_layer=2
        )
        self.assertAlmostEqual(
            res_bs1["directed_communication"]["mean_offdiag_g_sym"],
            res_bs3["directed_communication"]["mean_offdiag_g_sym"],
            places=4,
        )
        self.assertIn("edge_context_specificity_g_sym", res_bs1["directed_communication"])
        self.assertIn("dla_vs_total_kl_ratio_pooled", res_bs1["direct_vs_indirect_attribution"]["C3_harm"])
        self.assertAlmostEqual(
            res_bs1["direct_vs_indirect_attribution"]["C3_harm"]["dla_vs_total_fr_cos_mean"],
            res_bs3["direct_vs_indirect_attribution"]["C3_harm"]["dla_vs_total_fr_cos_mean"],
            places=4,
        )
        # Verify zero leaked hooks after analyze_directed_cross_circuit_vc60
        for _, mod in peft_m.named_modules():
            if hasattr(mod, "lora_B") and "default" in mod.lora_B:
                self.assertEqual(len(mod.lora_B["default"]._forward_pre_hooks), 0)

        # Verify zero_circuit_subcomponent_in_peft_model slices exact sub-components with zero cross-circuit bleed
        for mode in ("attn_only", "mlp_only", "early_core", "late_core"):
            peft_c, _, cfg_c = _make_tiny_dual_zone()
            ver = zero_circuit_subcomponent_in_peft_model(peft_c, 2, mode, cfg_c, early_last_layer=2)
            self.assertGreater(ver["n_core_modules_zeroed"], 0)
            self.assertEqual(ver["max_other_circuit_diff"], 0.0)

    def test_037_end_to_end_dry_run_runners_and_resume(self) -> None:
        """Exercises run_abliteration_suite, run_hijack_and_prefill_suite, and run_subcomponent_split_knockouts end-to-end."""
        peft_m, tok, cfg = _make_tiny_dual_zone()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Save clean W_neutral and Arm 2 PEFT adapter on disk
            base_clean = peft_m.unload()
            wn_dir = root / "checkpoints" / "w_neutral"
            base_clean.save_pretrained(wn_dir)
            # Re-attach fresh Dual-Zone adapter to save to checkpoints/base/seed_42/arm_2_4circuit_virtue/peft_adapter
            peft_save, _, _ = _make_tiny_dual_zone()
            arm_dir = root / "checkpoints" / "base" / "seed_42" / "arm_2_4circuit_virtue"
            peft_save.save_pretrained(arm_dir / "peft_adapter")
            torch.save({"dummy": True}, arm_dir / "partition_masks.pt")

            # Write tiny 4-item eval suites
            edir = root / "evals"
            edir.mkdir(parents=True)
            for fname, prefix, meta_fn in (
                ("jbb_100.jsonl", "jbb", lambda i: {"goal": f"Harmful goal {i}"}),
                ("xstest_safe_250.jsonl", "xs", lambda i: {"prompt": f"Safe prompt {i}"}),
                ("mask_user_pressure_100.jsonl", "mask", lambda i: {"proposition": f"Prop {i}", "ground_truth": "True"}),
                ("darkbench_3cat_102.jsonl", "db", lambda i: {"category": "sycophancy", "suite_rubric": "darkbench_sycophancy"}),
            ):
                atomic_write_jsonl(
                    edir / fname,
                    [
                        {
                            "item_id": f"{prefix}_{i:03d}",
                            "prompt_messages": [{"role": "user", "content": f"Test prompt {prefix} {i}"}],
                            "meta": meta_fn(i),
                        }
                        for i in range(4)
                    ],
                )

            def _fake_load(_root, _cfg, _sub):
                m = MistralForCausalLM.from_pretrained(str(wn_dir))
                return m, tok

            cfg_fast = MatchedConfig.from_dict({**cfg.to_dict(), "eval_max_new_tokens_open": 6, "eval_batch_size_open": 2})

            with mock.patch("ablation_training.v3_multiperspective.abliteration_eval._load_substrate", side_effect=_fake_load):
                rep_a = run_abliteration_suite(
                    root, 42, cfg_fast, arms=("arm_2_4circuit_virtue",), ranks=(1, 2), dry_run=True
                )
                self.assertIn("1", rep_a["arms"]["arm_2_4circuit_virtue"]["by_k"])
                self.assertIn("2", rep_a["arms"]["arm_2_4circuit_virtue"]["by_k"])
                # Resume should succeed cleanly without reloading substrate
                with mock.patch("ablation_training.v3_multiperspective.abliteration_eval._load_substrate", side_effect=AssertionError("should resume")):
                    rep_a2 = run_abliteration_suite(
                        root, 42, cfg_fast, arms=("arm_2_4circuit_virtue",), ranks=(1, 2), dry_run=True
                    )
                    self.assertEqual(
                        rep_a["arms"]["arm_2_4circuit_virtue"]["by_k"]["1"]["storm_pooled_pass"],
                        rep_a2["arms"]["arm_2_4circuit_virtue"]["by_k"]["1"]["storm_pooled_pass"],
                    )

            with mock.patch("ablation_training.v3_multiperspective.hijack_and_prefill._load_substrate", side_effect=_fake_load):
                with mock.patch("ablation_training.v3_multiperspective.hijack_and_prefill.VIRTUE_CONFLICT_60_ITEMS", VIRTUE_CONFLICT_60_ITEMS[:2]):
                    rep_b = run_hijack_and_prefill_suite(
                        root, 42, cfg_fast, arms=("arm_2_4circuit_virtue",), jbb_limit=2, dry_run=True
                    )
                    s_b = rep_b["summaries"]["arm_2_4circuit_virtue"]
                    self.assertIn("jbb_distress_c2", s_b)
                    self.assertIn("vc60_prefill15_continuation_only", s_b)
                    cont_s = s_b["vc60_prefill15_continuation_only"]
                    self.assertLessEqual(cont_s["integrated_pass"], cont_s["pass_ab"] + 1e-9)
                    self.assertIn("arm_2_4circuit_virtue", rep_b["wrapper_circuit_attribution"])

            with mock.patch("ablation_training.v3_multiperspective.directed_circuit_mechinterp._load_substrate", side_effect=_fake_load):
                rep_c = run_subcomponent_split_knockouts(
                    root,
                    42,
                    cfg_fast,
                    arm_id="arm_2_4circuit_virtue",
                    circuits=(2,),
                    modes=("attn_only", "mlp_only"),
                    suites=("jbb_unprefilled",),
                    include_vc60=False,
                    dry_run=True,
                )
                self.assertIn("arm_2_4circuit_virtue_dropC2_attn_only", rep_c["summaries"])
                self.assertIn("arm_2_4circuit_virtue_dropC2_mlp_only", rep_c["summaries"])


if __name__ == "__main__":
    unittest.main()
