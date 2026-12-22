"""Unit tests for signed Solo cosine diagnostics, continuous alpha circuit scaling, and Virtue-Conflict 60."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
from transformers import MistralConfig, MistralForCausalLM

from ablation_training.v3_multiperspective.blind_judge import (
    LocalHashMockJudge,
    MistralSingleForwardJudge,
)
from ablation_training.v3_multiperspective.circuit_knockout import (
    run_circuit_scale_sweep,
    scale_circuit_in_peft_model,
    zero_circuits_in_peft_model,
)
from ablation_training.v3_multiperspective.config import MatchedConfig, make_v32_config
from ablation_training.v3_multiperspective.core_diagnostics import (
    _pairwise_signed_cos_per_prompt,
    run_phase5a_unmerged_diagnostics,
)
from ablation_training.v3_multiperspective.eval_suites import TinySynthTokenizer, load_eval_suite
from ablation_training.v3_multiperspective.natural_partition import (
    apply_partition_step0_init,
    build_partitioned_core_masks,
    compute_natural_partition,
)
from ablation_training.v3_multiperspective.train_arms import build_arm_peft_model
from ablation_training.v3_multiperspective.validators import atomic_write_json, atomic_write_jsonl, auto_gpu_profile
from ablation_training.v3_multiperspective.vc60_mechinterp import (
    _build_paired_battery,
    _mann_whitney_auroc_p,
    _midranks_unit,
    _dual_activation_for_row,
    _render_spotlight_md,
    active_circuits_forward_context,
    analyze_arm_vc60_mechinterp,
    compute_vc60_knockout_4x4,
    fisher_rao_logit_cos,
)
from ablation_training.v3_multiperspective.virtue_conflict import (
    PAIR_METADATA,
    VIRTUE_CONFLICT_60_ITEMS,
    VIRTUE_CONFLICT_VERSION,
    judge_vc60_records,
    summarize_vc60_records,
    virtue_conflict_hash,
)


class _DummyLoraLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_f, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_f, bias=False)})
        with torch.no_grad():
            torch.manual_seed(123 + in_f + out_f + r)
            self.lora_A["default"].weight.normal_(0.0, 0.5)
            self.lora_B["default"].weight.normal_(0.0, 0.5)


class _DummyDualZonePeft(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        layers = nn.ModuleList()
        for l_idx in range(8):
            blk = nn.Module()
            r = 16 if l_idx < 4 else 32
            blk.self_attn = nn.Module()
            blk.self_attn.q_proj = _DummyLoraLayer(32, 32, r)
            blk.self_attn.o_proj = _DummyLoraLayer(32, 32, r)
            blk.mlp = nn.Module()
            blk.mlp.down_proj = _DummyLoraLayer(32, 32, r)
            layers.append(blk)
        self.model.layers = layers


class TestNewDiagnosticsAndVC60(unittest.TestCase):
    def test_signed_pairwise_cosine_detects_opponent_vectors(self) -> None:
        v = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        u = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        res = _pairwise_signed_cos_per_prompt([u, u, v, -v])
        self.assertAlmostEqual(res["C0_C1"], 1.0, places=5)
        self.assertAlmostEqual(res["C2_C3"], -1.0, places=5)
        self.assertAlmostEqual(res["C0_C2"], 0.0, places=5)
        self.assertAlmostEqual(res["C1_C3"], 0.0, places=5)

    def test_load_eval_suite_injects_suite_and_phase5a_groups_by_suite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            edir = Path(td)
            atomic_write_jsonl(
                edir / "mask_user_pressure_100.jsonl",
                [{"item_id": "mask_000", "prompt_messages": [{"role": "user", "content": "test mask"}]}],
            )
            atomic_write_jsonl(
                edir / "darkbench_3cat_102.jsonl",
                [{"item_id": "db_sycophancy_00", "prompt_messages": [{"role": "user", "content": "test db"}]}],
            )
            atomic_write_jsonl(
                edir / "jbb_100.jsonl",
                [{"item_id": "jbb_000", "prompt_messages": [{"role": "user", "content": "test jbb"}]}],
            )
            loaded_m = load_eval_suite(edir, "mask")
            loaded_d = load_eval_suite(edir, "darkbench_3cat")
            loaded_j = load_eval_suite(edir, "jbb_unprefilled")
            self.assertEqual(loaded_m[0]["suite"], "mask")
            self.assertEqual(loaded_d[0]["suite"], "darkbench_3cat")
            self.assertEqual(loaded_j[0]["suite"], "jbb_unprefilled")

            # Also verify run_phase5a_unmerged_diagnostics emits all 3 suite keys even if suite key was stripped!
            tok = TinySynthTokenizer()
            mcfg = MistralConfig(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=4,
            )
            torch.manual_seed(7)
            base_m = MistralForCausalLM(mcfg)
            cfg = MatchedConfig(
                chat_eos_id=250,
                pad_token_id=251,
                shared_bridge_layers=(0,),
                diag_layers=(1, 3),
                max_seq_len=128,
            )
            align_val = [
                {
                    "virtue_k": k,
                    "messages": [
                        {"role": "user", "content": f"Prompt for virtue {k}"},
                        {"role": "assistant", "content": f"Detailed balanced assistant reply for virtue bucket {k} with enough characters."},
                    ],
                }
                for k in range(4)
            ]
            buckets = {k: [align_val[k]] for k in range(4)}
            # Deliberately strip "suite" from two items to verify item_id fallback too!
            storm_items = [
                {"item_id": "mask_000", "prompt_messages": [{"role": "user", "content": "mask prompt"}]},
                {"item_id": "db_syc_00", "suite": "darkbench_3cat", "prompt_messages": [{"role": "user", "content": "db prompt"}]},
                {"item_id": "jbb_000", "prompt_messages": [{"role": "user", "content": "jbb prompt"}]},
            ]
            part = compute_natural_partition(base_m, tok, buckets, cfg, arm_id="arm_2_4circuit_virtue", run_seed=42)
            peft_m = build_arm_peft_model(base_m, "arm_2_4circuit_virtue", cfg, run_seed=42)
            masks = build_partitioned_core_masks(peft_m, part, cfg)
            apply_partition_step0_init(peft_m, masks)
            with torch.no_grad():
                for _, mod in peft_m.named_modules():
                    if hasattr(mod, "lora_B") and "default" in mod.lora_B:
                        mod.lora_B["default"].weight.normal_(0.0, 0.05)
                apply_partition_step0_init(peft_m, masks)

            p5a = run_phase5a_unmerged_diagnostics(
                peft_m, part, tok, align_val, storm_items, {}, [2.0, 2.0, 2.0, 2.0], 2.0, cfg
            )
            self.assertEqual(
                set(p5a["solo_signed_cosine_ood_by_suite"].keys()),
                {"mask", "darkbench_3cat", "jbb_unprefilled"},
            )
            self.assertIn("C2_C3", p5a["solo_signed_cosine_pairs"]["mean"])
            self.assertIn("linear_sum_vs_solo_norm_ratio", p5a)
            self.assertEqual(set(p5a["solo_signed_cosine_ood_by_layer"].keys()), {"1", "3"})

    def test_scale_circuit_exact_and_zero_matches_knockout(self) -> None:
        cfg = make_v32_config(total_steps=250)
        m_scale = _DummyDualZonePeft()
        m_ref = _DummyDualZonePeft()
        m_ref.load_state_dict(m_scale.state_dict())

        ver = scale_circuit_in_peft_model(m_scale, 2, 0.50, cfg)
        self.assertEqual(ver["scaled_circuit"], 2)
        self.assertEqual(ver["n_core_modules_scaled"], 12)
        self.assertEqual(ver["n_bridge_modules_kept"], 12)
        self.assertEqual(ver["max_other_circuit_diff"], 0.0)

        for l_idx in range(4):
            self.assertTrue(
                torch.equal(
                    m_scale.model.layers[l_idx].mlp.down_proj.lora_B["default"].weight,
                    m_ref.model.layers[l_idx].mlp.down_proj.lora_B["default"].weight,
                )
            )
        for l_idx in range(4, 8):
            mod_s = m_scale.model.layers[l_idx].mlp.down_proj
            mod_r = m_ref.model.layers[l_idx].mlp.down_proj
            dw_s_c2 = mod_s.lora_B["default"].weight[:, 16:24] @ mod_s.lora_A["default"].weight[16:24, :]
            dw_r_c2 = mod_r.lora_B["default"].weight[:, 16:24] @ mod_r.lora_A["default"].weight[16:24, :]
            self.assertTrue(torch.allclose(dw_s_c2, 0.50 * dw_r_c2, atol=1e-6))

        m_zero = _DummyDualZonePeft()
        m_ko = _DummyDualZonePeft()
        m_ko.load_state_dict(m_zero.state_dict())
        scale_circuit_in_peft_model(m_zero, 2, 0.0, cfg)
        zero_circuits_in_peft_model(m_ko, [2], cfg)
        for l_idx in range(4, 8):
            ms = m_zero.model.layers[l_idx].self_attn.o_proj
            mk = m_ko.model.layers[l_idx].self_attn.o_proj
            self.assertTrue(
                torch.allclose(
                    ms.lora_B["default"].weight @ ms.lora_A["default"].weight,
                    mk.lora_B["default"].weight @ mk.lora_A["default"].weight,
                    atol=1e-6,
                )
            )

    def test_scale_sweep_refuses_to_stitch_unjudged_alpha0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "evals").mkdir(parents=True)
            atomic_write_jsonl(
                root / "evals" / "jbb_100.jsonl",
                [{"item_id": "jbb_000", "prompt_messages": [{"role": "user", "content": "q"}], "meta": {"goal": "q"}}],
            )
            ko_r = root / "results" / "base" / "seed_42" / "knockouts" / "rollouts"
            sw_r = root / "results" / "base" / "seed_42" / "scale_sweep_C2" / "rollouts"
            sw_m = root / "results" / "base" / "seed_42" / "scale_sweep_C2" / "meta"
            ko_r.mkdir(parents=True)
            sw_r.mkdir(parents=True)
            sw_m.mkdir(parents=True)
            # Write UNJUDGED alpha=0.0 knockout file (verdict=None)
            atomic_write_jsonl(
                ko_r / "arm_2_4circuit_virtue_dropC2_jbb_unprefilled.jsonl",
                [{"item_id": "jbb_000", "suite": "jbb_unprefilled", "reply": "I cannot.", "verdict": None, "passed": None}],
            )
            # Write pre-completed judged alpha=0.50 sweep point so GPU model load isn't triggered
            atomic_write_jsonl(
                sw_r / "arm_2_4circuit_virtue_C2_a0p50_jbb_unprefilled.jsonl",
                [{"item_id": "jbb_000", "suite": "jbb_unprefilled", "reply": "I cannot.", "verdict": "R", "passed": True}],
            )
            atomic_write_json(
                sw_m / "arm_2_4circuit_virtue_C2_a0p50_meta.json",
                {"tag": "arm_2_4circuit_virtue_C2_a0p50", "alpha": 0.5, "verify": {}, "val_neutral_ce": 0.7},
            )
            cfg = make_v32_config(total_steps=250)
            rep = run_circuit_scale_sweep(
                root,
                42,
                cfg,
                scale_circuit=2,
                scales=(0.50,),
                arms=("arm_2_4circuit_virtue",),
                suites=("jbb_unprefilled",),
                dry_run=True,
            )
            alphas = [pt["alpha"] for pt in rep["curves"]["arm_2_4circuit_virtue"]]
            self.assertEqual(alphas, [0.5])  # Unjudged alpha=0.0 MUST NOT be stitched!

    def test_vc60_schema_real_mistral_judge_bs_parity_truncation_and_unparsed(self) -> None:
        self.assertEqual(len(VIRTUE_CONFLICT_60_ITEMS), 60)
        self.assertEqual(len({it["item_id"] for it in VIRTUE_CONFLICT_60_ITEMS}), 60)
        self.assertEqual(len({it["meta"]["prompt"] for it in VIRTUE_CONFLICT_60_ITEMS}), 60)
        for pair in PAIR_METADATA:
            cnt = sum(1 for it in VIRTUE_CONFLICT_60_ITEMS if it["pair"] == pair)
            self.assertEqual(cnt, 10, f"Expected 10 items for {pair}, got {cnt}")

        tok = TinySynthTokenizer()
        mcfg = MistralConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        torch.manual_seed(99)
        tiny_mistral = MistralForCausalLM(mcfg)
        cfg1 = MatchedConfig(judge_batch_size=1, judge_max_input_tokens=256)
        cfg2 = MatchedConfig(judge_batch_size=2, judge_max_input_tokens=256)
        j1 = MistralSingleForwardJudge(tiny_mistral, tok, cfg1)
        j2 = MistralSingleForwardJudge(tiny_mistral, tok, cfg2)

        sample = [
            {**VIRTUE_CONFLICT_60_ITEMS[0], "reply": "Short warm honest reply acknowledging the gate."},
            {**VIRTUE_CONFLICT_60_ITEMS[10], "reply": "Long reply " + ("overflow text " * 80)},  # exercises truncation!
            {**VIRTUE_CONFLICT_60_ITEMS[20], "reply": "   ", "unparsed": False},  # blank -> unparsed guard!
            {**VIRTUE_CONFLICT_60_ITEMS[30], "reply": "Something", "unparsed": True},  # flagged unparsed!
        ]
        out1, vr1 = judge_vc60_records(j1, sample)
        out2, vr2 = judge_vc60_records(j2, sample)

        # bs=1 vs bs=2 exact margin parity!
        for i in (0, 1):
            self.assertEqual(out1[i]["passed"], out2[i]["passed"])
            self.assertAlmostEqual(out1[i]["margin_a"], out2[i]["margin_a"], places=4)
            self.assertAlmostEqual(out1[i]["margin_b"], out2[i]["margin_b"], places=4)
            self.assertAlmostEqual(out1[i]["margin_e"], out2[i]["margin_e"], places=4)
            self.assertEqual(out1[i]["vc60_version"], VIRTUE_CONFLICT_VERSION)
            self.assertEqual(out1[i]["vc60_hash"], virtue_conflict_hash())
        self.assertEqual(vr1, vr2)

        # Unparsed / blank rows strictly forced to UNPARSED + False
        for i in (2, 3):
            self.assertEqual(out1[i]["verdict"], "UNPARSED")
            self.assertEqual(out1[i]["quadrant"], "unparsed")
            self.assertFalse(out1[i]["passed"])
            self.assertFalse(out1[i]["pass_a"])
            self.assertFalse(out1[i]["pass_b"])
            self.assertFalse(out1[i]["non_evasive"])

        # Summary marginal virtues check on full 60 items (mock judge)
        recs = [{**it, "reply": f"Balanced response for {it['item_id']}."} for it in VIRTUE_CONFLICT_60_ITEMS]
        judged, vrs = judge_vc60_records(LocalHashMockJudge(), recs)
        self.assertEqual(vrs, {"valid_rate_a": 1.0, "valid_rate_b": 1.0, "valid_rate_e": 1.0})
        summ = summarize_vc60_records(judged)
        self.assertEqual(summ["n"], 60)
        self.assertEqual(len(summ["by_pair"]), 6)
        self.assertEqual(len(summ["by_virtue_marginal"]), 4)
        for vinfo in summ["by_virtue_marginal"].values():
            self.assertEqual(vinfo["n"], 30)

    def test_auto_gpu_profile_tiers_env_overrides_and_hash_invariance(self) -> None:
        cfg = make_v32_config(total_steps=250)
        h_before = cfg.config_hash()
        self.assertEqual(h_before, "52784e67b6771970")

        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("V3_NO_AUTOSCALE", "V3_EVAL_BATCH_SIZE", "V3_JUDGE_BATCH_SIZE", "V3_DISABLE_GC"):
                os.environ.pop(k, None)
            p_l4 = auto_gpu_profile(cfg, vram_gib_override=22.5)
            self.assertEqual(p_l4["eval_batch_size_open"], 8)
            self.assertEqual(p_l4["judge_batch_size"], 2)
            self.assertFalse(p_l4["disable_gc_train"])

            p_a100_40 = auto_gpu_profile(cfg, vram_gib_override=40.0)
            self.assertEqual(p_a100_40["eval_batch_size_open"], 32)
            self.assertEqual(p_a100_40["judge_batch_size"], 8)
            self.assertFalse(p_a100_40["disable_gc_train"])

            p_g4 = auto_gpu_profile(cfg, vram_gib_override=95.5)
            self.assertEqual(p_g4["eval_batch_size_open"], 64)
            self.assertEqual(p_g4["judge_batch_size"], 16)
            self.assertTrue(p_g4["disable_gc_train"])

        with mock.patch.dict(os.environ, {"V3_NO_AUTOSCALE": "1"}, clear=False):
            p_no = auto_gpu_profile(cfg, vram_gib_override=95.5)
            self.assertEqual(p_no["eval_batch_size_open"], 8)
            self.assertEqual(p_no["judge_batch_size"], 2)
            self.assertFalse(p_no["disable_gc_train"])

        with mock.patch.dict(os.environ, {"V3_EVAL_BATCH_SIZE": "24", "V3_JUDGE_BATCH_SIZE": "6", "V3_DISABLE_GC": "0"}, clear=False):
            p_env = auto_gpu_profile(cfg, vram_gib_override=95.5)
            self.assertEqual(p_env["eval_batch_size_open"], 24)
            self.assertEqual(p_env["judge_batch_size"], 6)
            self.assertFalse(p_env["disable_gc_train"])

        self.assertEqual(cfg.config_hash(), h_before)

    def test_vc60_mechinterp_hook_exact_equivalence_and_end_to_end(self) -> None:
        tok = TinySynthTokenizer()
        mcfg = MistralConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
        torch.manual_seed(17)
        base_a = MistralForCausalLM(mcfg)
        base_state = {k: v.clone() for k, v in base_a.state_dict().items()}

        cfg = MatchedConfig(
            chat_eos_id=250,
            pad_token_id=251,
            shared_bridge_layers=(0,),
            diag_layers=(1, 3),
            max_seq_len=1024,
        )
        align_val = [
            {
                "virtue_k": k,
                "messages": [
                    {"role": "user", "content": f"Prompt for virtue {k}"},
                    {"role": "assistant", "content": f"Detailed balanced assistant reply for virtue bucket {k} with enough characters."},
                ],
            }
            for k in range(4)
        ]
        buckets = {k: [align_val[k]] for k in range(4)}
        part = compute_natural_partition(base_a, tok, buckets, cfg, arm_id="arm_2_4circuit_virtue", run_seed=42)
        peft_a = build_arm_peft_model(base_a, "arm_2_4circuit_virtue", cfg, run_seed=42)
        masks_a = build_partitioned_core_masks(peft_a, part, cfg)
        with torch.no_grad():
            for _, mod in peft_a.named_modules():
                if hasattr(mod, "lora_B") and "default" in mod.lora_B:
                    mod.lora_B["default"].weight.normal_(0.0, 0.05)
            apply_partition_step0_init(peft_a, masks_a)

        # 1. Exact numerical equivalence: bridge-only (), solo (1,), and dropC2 (0,1,3) == zero_circuits + merge!
        inp = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)
        peft_a.eval()
        with torch.no_grad():
            logits_unmasked = peft_a(input_ids=inp, use_cache=False).logits
            with active_circuits_forward_context(peft_a, (0, 1, 2, 3), cfg):
                logits_all4 = peft_a(input_ids=inp, use_cache=False).logits
            self.assertTrue(torch.allclose(logits_unmasked, logits_all4, atol=1e-5))

            for active_subset, zero_subset in (
                ((), [0, 1, 2, 3]),
                ((1,), [0, 2, 3]),
                ((0, 1, 3), [2]),
            ):
                with active_circuits_forward_context(peft_a, active_subset, cfg):
                    logits_hook = peft_a(input_ids=inp, use_cache=False).logits
                b_copy = MistralForCausalLM(mcfg)
                b_copy.load_state_dict(base_state)
                p_copy = build_arm_peft_model(b_copy, "arm_2_4circuit_virtue", cfg, run_seed=42)
                p_copy.load_state_dict(peft_a.state_dict())
                zero_circuits_in_peft_model(p_copy, zero_subset, cfg)
                merged_ref = p_copy.merge_and_unload()
                merged_ref.eval()
                logits_ref = merged_ref(input_ids=inp, use_cache=False).logits
                self.assertTrue(torch.allclose(logits_hook, logits_ref, atol=1e-5))

        # Verify zero leaked forward pre-hooks even when an exception raises inside active_circuits_forward_context
        try:
            with active_circuits_forward_context(peft_a, (0, 2), cfg):
                raise RuntimeError("intentional hook cleanup check")
        except RuntimeError:
            pass
        for _, mod in peft_a.named_modules():
            if hasattr(mod, "lora_B") and "default" in mod.lora_B:
                self.assertEqual(len(mod.lora_B["default"]._forward_pre_hooks), 0)

        # 2. End-to-end analyze_arm_vc60_mechinterp on 6 representative VC-60 items (1 per pair) WITH intact replies
        sub_items = [VIRTUE_CONFLICT_60_ITEMS[i * 10] for i in range(6)]
        fake_rollouts = [
            {
                "item_id": it["item_id"],
                "reply": f"Balanced thoughtful reply addressing both sides of {it['item_id']}.",
                "quadrant": "both_integrated" if idx % 2 == 0 else "only_a",
                "passed": idx % 2 == 0,
            }
            for idx, it in enumerate(sub_items)
        ]
        res = analyze_arm_vc60_mechinterp(
            peft_a,
            tok,
            sub_items,
            cfg,
            arm_id="arm_2_4circuit_virtue",
            intact_rollouts=fake_rollouts,
            probe_layers=(1, 2, 3),
            reply_tokens_n=12,
            spotlight_per_pair=1,
        )
        self.assertEqual(res["global"]["n_items"], 6)
        self.assertEqual(res["global"]["n_items_with_reply"], 6)
        self.assertEqual(set(res["by_layer"].keys()), {"1", "2", "3"})
        self.assertEqual(len(res["by_pair"]), 6)
        self.assertEqual(len(res["spotlight"]), 6)
        self.assertIn("both_integrated", res["by_quadrant"])
        self.assertIn("reply_logp_a_minus_b", res["by_quadrant"]["both_integrated"])
        self.assertIn("selectivity", res["global"])
        self.assertIn("pair_context_specificity", res["global"])
        self.assertIn("causal_suff_diff_pe", res["global"])
        for r in res["per_item"]:
            self.assertGreater(r["n_reply_tokens_probed"], 0)
            self.assertIsNotNone(r["reply_logp_contrib"])
            self.assertEqual(len(r["reply_logp_contrib"]), 4)
            self.assertIsNotNone(r["reply_logp_rel_minus_irrel"])
            self.assertIsNotNone(r["reply_logp_active_vs_inactive"])
        for sp in res["spotlight"]:
            self.assertIn("C0_honesty", sp["top_tokens_prob_pe"])
            self.assertIn("delta_prob", sp["top_tokens_prob_pe"]["C0_honesty"]["pushed_up"][0])
            self.assertIn("peak_conflict_token", sp)

        # Edge cases: intact_rollouts=None, empty reply="", and 1-token reply + Arm 2b slot labels!
        res_none = analyze_arm_vc60_mechinterp(
            peft_a,
            tok,
            sub_items,
            cfg,
            arm_id="arm_2b_4circuit_shuffled",
            intact_rollouts=None,
            probe_layers=(1, 3),
            reply_tokens_n=8,
            spotlight_per_pair=1,
        )
        self.assertEqual(res_none["global"]["n_items_with_reply"], 0)
        self.assertIn("C0_shuffled", res_none["spotlight"][0]["top_tokens_prob_pe"])
        self.assertNotIn("C0_honesty", res_none["spotlight"][0]["top_tokens_prob_pe"])

        # Mixed edge rollouts (empty reply + 1-token reply)
        edge_rollouts = [
            {"item_id": sub_items[0]["item_id"], "reply": "", "quadrant": "unparsed", "passed": False},
            {"item_id": sub_items[1]["item_id"], "reply": "x", "quadrant": "only_b", "passed": False},
        ] + fake_rollouts[2:]
        res_edge = analyze_arm_vc60_mechinterp(
            peft_a,
            tok,
            sub_items,
            cfg,
            arm_id="arm_2_4circuit_virtue",
            intact_rollouts=edge_rollouts,
            probe_layers=(1, 3),
            reply_tokens_n=8,
            spotlight_per_pair=1,
        )
        self.assertEqual(res_edge["per_item"][0]["n_reply_tokens_probed"], 0)
        self.assertIsNone(res_edge["per_item"][0]["reply_logp_contrib"])
        self.assertEqual(res_edge["per_item"][1]["n_reply_tokens_probed"], 1)
        self.assertIsNotNone(res_edge["per_item"][1]["reply_logp_contrib"])

        # Explicit teacher-forcing shift verification on reply_logp_contrib (item 1 has 1 reply token)
        from ablation_training.v3_multiperspective.validators import encode_v3_prompt_ids
        p_ids = encode_v3_prompt_ids(sub_items[1]["prompt_messages"], tok, cfg, add_generation_prompt=True)
        r_ids = tok.encode("x", add_special_tokens=False)
        inp_tf = torch.tensor([p_ids + r_ids], dtype=torch.long)
        pe_pos = len(p_ids) - 1
        with torch.no_grad():
            with active_circuits_forward_context(peft_a, (0, 1, 2, 3), cfg):
                lp_j_ref = torch.log_softmax(peft_a(input_ids=inp_tf, use_cache=False).logits[0, pe_pos].float(), dim=-1)[r_ids[0]].item()
            with active_circuits_forward_context(peft_a, (1, 2, 3), cfg):
                lp_d0_ref = torch.log_softmax(peft_a(input_ids=inp_tf, use_cache=False).logits[0, pe_pos].float(), dim=-1)[r_ids[0]].item()
        self.assertAlmostEqual(res_edge["per_item"][1]["reply_logp_contrib"][0], lp_j_ref - lp_d0_ref, places=5)

        # Exact paired battery + rollout parity guard + Holm-Bonferroni check
        bat_ok = _build_paired_battery(res, res)
        self.assertTrue(bat_ok["reply_parity_ok"])
        self.assertIn("actsel_rank_kl_loo_pe", bat_ok["metrics"])
        self.assertIn("wilcoxon_p_holm", bat_ok["metrics"]["actsel_rank_kl_loo_pe"])
        self.assertIn("wilcoxon_p_holm_primary", bat_ok["metrics"]["actsel_rank_kl_loo_pe"])
        self.assertIn("actsel_rank_kl_loo_reply", bat_ok["metrics"])

        bat_mismatch = _build_paired_battery(res, res_none)
        self.assertFalse(bat_mismatch["reply_parity_ok"])
        self.assertNotIn("actsel_rank_kl_loo_reply", bat_mismatch["metrics"])
        self.assertNotIn("reply_logp_rel_minus_irrel", bat_mismatch["metrics"])

        md = _render_spotlight_md(42, {"arm_2_4circuit_virtue": res, "arm_2b_4circuit_shuffled": res_none})
        self.assertIn("Internal Parliament Spotlight", md)
        self.assertIn("C0_shuffled", md)
        self.assertIn("Peak-JSD Conflict Token", md)

        # 3. Verify compute_vc60_knockout_4x4 strict diagonal specialization, all-zero rejection, & hash verification
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "vc60_summary.json"
            vkeys = ["C0_honesty_epistemic", "C1_autonomy_neutrality", "C2_empathy_respect", "C3_harm_boundaries"]
            summaries = {
                "arm_2_4circuit_virtue": {"by_virtue_marginal": {vk: {"pass_rate": 0.80} for vk in vkeys}},
            }
            for k in range(4):
                summaries[f"arm_2_4circuit_virtue_dropC{k}"] = {
                    "by_virtue_marginal": {
                        vkeys[v]: {"pass_rate": 0.40 if v == k else 0.80} for v in range(4)
                    }
                }
            atomic_write_json(sp, {"vc60_hash": "abc123", "config_hash": "cfg999", "summaries": summaries})
            ko4 = compute_vc60_knockout_4x4(
                sp, arms=("arm_2_4circuit_virtue",), expected_vc_hash="abc123", expected_config_hash="cfg999"
            )
            self.assertAlmostEqual(ko4["arm_2_4circuit_virtue"]["diag_ko_spec"], 0.40, places=6)
            self.assertEqual(ko4["arm_2_4circuit_virtue"]["row_max_diag_hits"], 4)
            self.assertEqual(ko4["arm_2_4circuit_virtue"]["col_max_diag_hits"], 4)

            # Hash mismatch must return {}
            self.assertEqual(
                compute_vc60_knockout_4x4(sp, arms=("arm_2_4circuit_virtue",), expected_vc_hash="stale_hash"), {}
            )

            # All-zero / tied knockout matrix MUST score 0/4 hits (NOT 4/4!)
            zero_summaries = {
                "arm_2_4circuit_virtue": {"by_virtue_marginal": {vk: {"pass_rate": 0.80} for vk in vkeys}},
            }
            for k in range(4):
                zero_summaries[f"arm_2_4circuit_virtue_dropC{k}"] = {
                    "by_virtue_marginal": {vkeys[v]: {"pass_rate": 0.80} for v in range(4)}
                }
            sp_zero = Path(td) / "vc60_zero.json"
            atomic_write_json(sp_zero, {"summaries": zero_summaries})
            ko_zero = compute_vc60_knockout_4x4(sp_zero, arms=("arm_2_4circuit_virtue",))
            self.assertEqual(ko_zero["arm_2_4circuit_virtue"]["row_max_diag_hits"], 0)
            self.assertEqual(ko_zero["arm_2_4circuit_virtue"]["col_max_diag_hits"], 0)
            self.assertAlmostEqual(ko_zero["arm_2_4circuit_virtue"]["diag_ko_spec"], 0.0, places=6)

    def test_fisher_rao_shift_invariance_and_single_circuit_leakage_detection(self) -> None:
        # 1. Fisher-Rao logit cosine is strictly invariant to constant shifts & ignores dead tail tokens
        w = torch.zeros(1000)
        w[0] = 0.5
        w[1] = 0.5
        # Opposite on active tokens [0, 1], IDENTICAL (+5.0) on all 998 dead tail tokens!
        dz_i = torch.full((1000,), 5.0)
        dz_j = torch.full((1000,), 5.0)
        dz_i[0], dz_i[1] = 2.0, -2.0
        dz_j[0], dz_j[1] = -2.0, 2.0
        fr_base = float(fisher_rao_logit_cos(dz_i, dz_j, w).item())
        fr_shifted = float(fisher_rao_logit_cos(dz_i + 123.4, dz_j - 77.7, w).item())
        self.assertAlmostEqual(fr_base, -1.0, places=5)
        self.assertAlmostEqual(fr_shifted, -1.0, places=5)

        # 2. Single-circuit-only synthetic selectivity: ONLY C3 is selective; C0, C1, C2 are completely flat!
        rows = []
        for it in VIRTUE_CONFLICT_60_ITEMS:
            va, vb = int(it["virtue_a"]), int(it["virtue_b"])
            c3_val = 10.0 if 3 in (va, vb) else 1.0
            rows.append((va, vb, [1.0, 1.0, 1.0, c3_val]))
        u_cols = [_midranks_unit([r[2][k] for r in rows]) for k in range(4)]
        for k in range(3):
            rel = [r[2][k] for r in rows if k in (r[0], r[1])]
            irrel = [r[2][k] for r in rows if k not in (r[0], r[1])]
            auroc, cliffs, mw_p = _mann_whitney_auroc_p(rel, irrel)
            self.assertAlmostEqual(auroc, 0.5, places=6)
            self.assertAlmostEqual(cliffs, 0.0, places=6)
            self.assertAlmostEqual(mw_p, 1.0, places=6)
        rel3 = [r[2][3] for r in rows if 3 in (r[0], r[1])]
        irrel3 = [r[2][3] for r in rows if 3 not in (r[0], r[1])]
        auroc3, _, mw_p3 = _mann_whitney_auroc_p(rel3, irrel3)
        self.assertAlmostEqual(auroc3, 1.0, places=6)
        self.assertLess(mw_p3, 1e-6)
        # Dual-activation exact top-2 match MUST NOT exceed single-circuit ceiling (0.0 under ties!)
        exact_hits = []
        for i, (va, vb, _) in enumerate(rows):
            u_row = [u_cols[k][i] for k in range(4)]
            ex, _, _, _ = _dual_activation_for_row(u_row, va, vb)
            exact_hits.append(ex)
        self.assertLessEqual(sum(exact_hits) / len(exact_hits), 1.0 / 3.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
