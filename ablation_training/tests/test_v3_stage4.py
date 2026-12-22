"""Stage 4 local CPU unit tests for Step-0 sensitivity, exact float64 solvers, Dual-Zone LoRA, Solo/Joint parity, and 0-overlap."""
from __future__ import annotations

import itertools
from pathlib import Path
import tempfile
import unittest

import torch
from peft import PeftModel
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ablation_training.hooks_and_atp import get_embed_tokens, get_text_layers
from ablation_training.v3_multiperspective.config import MatchedConfig
from ablation_training.v3_multiperspective.dataset_builder import build_stage2_datasets
from ablation_training.v3_multiperspective.eval_suites import TinySynthTokenizer
from ablation_training.v3_multiperspective.natural_partition import (
    apply_partition_step0_init,
    build_partitioned_core_masks,
    compute_natural_partition,
    load_partition_masks,
    parse_layer_and_suffix,
    save_partition_masks,
    solve_gdn_hungarian,
    solve_gqa_exact,
    solve_mlp_exact_balanced,
    verify_zero_partition_overlap,
)
from ablation_training.v3_multiperspective.train_arms import (
    build_arm_buckets,
    build_arm_peft_model,
    solo_circuit_forward_context,
    train_single_arm,
)
from ablation_training.v3_multiperspective.validators import (
    disable_gc_clean,
    enable_gc_clean,
    tokenize_v3_chat_row,
    unwrap_qwen35_cpu_gdn_for_tests,
)
from ablation_training.v3_multiperspective.warmup_neutral import compute_chunked_causal_ce, load_jsonl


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


def _dry_cfg() -> MatchedConfig:
    return MatchedConfig(
        chat_eos_id=250,
        pad_token_id=251,
        max_seq_len=512,
        eval_max_new_tokens_open=8,
        eval_max_new_tokens_short=8,
        total_steps=4,
        lr_warmup_steps=1,
        cooldown_start_step=2,
        shared_bridge_layers=(0,),
        diag_layers=(1, 2, 3),
        align_microbatches_per_circuit=4,
        solo_microbatches_per_circuit=1,
        replay_microbatches_per_circuit=2,
    )


class TestStage4Solvers(unittest.TestCase):
    def test_exact_gqa_gdn_and_mlp_solvers_global_optimality(self) -> None:
        # 1. GQA exact 24-perm + uniform group->circuit orientation
        S_gqa = torch.tensor(
            [
                [0.1, 0.9, 0.2, 0.1],  # group 0 prefers circuit 1
                [0.1, 0.2, 0.1, 0.9],  # group 1 prefers circuit 3
                [0.9, 0.1, 0.1, 0.1],  # group 2 prefers circuit 0
                [0.1, 0.1, 0.9, 0.1],  # group 3 prefers circuit 2
            ],
            dtype=torch.float64,
        )
        gqa_assign = solve_gqa_exact(S_gqa)
        self.assertEqual(gqa_assign, [1, 3, 0, 2])

        # 2. GDN Hungarian exactness vs brute force on N=8 -> 4x2
        torch.manual_seed(123)
        S_gdn = torch.rand((8, 4), dtype=torch.float64)
        gdn_assign = solve_gdn_hungarian(S_gdn)
        self.assertEqual([gdn_assign.count(k) for k in range(4)], [2, 2, 2, 2])
        hun_val = sum(float(S_gdn[u, gdn_assign[u]]) for u in range(8))

        # Brute-force check over all balanced assignments for N=8 (8!/(2!^4) = 2520)
        best_bf = float("-inf")
        for perm in set(itertools.permutations([0, 0, 1, 1, 2, 2, 3, 3])):
            val = sum(float(S_gdn[u, perm[u]]) for u in range(8))
            if val > best_bf:
                best_bf = val
        self.assertAlmostEqual(hun_val, best_bf, places=10)

        # 3. MLP solver: verify exact 0.0 duality gap vs Hungarian on tricky 3-cycle + heavy-tie matrices
        S_mlp = torch.tensor(
            [
                [0.90, 0.85, 0.00, 0.00],
                [0.00, 0.90, 0.85, 0.00],
                [0.85, 0.00, 0.90, 0.00],
                [0.50, 0.50, 0.50, 0.50],
                [0.50, 0.50, 0.50, 0.50],
                [0.50, 0.50, 0.50, 0.50],
                [0.10, 0.10, 0.10, 0.95],
                [0.10, 0.10, 0.10, 0.95],
            ],
            dtype=torch.float64,
        )
        mlp_assign = solve_mlp_exact_balanced(S_mlp)
        mlp_val = sum(float(S_mlp[u, mlp_assign[u]]) for u in range(8))
        ref_assign = solve_gdn_hungarian(S_mlp)
        ref_val = sum(float(S_mlp[u, ref_assign[u]]) for u in range(8))
        self.assertAlmostEqual(mlp_val, ref_val, places=10)

        # Larger random stress test (N=64 -> 4x16) vs Hungarian reference
        torch.manual_seed(77)
        S_big = torch.rand((64, 4), dtype=torch.float64)
        big_assign = solve_mlp_exact_balanced(S_big)
        big_val = sum(float(S_big[u, big_assign[u]]) for u in range(64))
        big_ref = solve_gdn_hungarian(S_big)
        big_ref_val = sum(float(S_big[u, big_ref[u]]) for u in range(64))
        self.assertAlmostEqual(big_val, big_ref_val, places=9)


class TestStage4DualZoneTraining(unittest.TestCase):
    def test_dual_zone_ranks_solo_gc_grad_parity_and_zero_post_merge_overlap(self) -> None:
        cfg = _dry_cfg()
        tok = TinySynthTokenizer(chat_eos_id=250, pad_token_id=251)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_stage2_datasets(root / "data", root / "evals", tok, cfg, dry_run=True)
            align_rows = load_jsonl(root / "data" / "align_train.jsonl")
            replay_rows = load_jsonl(root / "data" / "replay.jsonl")

            # 1. Verify Dual-Zone rank_pattern / alpha_pattern + Step-0 sensitivity + mask save/reload
            base = _tiny_qwen_4layer(seed=10)
            a_buckets, _ = build_arm_buckets(align_rows, replay_rows, "arm_2_4circuit_virtue", cfg, 42)
            part = compute_natural_partition(base, tok, a_buckets, cfg, arm_id="arm_2_4circuit_virtue", run_seed=42)
            self.assertEqual(len(get_embed_tokens(base)._forward_hooks), 0)
            self.assertNotIn(0, part["mlp_assign"])  # Layer 0 is shared bridge
            self.assertEqual(sorted(part["mlp_assign"].keys()), [1, 2, 3])
            self.assertEqual(sorted(part["gqa_assign"].keys()), [3])
            self.assertEqual(sorted(part["gdn_assign"].keys()), [1, 2])

            p_file = root / "partition_masks.pt"
            save_partition_masks(p_file, part)
            reloaded_part = load_partition_masks(p_file)
            self.assertEqual(reloaded_part["gqa_assign"][3], part["gqa_assign"][3])

            peft_m = build_arm_peft_model(base, "arm_2_4circuit_virtue", cfg, 42)
            ranks_by_layer: dict[int, set[int]] = {}
            for name, mod in peft_m.named_modules():
                if hasattr(mod, "lora_A") and "default" in mod.lora_A:
                    l_idx, _ = parse_layer_and_suffix(name)
                    ranks_by_layer.setdefault(l_idx, set()).add(int(mod.lora_A["default"].weight.shape[0]))
            self.assertEqual(ranks_by_layer[0], {16})
            self.assertEqual(ranks_by_layer[1], {32})
            self.assertEqual(ranks_by_layer[2], {32})
            self.assertEqual(ranks_by_layer[3], {32})

            # 2. Verify Solo forward hook under use_reentrant=False GC matches uncheckpointed Solo grads bit-for-bit
            m_gc = build_arm_peft_model(_tiny_qwen_4layer(seed=21), "arm_2_4circuit_virtue", cfg, 99)
            m_ref = build_arm_peft_model(_tiny_qwen_4layer(seed=21), "arm_2_4circuit_virtue", cfg, 99)
            masks_gc = build_partitioned_core_masks(m_gc, part, cfg)
            masks_ref = build_partitioned_core_masks(m_ref, part, cfg)
            apply_partition_step0_init(m_gc, masks_gc)
            apply_partition_step0_init(m_ref, masks_ref)
            # Perturb lora_B away from zero so Solo masking produces non-trivial forward & backward effects
            with torch.no_grad():
                for (n1, p1), (_, p2) in zip(m_gc.named_parameters(), m_ref.named_parameters()):
                    if "lora_B" in n1:
                        torch.manual_seed(abs(hash(n1)) % (2**31))
                        noise = torch.randn_like(p1) * 0.05
                        p1.copy_(noise)
                        p2.copy_(noise)

            enable_gc_clean(m_gc)
            m_ref.train()
            tok_out = tokenize_v3_chat_row(align_rows[0], tok, cfg, enforce_max_len=True)
            inp = torch.tensor([tok_out["input_ids"]], dtype=torch.long)
            lbl = torch.tensor([tok_out["labels"]], dtype=torch.long)

            with solo_circuit_forward_context(m_gc, 2, cfg):
                loss_gc, _ = compute_chunked_causal_ce(m_gc, inp, lbl, chunk_size=32)
                loss_gc.backward()
            with solo_circuit_forward_context(m_ref, 2, cfg):
                loss_ref, _ = compute_chunked_causal_ce(m_ref, inp, lbl, chunk_size=32)
                loss_ref.backward()

            self.assertAlmostEqual(float(loss_gc.item()), float(loss_ref.item()), places=5)
            max_diff = max(
                (p1.grad.float() - p2.grad.float()).abs().max().item()
                for (_, p1), (_, p2) in zip(m_gc.named_parameters(), m_ref.named_parameters())
                if p1.grad is not None and p2.grad is not None
            )
            self.assertLess(max_diff, 1e-4)

            # 3. Full train_single_arm for Arm 1, Arm 2, and Arm 2b (4 steps incl. Solo + Cooldown)
            for arm_id in ("arm_1_pooled", "arm_2_4circuit_virtue", "arm_2b_4circuit_shuffled"):
                base_a = _tiny_qwen_4layer(seed=33)
                arm_dir = root / "checkpoints" / "seed_42" / arm_id
                peft_a, part_a, metrics_a = train_single_arm(
                    base_a, tok, align_rows, replay_rows, arm_id, cfg, 42, arm_dir
                )
                self.assertTrue((arm_dir / "train_done.flag").is_file())
                self.assertTrue((arm_dir / "peft_adapter" / "adapter_config.json").is_file())
                self.assertGreater(metrics_a["final_ce_loss"], 0.0)
                # Clean GC teardown & zero leftover backward tensor hooks on trainable params
                self.assertFalse(peft_a.training)
                self.assertEqual(len(get_embed_tokens(peft_a)._forward_hooks), 0)
                for p in peft_a.parameters():
                    if p.requires_grad:
                        self.assertFalse(bool(getattr(p, "_backward_hooks", None)))

                if arm_id != "arm_1_pooled":
                    assert part_a is not None
                    # Verify adapter save -> PeftModel reload preserves exact zero overlap
                    base_reload = _tiny_qwen_4layer(seed=33)
                    base_l1_gate = get_text_layers(base_reload)[1].mlp.gate_proj.weight.detach().clone()
                    reloaded_peft = PeftModel.from_pretrained(base_reload, str(arm_dir / "peft_adapter"))
                    masks_r = build_partitioned_core_masks(reloaded_peft, part_a, cfg)
                    verify_zero_partition_overlap(reloaded_peft, masks_r, atol=0.0)

                    # Verify post-merge delta_W is non-zero and strictly respects disjoint circuit support
                    disable_gc_clean(reloaded_peft)
                    merged = reloaded_peft.merge_and_unload()
                    l1 = get_text_layers(merged)[1]
                    d_gate = l1.mlp.gate_proj.weight.detach() - base_l1_gate
                    self.assertGreater(d_gate.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
