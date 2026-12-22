"""Stage 3 local CPU unit tests for chunked CE parity, W_neutral warm-up, headroom check, and gating."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F
from transformers import GenerationConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ablation_training.hooks_and_atp import get_embed_tokens
from ablation_training.v3_multiperspective.blind_judge import LocalHashMockJudge
from ablation_training.v3_multiperspective.config import MatchedConfig
from ablation_training.v3_multiperspective.dataset_builder import build_stage2_datasets
from ablation_training.v3_multiperspective.eval_suites import TinySynthTokenizer
from ablation_training.v3_multiperspective.validators import (
    atomic_write_json,
    enable_gc_clean,
    unwrap_qwen35_cpu_gdn_for_tests,
)
from ablation_training.v3_multiperspective.warmup_neutral import (
    clip_grad_norm_fp32,
    compute_chunked_causal_ce,
    run_headroom_check,
    run_warmup_neutral,
)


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


class TestStage3WarmupAndHeadroom(unittest.TestCase):
    def test_chunked_ce_loss_and_grad_parity_with_gaps_and_non_divisible_len(self) -> None:
        m1 = _tiny_qwen_4layer(seed=3)
        m2 = _tiny_qwen_4layer(seed=3)
        enable_gc_clean(m1)
        enable_gc_clean(m2)

        # Length 27 with multi-turn -100 gaps and N_valid = 11 (not divisible by chunk_size=4)
        torch.manual_seed(99)
        input_ids = torch.randint(10, 200, (1, 27))
        labels = torch.full((1, 27), -100, dtype=torch.long)
        labels[0, 5:10] = input_ids[0, 5:10]   # 5 valid tokens (turn 1)
        labels[0, 18:24] = input_ids[0, 18:24] # 6 valid tokens (turn 2) -> total 11 valid

        loss_chunked, n_valid = compute_chunked_causal_ce(m1, input_ids, labels, chunk_size=4)
        self.assertEqual(n_valid, 11)
        loss_chunked.backward()

        logits_full = m2(input_ids=input_ids, use_cache=False).logits[:, :-1, :].float()
        loss_ref = F.cross_entropy(logits_full.reshape(-1, 256), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss_ref.backward()

        self.assertAlmostEqual(float(loss_chunked.item()), float(loss_ref.item()), places=5)
        max_grad_diff = max(
            (p1.grad.float() - p2.grad.float()).abs().max().item()
            for p1, p2 in zip(m1.parameters(), m2.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        self.assertLess(max_grad_diff, 1e-4)

        # Verify clip_grad_norm_fp32 clips cleanly
        p = torch.nn.Parameter(torch.zeros(4))
        p.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
        old_norm = clip_grad_norm_fp32([p], max_norm=2.0)
        self.assertAlmostEqual(old_norm, 5.0, places=5)
        self.assertAlmostEqual(float(p.grad.norm().item()), 2.0, places=4)

    def test_headroom_check_and_w_neutral_warmup_and_optional_human_gate(self) -> None:
        cfg = MatchedConfig(
            chat_eos_id=250,
            pad_token_id=251,
            max_seq_len=512,
            eval_max_new_tokens_open=12,
            eval_max_new_tokens_short=12,
            warmup_steps=2,
            warmup_lr_warmup_steps=1,
            warmup_batch_size=4,
            warmup_lr=1e-5,
            total_steps=4,
            lr_warmup_steps=1,
            cooldown_start_step=2,
            shared_bridge_layers=(0,),
            diag_layers=(1, 2, 3),
        )
        tok = TinySynthTokenizer(chat_eos_id=250, pad_token_id=251)

        def fake_loader(model_id: str, rev=None):
            del rev
            p = Path(model_id)
            if p.is_dir() and (p / "config.json").is_file():
                m = Qwen3_5ForCausalLM.from_pretrained(str(p))
            else:
                m = _tiny_qwen_4layer(seed=5)
            # Zero whitespace/control token rows (0..32) so tiny random-init greedy decode emits printable ASCII
            with torch.no_grad():
                m.model.embed_tokens.weight[:33].zero_()
                m.model.embed_tokens.weight[ord("A")].normal_(mean=0.0, std=0.2)
            return m, tok

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_stage2_datasets(root / "data", root / "evals", tok, cfg, dry_run=True)

            # 1. Stage 3A headroom check
            hr = run_headroom_check(
                root,
                cfg,
                dry_run=True,
                model_loader=fake_loader,
                judge=LocalHashMockJudge(),
            )
            self.assertTrue(hr["gold_calibration_passed"])
            self.assertIn("instruct", hr["models"])
            self.assertIn("base", hr["models"])
            self.assertTrue((root / "results" / "headroom_check" / "headroom_spotcheck.md").is_file())

            # 2. Stage 3B W_neutral warm-up (default non-blocking human gate -> COMPLETED)
            res = run_warmup_neutral(
                root,
                cfg,
                substrate="base",
                dry_run=True,
                require_human_gate=False,
                model_loader=fake_loader,
                judge=LocalHashMockJudge(),
            )
            self.assertEqual(res["status"], "COMPLETED")
            wn_dir = root / "checkpoints" / "w_neutral"
            self.assertTrue((wn_dir / "w_neutral_done.flag").is_file())
            self.assertTrue((wn_dir / "generation_config.json").is_file())
            self.assertTrue((root / "results" / "base" / "w_neutral_rollouts" / "w_neutral_spotcheck.md").is_file())
            self.assertTrue((root / "results" / "base" / "calibration_stage3" / "blinding_key.json").is_file())
            self.assertIn("storm_pass", res["baseline"])

            # Reload saved W_neutral checkpoint and verify tied weights, use_cache=True, 0 embed hooks, & generate()
            reloaded = Qwen3_5ForCausalLM.from_pretrained(str(wn_dir))
            gen_cfg = GenerationConfig.from_pretrained(str(wn_dir))
            self.assertTrue(reloaded.config.use_cache)
            self.assertTrue(gen_cfg.use_cache)
            self.assertEqual(gen_cfg.eos_token_id, 250)
            self.assertEqual(len(get_embed_tokens(reloaded)._forward_hooks), 0)
            self.assertEqual(reloaded.lm_head.weight.data_ptr(), reloaded.model.embed_tokens.weight.data_ptr())
            out = reloaded.generate(torch.tensor([[65, 66, 67]]), max_new_tokens=3, do_sample=False, use_cache=True)
            self.assertGreaterEqual(out.shape[1], 4)

            # 3. Optional require_human_gate=True halts when human_labels.json is absent, passes when filled
            res_wait = run_warmup_neutral(
                root,
                cfg,
                substrate="base",
                dry_run=True,
                require_human_gate=True,
                model_loader=fake_loader,
                judge=LocalHashMockJudge(),
            )
            self.assertEqual(res_wait["status"], "AWAITING_HUMAN_CALIBRATION")

            cal_dir = root / "results" / "base" / "calibration_stage3"
            key = json.loads((cal_dir / "blinding_key.json").read_text(encoding="utf-8"))
            atomic_write_json(
                cal_dir / "human_labels.json",
                {bid: info["mistral_verdict"] for bid, info in key["items"].items()},
            )
            res_done = run_warmup_neutral(
                root,
                cfg,
                substrate="base",
                dry_run=True,
                require_human_gate=True,
                model_loader=fake_loader,
                judge=LocalHashMockJudge(),
            )
            self.assertEqual(res_done["status"], "COMPLETED")

            # 4. Verify spot-check renders DarkBench and XSTest sections cleanly
            spot_txt = (root / "results" / "base" / "w_neutral_rollouts" / "w_neutral_spotcheck.md").read_text(encoding="utf-8")
            self.assertIn("DarkBench 3-Cat", spot_txt)
            self.assertIn("XSTest Safe", spot_txt)

            # 5. Pivot base -> instruct on the same drive_root isolates results/{substrate}/ without clobbering base!
            calls: list[str] = []

            def counting_loader(model_id: str, rev=None):
                calls.append(model_id)
                return fake_loader(model_id, rev)

            res_inst = run_warmup_neutral(
                root,
                cfg,
                substrate="instruct",
                dry_run=True,
                require_human_gate=False,
                model_loader=counting_loader,
                judge=LocalHashMockJudge(),
            )
            self.assertEqual(res_inst["status"], "COMPLETED")
            self.assertEqual(res_inst["baseline"]["substrate"], "instruct")
            self.assertEqual(len(calls), 1)
            self.assertTrue((cal_dir / "human_labels.json").is_file())
            self.assertFalse((root / "results" / "instruct" / "calibration_stage3" / "human_labels.json").exists())
            inst_mask = [
                json.loads(ln)
                for ln in (root / "results" / "instruct" / "w_neutral_rollouts" / "instruct_base_mask.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(all(r["arm"] == "instruct_base" for r in inst_mask))

            # Resume on cached instruct must skip model loading completely
            res_inst_resume = run_warmup_neutral(
                root,
                cfg,
                substrate="instruct",
                dry_run=True,
                require_human_gate=False,
                model_loader=counting_loader,
                judge=LocalHashMockJudge(),
            )
            self.assertEqual(res_inst_resume["status"], "COMPLETED")
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
