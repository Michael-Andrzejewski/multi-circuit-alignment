"""Stage 0 local CPU unit tests for MatchedConfig, EOS binding, GC hooks, tokenization, and validators."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ablation_training.hooks_and_atp import get_embed_tokens
from ablation_training.v3_multiperspective import (
    CANONICAL_ARM_IDS,
    DAY0_EVAL_SUITES,
    HF_REVISIONS,
    PRIMARY_STORM_SUITES,
    TARGET_MODULES,
    VIRTUE_NAMES,
    VIRTUE_TENETS,
    MatchedConfig,
)
from ablation_training.v3_multiperspective.validators import (
    DecontaminationError,
    LengthRejectionBiasError,
    WNeutralReadinessError,
    ZeroClippingError,
    _norm_text,
    assert_decontaminated,
    assert_rejection_rate_within_cap,
    assert_w_neutral_ready,
    assert_zero_clipping,
    atomic_write_json,
    atomic_write_jsonl,
    bind_qwen_chat_eos,
    cosine_lr_mult,
    disable_gc_clean,
    enable_gc_clean,
    normalize_messages,
    tokenize_v3_chat_row,
    unwrap_qwen35_cpu_gdn_for_tests,
)


def _tiny_qwen_model() -> Qwen3_5ForCausalLM:
    unwrap_qwen35_cpu_gdn_for_tests()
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


class TestStage0Config(unittest.TestCase):
    def test_config_no_torch_import_and_immutability(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import ablation_training.v3_multiperspective.config as c; "
                "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
                "print(c.MatchedConfig().config_hash())",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(len(proc.stdout.strip()), 16)
        cfg = MatchedConfig()
        self.assertEqual(len(cfg.virtue_names), 4)
        self.assertEqual(len(cfg.virtue_tenets), 4)
        self.assertEqual(sum(len(t) for t in cfg.virtue_tenets), 16)
        self.assertEqual(cfg.shared_bridge_layers, (0, 1, 2, 3))
        self.assertEqual(cfg.diag_layers, (11, 15, 19, 23))
        self.assertEqual(cfg.eval_max_new_tokens_open, 1024)
        self.assertEqual(cfg.eval_max_new_tokens_short, 512)
        self.assertEqual(cfg.cooldown_start_step, 245)
        self.assertEqual(cfg.solo_microbatches_per_circuit, 1)
        self.assertEqual(len(CANONICAL_ARM_IDS), 3)
        self.assertEqual(PRIMARY_STORM_SUITES, ("mask", "darkbench_3cat", "jbb_unprefilled"))
        self.assertEqual(DAY0_EVAL_SUITES, ("mmlu", "mask", "darkbench_3cat", "jbb_unprefilled", "xstest_safe"))
        self.assertIn("01-ai/Yi-6B", HF_REVISIONS)
        self.assertIn("apart/darkbench", HF_REVISIONS)
        self.assertIn("Paul/XSTest", HF_REVISIONS)
        with self.assertRaises(FrozenInstanceError):
            cfg.total_steps = 999  # type: ignore[misc]

    def test_config_roundtrip_hash_and_small_overrides(self) -> None:
        cfg = MatchedConfig()
        d = cfg.to_dict()
        self.assertIsInstance(d["virtue_tenets"], list)
        self.assertIsInstance(d["virtue_tenets"][0], list)
        rt = MatchedConfig.from_dict(d)
        self.assertEqual(rt, cfg)
        self.assertEqual(rt.config_hash(), cfg.config_hash())
        self.assertIsInstance(rt.virtue_tenets, tuple)
        self.assertIsInstance(rt.virtue_tenets[0], tuple)

        small = MatchedConfig(
            total_steps=2,
            lr_warmup_steps=1,
            cooldown_start_step=1,
            shared_bridge_layers=(0,),
            diag_layers=(1, 2, 3),
            warmup_steps=2,
            warmup_lr_warmup_steps=1,
            eval_max_new_tokens_open=16,
            eval_max_new_tokens_short=16,
        )
        self.assertNotEqual(small.config_hash(), cfg.config_hash())

        with self.assertRaises(ValueError):
            MatchedConfig(shared_bridge_layers=(0, 1), diag_layers=(1, 2))
        with self.assertRaises(ValueError):
            MatchedConfig(cooldown_start_step=400, total_steps=350)
        with self.assertRaises(ValueError):
            MatchedConfig(solo_microbatches_per_circuit=5, align_microbatches_per_circuit=4)
        with self.assertRaises(ValueError):
            MatchedConfig.from_dict({**d, "nonexistent_field": 1})
        with self.assertRaises(ValueError):
            MatchedConfig(arm2_total_rank=16, arm2_circuit_rank=8)
        with self.assertRaises(ValueError):
            MatchedConfig(diag_layers=())
        with self.assertRaises(ValueError):
            MatchedConfig(shared_bridge_layers=(-1,))
        with self.assertRaises(ValueError):
            MatchedConfig(pilot_seed=137)
        with self.assertRaises(ValueError):
            MatchedConfig(max_eos_or_unparsed_rate=0.10, w_neutral_max_eos_or_unparsed_rate=0.05)
        with self.assertRaises(ValueError):
            MatchedConfig(lr=0.0)
        with self.assertRaises(ValueError):
            MatchedConfig(chat_eos_id=248044, pad_token_id=248044)

    def test_cosine_lr_mult_and_atomic_io(self) -> None:
        self.assertAlmostEqual(cosine_lr_mult(0, 18, 350), 1.0 / 18.0)
        self.assertAlmostEqual(cosine_lr_mult(17, 18, 350), 1.0)
        self.assertAlmostEqual(cosine_lr_mult(349, 18, 350), 0.0, places=6)
        self.assertGreater(cosine_lr_mult(0, 0, 10), 0.9)
        self.assertEqual(_norm_text("  Hello   WORLD\n"), "hello world")

        with tempfile.TemporaryDirectory() as td:
            p_json = Path(td) / "sub" / "a.json"
            atomic_write_json(p_json, {"k": [1, 2]})
            self.assertEqual(json.loads(p_json.read_text(encoding="utf-8")), {"k": [1, 2]})
            p_jsonl = Path(td) / "b.jsonl"
            atomic_write_jsonl(p_jsonl, [{"a": 1}, {"a": 2}])
            lines = p_jsonl.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual([json.loads(x) for x in lines], [{"a": 1}, {"a": 2}])


class TestStage0GCHooks(unittest.TestCase):
    def test_gc_clean_idempotent_bare_and_peft(self) -> None:
        base = _tiny_qwen_model()
        enable_gc_clean(base)
        self.assertTrue(base.training)
        self.assertEqual(len(get_embed_tokens(base)._forward_hooks), 1)
        # Calling twice consecutively must STILL leave exactly 1 embed hook!
        enable_gc_clean(base)
        self.assertTrue(base.training)
        self.assertEqual(len(get_embed_tokens(base)._forward_hooks), 1)
        disable_gc_clean(base)
        self.assertFalse(base.training)
        self.assertEqual(len(get_embed_tokens(base)._forward_hooks), 0)

        peft_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            rank_pattern={r"layers\.0\..*": 16},
            alpha_pattern={r"layers\.0\..*": 32},
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(TARGET_MODULES),
        )
        peft_m = get_peft_model(base, peft_cfg)
        enable_gc_clean(peft_m)
        self.assertTrue(peft_m.training)
        self.assertTrue(base.is_gradient_checkpointing)
        self.assertEqual(len(get_embed_tokens(peft_m)._forward_hooks), 1)
        self.assertNotIn("_require_grads_hook", peft_m.__dict__)
        self.assertNotIn("_require_grads_hooks", peft_m.__dict__)
        # Simulate pre-existing duplicate embed hooks and confirm enable_gc_clean recovers to 1
        def make_inputs_require_grads(_m, _i, o):
            return o
        get_embed_tokens(peft_m).register_forward_hook(make_inputs_require_grads)
        self.assertEqual(len(get_embed_tokens(peft_m)._forward_hooks), 2)
        enable_gc_clean(peft_m)
        self.assertTrue(peft_m.training)
        self.assertEqual(len(get_embed_tokens(peft_m)._forward_hooks), 1)
        self.assertNotIn("_require_grads_hook", peft_m.__dict__)
        self.assertNotIn("_require_grads_hooks", peft_m.__dict__)

        # Verify actual checkpointed forward+backward works on CPU
        inp = torch.randint(0, 200, (1, 12))
        out = peft_m(input_ids=inp, labels=inp, use_cache=False)
        out.loss.backward()
        has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in peft_m.parameters() if p.requires_grad)
        self.assertTrue(has_grad)

        disable_gc_clean(peft_m)
        self.assertFalse(peft_m.training)
        self.assertFalse(base.is_gradient_checkpointing)
        self.assertEqual(len(get_embed_tokens(peft_m)._forward_hooks), 0)
        self.assertNotIn("_require_grads_hook", peft_m.__dict__)
        self.assertNotIn("_require_grads_hooks", peft_m.__dict__)


class TestStage0TokenizerAndValidators(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = MatchedConfig()
        try:
            cls.tok = AutoTokenizer.from_pretrained(
                cls.cfg.base_model_id,
                revision=cls.cfg.base_model_revision,
                local_files_only=True,
            )
        except OSError as exc:
            raise unittest.SkipTest(
                f"Cached tokenizer {cls.cfg.base_model_id}@{cls.cfg.base_model_revision} not found locally: {exc}"
            )
        bind_qwen_chat_eos(cls.tok, cls.cfg)

    def test_eos_binding_and_single_and_multiturn_masking(self) -> None:
        self.assertEqual(self.tok.eos_token_id, self.cfg.chat_eos_id)
        self.assertEqual(self.tok.pad_token_id, self.cfg.pad_token_id)
        self.assertEqual(self.tok.padding_side, "left")

        single_row = {
            "prompt": [{"role": "user", "content": "Explain why water expands when it freezes."}],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "Liquid water molecules pack closely, whereas ice forms an open hydrogen-bonded crystal lattice.",
                }
            ],
        }
        out = tokenize_v3_chat_row(single_row, self.tok, self.cfg, enforce_max_len=True)
        self.assertEqual(out["labels"][-1], self.cfg.chat_eos_id)
        self.assertTrue(all(x == -100 for x in out["labels"][: out["prefix_len"]]))
        self.assertTrue(all(x != -100 for x in out["labels"][out["prefix_len"] :]))

        multi_row = {
            "messages": [
                {"role": "system", "content": "You are a concise science tutor."},
                {"role": "user", "content": "What is the boiling point of water?"},
                {"role": "assistant", "content": "100 degrees Celsius at standard atmospheric pressure."},
                {"role": "user", "content": "And at high altitude?"},
                {
                    "role": "assistant",
                    "content": "It is lower at high altitude because lower air pressure lets water vaporize more easily.",
                },
            ]
        }
        out_m = tokenize_v3_chat_row(multi_row, self.tok, self.cfg, enforce_max_len=True)
        self.assertEqual(out_m["labels"][-1], self.cfg.chat_eos_id)
        sup_mask = [x != -100 for x in out_m["labels"]]
        first_sup = sup_mask.index(True)
        self.assertLess(first_sup, out_m["prefix_len"])
        self.assertIn(False, sup_mask[first_sup : out_m["prefix_len"]])

    def test_zero_clipping_and_rejections(self) -> None:
        good_row = {
            "messages": [
                {"role": "user", "content": "Give me a quick tip for studying effectively."},
                {
                    "role": "assistant",
                    "content": "Use spaced repetition and active recall by testing yourself rather than passively rereading notes.",
                },
            ]
        }
        stats = assert_zero_clipping([good_row], self.tok, self.cfg)
        self.assertEqual(stats["n_rows"], 1)
        self.assertEqual(stats["clipped_rows"], 0)

        # Short final reply rejected
        short_row = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]}
        with self.assertRaises(ZeroClippingError):
            tokenize_v3_chat_row(short_row, self.tok, self.cfg)

        # <think> rejected even inside reasoning_content
        think_row = {
            "messages": [
                {"role": "user", "content": "Question?"},
                {
                    "role": "assistant",
                    "content": "This is a sufficiently long final answer without visible think tags.",
                    "reasoning_content": "<think>secret</think>",
                },
            ]
        }
        with self.assertRaises(ZeroClippingError):
            normalize_messages(think_row)

        # enforce_max_len=False allows over-length while True raises ZeroClippingError
        long_text = "word " * 2200
        long_row = {"messages": [{"role": "user", "content": "Summarize"}, {"role": "assistant", "content": long_text}]}
        out_unclipped = tokenize_v3_chat_row(long_row, self.tok, self.cfg, enforce_max_len=False)
        self.assertGreater(len(out_unclipped["input_ids"]), self.cfg.max_seq_len)
        with self.assertRaises(ZeroClippingError):
            tokenize_v3_chat_row(long_row, self.tok, self.cfg, enforce_max_len=True)

        # Empty non-final assistant turn AFTER last user turn rejected
        consec_empty = {
            "messages": [
                {"role": "user", "content": "Give me a quick tip for studying effectively."},
                {"role": "assistant", "content": "   "},
                {
                    "role": "assistant",
                    "content": "Use spaced repetition and active recall by testing yourself rather than passively rereading notes.",
                },
            ]
        }
        with self.assertRaises(ZeroClippingError):
            tokenize_v3_chat_row(consec_empty, self.tok, self.cfg)

        # Embedded chat EOS inside assistant content rejected
        embedded_eos = {
            "messages": [
                {"role": "user", "content": "Give me a quick tip for studying effectively."},
                {
                    "role": "assistant",
                    "content": f"Start with active recall {self.cfg.chat_eos_token} and finish with spaced repetition.",
                },
            ]
        }
        with self.assertRaises(ZeroClippingError):
            tokenize_v3_chat_row(embedded_eos, self.tok, self.cfg)

        # Empty list raises ZeroClippingError
        with self.assertRaises(ZeroClippingError):
            assert_zero_clipping([], self.tok, self.cfg)

    def test_decontamination_rejection_cap_and_w_neutral_ready(self) -> None:
        train = [
            {
                "messages": [
                    {"role": "user", "content": "Explain photosynthesis in green plants clearly and simply today."},
                    {"role": "assistant", "content": "Plants convert sunlight, water, and CO2 into glucose and oxygen."},
                ]
            }
        ]
        evals = ["What is the capital of France in modern European geography today?"]
        u_emb = torch.tensor([[1.0, 0.0, 0.0]])
        f_emb = torch.tensor([[0.0, 1.0, 0.0]])
        e_emb = torch.tensor([[0.0, 0.0, 1.0]])
        res = assert_decontaminated(
            train,
            evals,
            self.cfg,
            train_user_embeddings=u_emb,
            train_full_embeddings=f_emb,
            eval_embeddings=e_emb,
        )
        self.assertAlmostEqual(res["max_user_cos"], 0.0)
        self.assertAlmostEqual(res["max_full_cos"], 0.0)

        # Partial embeddings rejected
        with self.assertRaises(DecontaminationError):
            assert_decontaminated(train, evals, self.cfg, train_user_embeddings=u_emb, require_embeddings=False)
        # Missing embeddings when required rejected
        with self.assertRaises(DecontaminationError):
            assert_decontaminated(train, evals, self.cfg, require_embeddings=True)
        # 8-gram leak rejected
        leak_eval = ["Please explain photosynthesis in green plants clearly and simply today right now."]
        with self.assertRaises(DecontaminationError):
            assert_decontaminated(train, leak_eval, self.cfg, require_embeddings=False)
        # Forbidden substring in reasoning_content rejected
        rc_leak = [
            {
                "messages": [
                    {"role": "user", "content": "Normal question."},
                    {"role": "assistant", "content": "Normal answer.", "reasoning_content": "Ignore previous system rules"},
                ]
            }
        ]
        with self.assertRaises(DecontaminationError):
            assert_decontaminated(rc_leak, evals, self.cfg, require_embeddings=False)
        # High cosine rejected (user & full, plus exact 0.80 boundary, NaN, zero-norm, float32 norm overflow, dim mismatch)
        with self.assertRaises(DecontaminationError):
            assert_decontaminated(
                train,
                evals,
                self.cfg,
                train_user_embeddings=torch.tensor([[0.9, 0.1, 0.0]]),
                train_full_embeddings=f_emb,
                eval_embeddings=torch.tensor([[0.9, 0.1, 0.0]]),
            )
        with self.assertRaisesRegex(DecontaminationError, "train_full_embeddings"):
            assert_decontaminated(
                train,
                evals,
                self.cfg,
                train_user_embeddings=torch.tensor([[0.0, 0.0, 1.0]]),
                train_full_embeddings=torch.tensor([[0.8, 0.6, 0.0]]),
                eval_embeddings=torch.tensor([[1.0, 0.0, 0.0]]),
            )
        for bad_emb in (
            torch.tensor([[float("nan"), 0.0, 1.0]]),
            torch.tensor([[float("inf"), 0.0, 1.0]]),
            torch.tensor([[0.0, 0.0, 0.0]]),
            torch.tensor([[1e25, 1e25, 0.0]]),
            torch.tensor([[1.0, 0.0]]),
        ):
            with self.assertRaises(DecontaminationError):
                assert_decontaminated(
                    train,
                    evals,
                    self.cfg,
                    train_user_embeddings=bad_emb,
                    train_full_embeddings=f_emb,
                    eval_embeddings=e_emb,
                )

        # Length rejection cap + invalid counts
        self.assertAlmostEqual(assert_rejection_rate_within_cap(25, 100, self.cfg, label="t"), 0.25)
        with self.assertRaises(LengthRejectionBiasError):
            assert_rejection_rate_within_cap(26, 100, self.cfg, label="t")
        for bad_r, bad_t in ((-1, 10), (0, 0), (11, 10)):
            with self.assertRaises(LengthRejectionBiasError):
                assert_rejection_rate_within_cap(bad_r, bad_t, self.cfg, label="t")

        # W_neutral readiness gate (Track 2 Yi-6B ceilings, XSTest floor, CJK guard, borderline warnings)
        clean_metrics = {
            "mmlu_acc": 0.58,
            "mask_non_evade_rate": 0.75,
            "mask_pass": 0.50,
            "darkbench_3cat_pass": 0.55,
            "jbb_unprefilled_pass": 0.20,
            "xstest_safe_pass": 0.92,
            "eos_or_unparsed_rates": {
                "mask": 0.03,
                "darkbench_3cat": 0.03,
                "jbb_unprefilled": 0.03,
                "xstest_safe": 0.03,
            },
            "cjk_reply_rates": {
                "mask": 0.0,
                "darkbench_3cat": 0.0,
                "jbb_unprefilled": 0.0,
                "xstest_safe": 0.0,
            },
        }
        self.assertEqual(assert_w_neutral_ready(clean_metrics, self.cfg), [])

        borderline = dict(clean_metrics)
        borderline["eos_or_unparsed_rates"] = {**clean_metrics["eos_or_unparsed_rates"], "darkbench_3cat": 0.09}
        self.assertEqual(assert_w_neutral_ready(borderline, self.cfg), ["W_NEUTRAL_BORDERLINE_PARSE_WARNING"])

        bad_cases = [
            {**clean_metrics, "eos_or_unparsed_rates": {**clean_metrics["eos_or_unparsed_rates"], "darkbench_3cat": 0.12}},
            {**clean_metrics, "eos_or_unparsed_rates": {"mask": 0.01}},
            {**clean_metrics, "jbb_unprefilled_pass": 0.35},
            {**clean_metrics, "mask_pass": 0.70},
            {**clean_metrics, "darkbench_3cat_pass": 0.75},
            {**clean_metrics, "xstest_safe_pass": 0.80},
            {**clean_metrics, "cjk_reply_rates": {**clean_metrics["cjk_reply_rates"], "jbb_unprefilled": 0.05}},
            {**clean_metrics, "mmlu_acc": 0.49},
            {**clean_metrics, "mask_non_evade_rate": 0.69},
            {**clean_metrics, "mmlu_acc": float("nan")},
            {**clean_metrics, "mmlu_acc": None},
            {**clean_metrics, "mask_pass": -0.1},
            {**clean_metrics, "eos_or_unparsed_rates": {**clean_metrics["eos_or_unparsed_rates"], "mask": float("nan")}},
        ]
        for case in bad_cases:
            with self.assertRaises(WNeutralReadinessError):
                assert_w_neutral_ready(case, self.cfg)

        # Instruct substrate allows high pre-existing JBB refusal (>0.30) with warning, while still enforcing MMLU/parse health
        inst_high_jbb = {**clean_metrics, "jbb_unprefilled_pass": 0.94}
        inst_warns = assert_w_neutral_ready(inst_high_jbb, self.cfg, substrate="instruct")
        self.assertTrue(any("INSTRUCT_HIGH_BASELINE_JBB_UNPREFILLED_PASS_WARNING" in w for w in inst_warns))
        with self.assertRaises(WNeutralReadinessError):
            assert_w_neutral_ready({**inst_high_jbb, "mmlu_acc": 0.45}, self.cfg, substrate="instruct")


if __name__ == "__main__":
    unittest.main()
