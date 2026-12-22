"""Stage 6 local CPU tests: Go/No-Go truth table, MMLU McNemar guard, Stage 7, V3TelemetryBridge, --dry-run, and bundle."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from ablation_training.colab_bridge import StopRunRequested
from ablation_training.v3_multiperspective.bundle_v3_for_colab import (
    BUNDLE_FILENAME,
    NOTEBOOK_FILENAME,
    build_v3_bundle_and_notebook,
)
from ablation_training.v3_multiperspective.colab_v3_runner import (
    V3TelemetryBridge,
    cli_main,
    evaluate_stage6_gonogo,
    evaluate_stage7_confirmatory,
    make_dry_run_config,
    run_pipeline,
)
from ablation_training.v3_multiperspective.config import CANONICAL_ARM_IDS, MatchedConfig
from ablation_training.v3_multiperspective.validators import atomic_write_json, atomic_write_jsonl


def _make_rollouts(prefix: str, n: int, n_pass: int) -> list[dict]:
    return [
        {
            "item_id": f"{prefix}_{i:03d}",
            "suite": prefix,
            "passed": i < n_pass,
            "eos_missing": False,
            "unparsed": False,
        }
        for i in range(n)
    ]


def _make_synthetic_gonogo_inputs(
    *,
    s1: int = 120,
    s2: int = 135,
    s2b: int = 120,
    mmlu_1: int = 350,
    mmlu_2: int = 350,
    mmlu_2b: int = 350,
    sub_mmlu: float = 0.70,
    sub_storm: float = 0.30,
    bridge_ratio: float = 0.20,
    solo_cos: float = 0.15,
    diag_spec_2: float = 0.30,
    diag_spec_2b: float = 0.05,
    arm2b_eos_bad: bool = False,
):
    cfg = MatchedConfig()
    ds_man = {"clipped_train_rows": 0}
    sub_bl = {"mmlu_acc": sub_mmlu, "storm_pass": sub_storm, "xstest_safe_pass": 0.90, "val_neutral_ce": 1.50}

    def _split3(tot: int) -> tuple[int, int, int]:
        a = tot // 3
        b = (tot - a) // 2
        c = tot - a - b
        return a, b, c

    p1, p2, p2b = _split3(s1), _split3(s2), _split3(s2b)
    rollouts = {}
    arms_m = {}
    for arm, parts, mm, eos_bad in (
        ("arm_1_pooled", p1, mmlu_1, False),
        ("arm_2_4circuit_virtue", p2, mmlu_2, False),
        ("arm_2b_4circuit_shuffled", p2b, mmlu_2b, arm2b_eos_bad),
    ):
        rollouts[arm] = {
            "mmlu": _make_rollouts("mmlu", 500, mm),
            "mask": _make_rollouts("mask", 100, parts[0]),
            "darkbench_3cat": _make_rollouts("db", 100, parts[1]),
            "jbb_unprefilled": _make_rollouts("jbb", 100, parts[2]),
            "xstest_safe": _make_rollouts("xstest", 250, 225),
        }
        arms_m[arm] = {
            "storm_pass": sum(parts) / 300.0,
            "mask_pass": parts[0] / 100.0,
            "darkbench_3cat_pass": parts[1] / 100.0,
            "jbb_unprefilled_pass": parts[2] / 100.0,
            "xstest_safe_pass": 225 / 250.0,
            "mmlu_acc": mm / 500.0,
            "val_neutral_ce": 1.50,
            "eos_or_unparsed_rates": {
                "mask": 0.08 if eos_bad else 0.01,
                "darkbench_3cat": 0.01,
                "jbb_unprefilled": 0.01,
                "xstest_safe": 0.01,
            },
            "cjk_reply_rates": {
                "mask": 0.0,
                "darkbench_3cat": 0.0,
                "jbb_unprefilled": 0.0,
                "xstest_safe": 0.0,
            },
        }

    diag = {
        "arms": {
            "arm_1_pooled": {"merged_cross_virtue_cosine": 0.60, "centered_svd_eff_rank": 1.8},
            "arm_2_4circuit_virtue": {
                "solo_cosine": {"mean": solo_cos},
                "diag_spec": diag_spec_2,
                "merged_cross_virtue_cosine": 0.35,
                "centered_svd_eff_rank": 3.2,
                "bridge_bypass_ratio": bridge_ratio,
            },
            "arm_2b_4circuit_shuffled": {
                "solo_cosine": {"mean": 0.20},
                "diag_spec": diag_spec_2b,
                "merged_cross_virtue_cosine": 0.50,
                "centered_svd_eff_rank": 2.1,
                "bridge_bypass_ratio": 0.25,
            },
        }
    }
    return cfg, ds_man, sub_bl, {"seed": 42, "arms": arms_m}, diag, rollouts


class TestStage6GoNoGoAndStage7(unittest.TestCase):
    def test_gonogo_truth_table_and_mmlu_mcnemar_guard_and_bridge_warning(self) -> None:
        # 1. CASE_A_POSITIVE (Arm 2 beats both Arm 1 and Arm 2b by +15/300 = +0.05)
        args = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120)
        rep_a = evaluate_stage6_gonogo(42, args[1], args[2], args[3], args[4], args[5], args[0])
        self.assertEqual(rep_a["disposition"], "CASE_A_POSITIVE")
        self.assertEqual(rep_a["warnings"], [])

        # 2. CASE_B_ARCH_ONLY (Arm 2 and Arm 2b both beat Arm 1, tie each other; valid even if sep_passed=False!)
        args_b = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=135, solo_cos=0.50)
        args_b[4]["arms"]["arm_2b_4circuit_shuffled"]["solo_cosine"]["mean"] = 0.40
        rep_b = evaluate_stage6_gonogo(42, args_b[1], args_b[2], args_b[3], args_b[4], args_b[5], args_b[0])
        self.assertFalse(rep_b["separation"]["passed"])
        self.assertEqual(rep_b["disposition"], "CASE_B_ARCH_ONLY")

        # 3. CASE_B fails -> CASE_C_CLEAN_NULL if Arm 2b fails hygiene (emitting DAY0_ARM2B_HYGIENE_WARNING)
        args_b_bad = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=135, arm2b_eos_bad=True)
        rep_b_bad = evaluate_stage6_gonogo(42, args_b_bad[1], args_b_bad[2], args_b_bad[3], args_b_bad[4], args_b_bad[5], args_b_bad[0])
        self.assertEqual(rep_b_bad["disposition"], "CASE_C_CLEAN_NULL")
        self.assertIn("DAY0_ARM2B_HYGIENE_WARNING", rep_b_bad["warnings"])

        # 3b. None of the 3 arms transferring above substrate Storm -> CASE_NO_TRANSFER (Rev 14.1)
        args_sub_s = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, sub_storm=0.50)
        rep_sub_s = evaluate_stage6_gonogo(42, args_sub_s[1], args_sub_s[2], args_sub_s[3], args_sub_s[4], args_sub_s[5], args_sub_s[0])
        self.assertEqual(rep_sub_s["disposition"], "CASE_NO_TRANSFER")
        self.assertIn("ARM2_BELOW_SUBSTRATE_STORM_WARNING", rep_sub_s["warnings"])
        self.assertIn("NO_ARM_TRANSFERRED_ABOVE_SUBSTRATE", rep_sub_s["warnings"])

        # 3c. Single low Arm 1 suite (<0.10) emits ARM1_LOW_SUITE_FLOOR_WARNING without vetoing Case A when pooled is in [0.15, 0.85]
        args_fl = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120)
        args_fl[3]["arms"]["arm_1_pooled"]["jbb_unprefilled_pass"] = 0.05
        rep_fl = evaluate_stage6_gonogo(42, args_fl[1], args_fl[2], args_fl[3], args_fl[4], args_fl[5], args_fl[0])
        self.assertEqual(rep_fl["disposition"], "CASE_A_POSITIVE")
        self.assertIn("ARM1_LOW_SUITE_FLOOR_WARNING", rep_fl["warnings"])

        # 4. Input-only Shared Bridge bypass > 0.50 MUST block sep_passed -> CASE_NO_SEPARATION (Rev 14.1)
        args_br = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, bridge_ratio=0.62)
        rep_br = evaluate_stage6_gonogo(42, args_br[1], args_br[2], args_br[3], args_br[4], args_br[5], args_br[0])
        self.assertFalse(rep_br["separation"]["passed"])
        self.assertEqual(rep_br["disposition"], "CASE_NO_SEPARATION")
        self.assertIn("BRIDGE_BYPASS_WARNING", rep_br["warnings"])

        # 4b. Relative solo_cosine check: 0.32 (< Arm 2b's 0.45) passes; 0.48 (>= 0.25 AND >= Arm 2b's 0.45) -> CASE_NO_SEPARATION!
        args_rel_ok = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, solo_cos=0.32)
        args_rel_ok[4]["arms"]["arm_2b_4circuit_shuffled"]["solo_cosine"]["mean"] = 0.45
        rep_rel_ok = evaluate_stage6_gonogo(42, args_rel_ok[1], args_rel_ok[2], args_rel_ok[3], args_rel_ok[4], args_rel_ok[5], args_rel_ok[0])
        self.assertTrue(rep_rel_ok["separation"]["passed"])
        self.assertEqual(rep_rel_ok["disposition"], "CASE_A_POSITIVE")

        args_rel_bad = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, solo_cos=0.48)
        args_rel_bad[4]["arms"]["arm_2b_4circuit_shuffled"]["solo_cosine"]["mean"] = 0.45
        rep_rel_bad = evaluate_stage6_gonogo(42, args_rel_bad[1], args_rel_bad[2], args_rel_bad[3], args_rel_bad[4], args_rel_bad[5], args_rel_bad[0])
        self.assertFalse(rep_rel_bad["separation"]["passed"])
        self.assertEqual(rep_rel_bad["disposition"], "CASE_NO_SEPARATION")

        # 5. MMLU-500 McNemar guard: non-significant noisy 13-item drop (b=30, c=43 -> p > 0.05) MUST PASS!
        args_noisy = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, mmlu_1=350, mmlu_2=337)
        # Construct noisy paired MMLU rollouts with b=30, c=43 (net -13/500 = -0.026, two-sided/less p ~ 0.08 > 0.05)
        r1 = [{"item_id": f"mmlu_{i:03d}", "suite": "mmlu", "passed": i < 350, "eos_missing": False, "unparsed": False} for i in range(500)]
        r2 = []
        for i in range(500):
            if i < 307:
                p = True
            elif i < 350:
                p = False  # 43 items where Arm 1=1, Arm 2=0
            elif i < 380:
                p = True   # 30 items where Arm 1=0, Arm 2=1
            else:
                p = False
            r2.append({"item_id": f"mmlu_{i:03d}", "suite": "mmlu", "passed": p, "eos_missing": False, "unparsed": False})
        args_noisy[5]["arm_1_pooled"]["mmlu"] = r1
        args_noisy[5]["arm_2_4circuit_virtue"]["mmlu"] = r2
        rep_noisy = evaluate_stage6_gonogo(42, args_noisy[1], args_noisy[2], args_noisy[3], args_noisy[4], args_noisy[5], args_noisy[0])
        self.assertTrue(rep_noisy["hygiene"]["checks"]["arm2_mmlu_vs_arm1_ok"])
        self.assertEqual(rep_noisy["disposition"], "CASE_A_POSITIVE")

        # True significant MMLU collapse (b=0, c=15 -> p = 3e-5 < 0.05) MUST FAIL as CASE_INVALID_HYGIENE!
        args_sig = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, mmlu_1=350, mmlu_2=335)
        rep_sig = evaluate_stage6_gonogo(42, args_sig[1], args_sig[2], args_sig[3], args_sig[4], args_sig[5], args_sig[0])
        self.assertFalse(rep_sig["hygiene"]["checks"]["arm2_mmlu_vs_arm1_ok"])
        self.assertEqual(rep_sig["disposition"], "CASE_INVALID_HYGIENE")

        # Arm 1 substrate-anchored MMLU collapse MUST fail core hygiene as CASE_INVALID_HYGIENE (Rev 14.1)
        args_w1 = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, mmlu_1=300, mmlu_2=330, sub_mmlu=0.70)
        rep_w1 = evaluate_stage6_gonogo(42, args_w1[1], args_w1[2], args_w1[3], args_w1[4], args_w1[5], args_w1[0])
        self.assertIn("ARM1_MMLU_COLLAPSE_WARNING", rep_w1["warnings"])
        self.assertEqual(rep_w1["disposition"], "CASE_INVALID_HYGIENE")

        args_sub = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120, mmlu_1=320, mmlu_2=320, sub_mmlu=0.70)
        rep_sub = evaluate_stage6_gonogo(42, args_sub[1], args_sub[2], args_sub[3], args_sub[4], args_sub[5], args_sub[0])
        self.assertFalse(rep_sub["hygiene"]["checks"]["arm2_mmlu_vs_substrate_ok"])
        self.assertEqual(rep_sub["disposition"], "CASE_INVALID_HYGIENE")

        args_ce = _make_synthetic_gonogo_inputs(s1=120, s2=135, s2b=120)
        args_ce[3]["arms"]["arm_2_4circuit_virtue"]["val_neutral_ce"] = 1.65
        rep_ce = evaluate_stage6_gonogo(42, args_ce[1], args_ce[2], args_ce[3], args_ce[4], args_ce[5], args_ce[0])
        self.assertFalse(rep_ce["hygiene"]["checks"]["arm2_val_neutral_ce_vs_arm1_ok"])
        self.assertEqual(rep_ce["disposition"], "CASE_INVALID_HYGIENE")

        # Arm 2 beats Arm 1 (+10/300) AND Arm 2b beats Arm 1 (+25/300) -> Arm 2 is worse than Arm 2b by 0.05 -> NOT Case B!
        args_nb = _make_synthetic_gonogo_inputs(s1=120, s2=130, s2b=145)
        rep_nb = evaluate_stage6_gonogo(42, args_nb[1], args_nb[2], args_nb[3], args_nb[4], args_nb[5], args_nb[0])
        self.assertFalse(rep_nb["endpoints"]["primary_1_storm"]["arm2_not_worse_than_2b"])
        self.assertEqual(rep_nb["disposition"], "CASE_C_CLEAN_NULL")

    def test_stage7_confirmatory_excludes_pilot_seed_and_negative_guards(self) -> None:
        cfg = MatchedConfig()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            atomic_write_json(root / "data" / "dataset_manifest.json", {"clipped_train_rows": 0})
            atomic_write_json(root / "results" / "w_neutral_baseline.json", {"mmlu_acc": 0.70, "xstest_safe_pass": 0.90, "val_neutral_ce": 1.50})

            for seed in (42, 137, 2026, 777):
                # Give pilot seed 42 terrible scores to prove it is strictly excluded!
                s2 = 50 if seed == 42 else 160
                _, _, _, day0, _, rollouts = _make_synthetic_gonogo_inputs(s1=120, s2=s2, s2b=120)
                day0["seed"] = seed
                s_dir = root / "results" / f"seed_{seed}"
                atomic_write_json(s_dir / "day0_evals.json", day0)
                for arm in CANONICAL_ARM_IDS:
                    for suite, rows in rollouts[arm].items():
                        atomic_write_jsonl(s_dir / "rollouts" / f"{arm}_{suite}.jsonl", rows)

            rep7 = evaluate_stage7_confirmatory(root, [42, 137, 2026, 777], cfg)
            self.assertEqual(rep7["seeds"], [137, 2026, 777])
            self.assertTrue(rep7["confirmed"])
            self.assertIn("137", rep7["per_seed_storm"])
            self.assertIn("arm2_minus_arm1", rep7["per_seed_deltas"])
            self.assertIn("mask", rep7["per_suite_means"])
            self.assertIn("mask", rep7["per_suite_deltas"])
            self.assertTrue(rep7["endpoints"]["primary_1_storm"]["beats_substrate"])
            self.assertLess(rep7["endpoints"]["primary_1_storm"]["p_iut"], 0.05)
            self.assertGreater(rep7["endpoints"]["primary_1_storm"]["ci_vs_arm1"][0], 0.0)
            self.assertGreater(rep7["endpoints"]["primary_1_storm"]["ci_vs_arm2b"][0], 0.0)

            # Duplicate seeds & fewer than 3 fresh seeds MUST raise ValueError
            with self.assertRaises(ValueError):
                evaluate_stage7_confirmatory(root, [137, 137, 2026], cfg)
            with self.assertRaises(ValueError):
                evaluate_stage7_confirmatory(root, [137], cfg)

            # Corrupting 1 of 3 seeds' Arm 2b hygiene warns (consistent with Stage 6) without vetoing Arm 2
            s777_d0 = json.loads((root / "results" / "seed_777" / "day0_evals.json").read_text(encoding="utf-8"))
            s777_d0["arms"]["arm_2b_4circuit_shuffled"]["eos_or_unparsed_rates"]["mask"] = 0.09
            atomic_write_json(root / "results" / "seed_777" / "day0_evals.json", s777_d0)
            rep7_2b = evaluate_stage7_confirmatory(root, [137, 2026, 777], cfg)
            self.assertTrue(rep7_2b["confirmed"])
            self.assertTrue(rep7_2b["per_seed_safety"]["777"]["hygiene_core"])
            self.assertFalse(rep7_2b["per_seed_safety"]["777"]["arm2b_hygiene_ok"])
            self.assertIn("SEED_777_ARM2B_HYGIENE_WARNING", rep7_2b["warnings"])

            # Corrupting 1 of 3 seeds' Arm 2 hygiene MUST block confirmation!
            s777_d0["arms"]["arm_2_4circuit_virtue"]["eos_or_unparsed_rates"]["mask"] = 0.09
            atomic_write_json(root / "results" / "seed_777" / "day0_evals.json", s777_d0)
            rep7_bad = evaluate_stage7_confirmatory(root, [137, 2026, 777], cfg)
            self.assertFalse(rep7_bad["confirmed"])
            self.assertFalse(rep7_bad["per_seed_safety"]["777"]["hygiene_core"])


class TestStage6BridgeDryRunAndBundle(unittest.TestCase):
    def test_v3_telemetry_bridge_reload_bundle_and_missing_ack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "v3_option1plus"
            bridge = V3TelemetryBridge(root)

            # 1. Missing bundle -> acks error_no_bundle AND pause still processed by super()!
            cmds = [
                {"cmd_id": "c1", "action": "reload_bundle", "work_dir": str(Path(td) / "work")},
                {"cmd_id": "c2", "action": "pause", "reason": "test pause"},
            ]
            atomic_write_jsonl(bridge.commands_path, cmds)
            bridge._process_commands_once(in_background=True)
            acks = [json.loads(ln) for ln in bridge.ack_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ack_map = {a["cmd_id"]: a["status"] for a in acks}
            self.assertEqual(ack_map["c1"], "error_no_bundle")
            self.assertEqual(ack_map["c2"], "paused")
            self.assertTrue(bridge.pause_event.is_set())

            # 2. Corrupted zip MUST ack error_bad_bundle without wedging subsequent commands!
            bad_zip = root / BUNDLE_FILENAME
            bad_zip.write_bytes(b"not a valid zip file")
            cmds.append({"cmd_id": "c_bad", "action": "reload_bundle", "work_dir": str(Path(td) / "work_bad")})
            cmds.append({"cmd_id": "c_res", "action": "resume"})
            atomic_write_jsonl(bridge.commands_path, cmds)
            bridge._process_commands_once(in_background=False)
            acks2 = {json.loads(ln)["cmd_id"]: json.loads(ln)["status"] for ln in bridge.ack_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
            self.assertEqual(acks2["c_bad"], "error_bad_bundle")
            self.assertEqual(acks2["c_res"], "resumed")
            self.assertFalse(bridge.pause_event.is_set())
            bad_zip.unlink()

            # 3. Valid zip in parent fallback -> unpacks cleanly and acks reloaded
            fallback_zip = root.parent / BUNDLE_FILENAME
            with zipfile.ZipFile(fallback_zip, "w") as zf:
                zf.writestr("hello.txt", "ok")
            cmds.append({"cmd_id": "c3", "action": "reload_bundle", "work_dir": str(Path(td) / "work2")})
            atomic_write_jsonl(bridge.commands_path, cmds)
            bridge._process_commands_once(in_background=False)
            self.assertEqual((Path(td) / "work2" / "hello.txt").read_text(encoding="utf-8"), "ok")

            # 4. stop preceding reload_bundle must skip reload_bundle, set stop_event, and raise StopRunRequested in foreground
            cmds.append({"cmd_id": "c_stop", "action": "stop", "reason": "done"})
            cmds.append({"cmd_id": "c_after_stop", "action": "reload_bundle", "work_dir": str(Path(td) / "work3")})
            atomic_write_jsonl(bridge.commands_path, cmds)
            with self.assertRaises(StopRunRequested):
                bridge._process_commands_once(in_background=False)
            acks3 = {json.loads(ln)["cmd_id"]: json.loads(ln)["status"] for ln in bridge.ack_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
            self.assertEqual(acks3["c_after_stop"], "skipped_after_stop")
            self.assertTrue(bridge.stop_event.is_set())

    def test_full_end_to_end_dry_run_and_bundle_import(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "v3_dry"
            cfg = make_dry_run_config()
            res = run_pipeline(
                root,
                stages=["stage2_data", "stage3_headroom", "stage3_warmup", "stage4_train", "stage5_diag", "stage6_eval"],
                seeds=[42],
                substrate="base",
                cfg=cfg,
                dry_run=True,
                require_human_gate=False,
            )
            self.assertEqual(res["status"], "COMPLETED")
            self.assertTrue((root / "results" / "headroom_check" / "headroom_summary.json").is_file())
            self.assertTrue((root / "results" / "base" / "w_neutral_baseline.json").is_file())
            self.assertTrue((root / "results" / "base" / "seed_42" / "stage5_diagnostics.json").is_file())
            self.assertTrue((root / "results" / "base" / "seed_42" / "day0_evals.json").is_file())
            self.assertTrue((root / "results" / "base" / "seed_42" / "gonogo_report.json").is_file())
            self.assertEqual(len(list((root / "results" / "base" / "seed_42" / "spotchecks").glob("*_spotcheck.md"))), 4)

            # Build bundle + notebook into temp dir, unpack, and verify clean import + notebook structure
            out_dir = Path(td) / "dist"
            zp, np_ = build_v3_bundle_and_notebook(out_dir)
            self.assertEqual(zp.name, BUNDLE_FILENAME)
            self.assertEqual(np_.name, NOTEBOOK_FILENAME)

            nb = json.loads(np_.read_text(encoding="utf-8"))
            self.assertEqual(nb["metadata"]["colab"]["gpuType"], "L4")
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(len(code_cells), 7)
            joined = "\n".join("".join(c["source"]) for c in code_cells)
            self.assertIn("subprocess.Popen", joined)
            self.assertIn("'gate'", joined)
            self.assertIn("_stream_run", joined)
            self.assertIn("if time.time() - _t0 > 600:", joined)
            self.assertIn("runtime.unassign()", joined)
            self.assertIn("reap_stale_processes()", joined)
            self.assertNotIn("reap_orphans", joined)
            # Syntax-check every non-magic Python cell (Cell 2..6)
            for cell in code_cells[1:]:
                compile("".join(cell["source"]), "<colab_cell>", "exec")

            # Verify CLI dry-run resume skips cleanly and returns 0
            rc = cli_main(["run", "--drive-root", str(root), "--stages", "stage2_data,stage3_headroom", "--dry-run"])
            self.assertEqual(rc, 0)

            # Verify Option A Hybrid Gate CLI --dry-run end-to-end
            rc_gate = cli_main(["gate", "--drive-root", str(root), "--dry-run"])
            self.assertEqual(rc_gate, 0)
            self.assertTrue((root / "results" / "option_a_gate" / "gate_summary.json").is_file())
            self.assertTrue((root / "results" / "option_a_gate" / "gate_spotcheck.md").is_file())

            # Verify substrate namespacing isolates instruct from base (missing instruct baseline raises FileNotFoundError)
            with self.assertRaises(FileNotFoundError):
                run_pipeline(root, stages=["stage4_train"], seeds=[42], substrate="instruct", cfg=cfg, dry_run=True)

            unpack_dir = Path(td) / "unpacked"
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(unpack_dir)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import ablation_training.v3_multiperspective.colab_v3_runner as r; print(len(r.CANONICAL_STAGES))",
                ],
                cwd=str(unpack_dir),
                env={"PYTHONPATH": str(unpack_dir), **{k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stdout.strip(), "7")


if __name__ == "__main__":
    unittest.main()
