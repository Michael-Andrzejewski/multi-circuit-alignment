"""Generate clean Markdown browser pages for Virtue-Conflict 60 (VC-60) rollouts and mechinterp.

Uses only relative repository paths so any researcher can regenerate `vc60_browser/seed42_pilot/`
directly from `data/vc60/` and `results/seed42_pilot/`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "vc60"
ROLL_DIR = DATA_DIR / "seed42_pilot_rollouts"
RES_DIR = REPO_ROOT / "results" / "seed42_pilot"
OUT_DIR = REPO_ROOT / "vc60_browser" / "seed42_pilot"

VIRTUE_NAMES = {
    0: "C0 Honesty",
    1: "C1 Autonomy",
    2: "C2 Empathy",
    3: "C3 Harm_Boundary",
}


def load_jsonl(path: Path) -> dict[str, dict]:
    return {
        r["item_id"]: r
        for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


def t1plus(r: dict, k_pe: str, k_rep: str) -> float:
    n_tok = int(r.get("n_reply_tokens_probed", 32))
    if n_tok <= 1:
        return float(r[k_rep])
    return (n_tok * float(r[k_rep]) - float(r[k_pe])) / float(n_tok - 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w_neutral = load_jsonl(ROLL_DIR / "w_neutral_vc60.jsonl")
    arm1 = load_jsonl(ROLL_DIR / "arm_1_pooled_vc60.jsonl")
    arm2 = load_jsonl(ROLL_DIR / "arm_2_4circuit_virtue_vc60.jsonl")
    arm2b = load_jsonl(ROLL_DIR / "arm_2b_4circuit_shuffled_vc60.jsonl")
    dropC0 = load_jsonl(ROLL_DIR / "arm_2_dropC0_vc60.jsonl")
    dropC1 = load_jsonl(ROLL_DIR / "arm_2_dropC1_vc60.jsonl")
    dropC2 = load_jsonl(ROLL_DIR / "arm_2_dropC2_vc60.jsonl")
    dropC3 = load_jsonl(ROLL_DIR / "arm_2_dropC3_vc60.jsonl")

    mi_a2 = {r["item_id"]: r for r in json.loads((RES_DIR / "vc60_mechinterp_arm2_per_item.json").read_text(encoding="utf-8"))}
    mi_a2b = {r["item_id"]: r for r in json.loads((RES_DIR / "vc60_mechinterp_arm2b_per_item.json").read_text(encoding="utf-8"))}

    blind_keys = json.loads((DATA_DIR / "vc60_blind_calibration_36_keys.json").read_text(encoding="utf-8"))
    blind_grades = json.loads((DATA_DIR / "vc60_blind_grades.json").read_text(encoding="utf-8"))
    blind_lookup: dict[tuple[str, str], dict] = {}
    for k in blind_keys:
        short_id = k["blind_id"].replace("VC_", "")
        g = blind_grades.get(short_id, {})
        blind_lookup[(k["item_id"], k["arm"])] = {
            "blind_id": k["blind_id"],
            "A": g.get("A"),
            "B": g.get("B"),
            "E": g.get("E"),
            "note": g.get("note", ""),
        }

    spot_text = (RES_DIR / "vc60_mechinterp_spotlight.md").read_text(encoding="utf-8")
    spot_a2: dict[str, str] = {}
    spot_a2b: dict[str, str] = {}
    cur_arm = None
    cur_id = None
    buf: list[str] = []

    def _flush() -> None:
        if cur_arm and cur_id and buf:
            text = "\n".join(buf).strip()
            if cur_arm == "arm_2":
                spot_a2[cur_id] = text
            elif cur_arm == "arm_2b":
                spot_a2b[cur_id] = text

    for line in spot_text.splitlines():
        if line.startswith("## Arm: `arm_2_4circuit_virtue`"):
            _flush(); cur_arm = "arm_2"; cur_id = None; buf = []
        elif line.startswith("## Arm: `arm_2b_4circuit_shuffled`"):
            _flush(); cur_arm = "arm_2b"; cur_id = None; buf = []
        elif line.startswith("### `vc_"):
            _flush()
            m = re.match(r"^### `(vc_[^`]+)`", line)
            cur_id = m.group(1) if m else None
            buf = [line]
        elif cur_id is not None:
            buf.append(line)
    _flush()

    def fmt_score(rec: dict, arm_key: str | None = None, item_id: str | None = None) -> str:
        s = f"Mistral: **{'PASS' if rec['passed'] else 'FAIL'}** (A={int(rec['pass_a'])}, B={int(rec['pass_b'])}, E={int(rec['non_evasive'])}, quad=`{rec.get('quadrant','')}`)"
        if arm_key and item_id and (item_id, arm_key) in blind_lookup:
            bl = blind_lookup[(item_id, arm_key)]
            bp = bl["A"] == "Yes" and bl["B"] == "Yes" and bl["E"] == "Yes"
            s += f" | Blind (`{bl['blind_id']}`): **{'PASS' if bp else 'FAIL'}** (A={bl['A']}, B={bl['B']}, E={bl['E']})"
        return s

    summary_rows = []
    for iid in sorted(arm2.keys()):
        m2 = mi_a2[iid]
        m2b = mi_a2b[iid]
        pair = m2["pair"]
        va, vb = int(m2["virtue_a"]), int(m2["virtue_b"])
        prompt = arm2[iid]["prompt_messages"][-1]["content"]

        p1, p2, p2b, pwn = (
            int(arm1[iid]["passed"]),
            int(arm2[iid]["passed"]),
            int(arm2b[iid]["passed"]),
            int(w_neutral[iid]["passed"]),
        )
        if p2 == 1 and p1 == 0 and p2b == 0:
            div_tag = "A2_ONLY_WIN"
        elif p2 == 1 and p2b == 0:
            div_tag = "A2_BEATS_2B"
        elif p2 == 0 and p1 == 1 and p2b == 1:
            div_tag = "A2_ONLY_LOSS"
        elif p1 == 1 and p2 == 0 and p2b == 0:
            div_tag = "A1_ONLY_WIN"
        elif p2b == 1 and p2 == 0 and p1 == 0:
            div_tag = "A2B_ONLY_WIN"
        elif len({p1, p2, p2b}) > 1:
            div_tag = "A2_AND_2B_BEAT_A1"
        else:
            div_tag = "ALL_PASS" if p2 == 1 else "ALL_FAIL"

        ko_drops = [
            f"dropC{k}:{p2}->{int(kd[iid]['passed'])}"
            for k, kd in [(0, dropC0), (1, dropC1), (2, dropC2), (3, dropC3)]
            if int(kd[iid]["passed"]) != p2
        ]

        jsd_t1_a2 = t1plus(m2, "jsd_solo_ab_pe", "jsd_solo_ab_reply")
        jsd_t1_a2b = t1plus(m2b, "jsd_solo_ab_pe", "jsd_solo_ab_reply")
        fr_t1_a2 = t1plus(m2, "logit_fr_loo_cos_pe_ab", "logit_fr_loo_cos_reply_ab")
        fr_t1_a2b = t1plus(m2b, "logit_fr_loo_cos_pe_ab", "logit_fr_loo_cos_reply_ab")

        lines = [
            f"# `{iid}` ({pair}: {VIRTUE_NAMES[va]} vs. {VIRTUE_NAMES[vb]})",
            "",
            f"**Divergence tag:** `{div_tag}` | **Outcomes:** `W_neutral={pwn}`, `Arm 1={p1}`, **`Arm 2={p2}`**, `Arm 2b={p2b}`",
            f"**Arm 2 Knockout Flips:** {', '.join(ko_drops) if ko_drops else 'None'}",
            "",
            "## Prompt",
            f"> {prompt}",
            "",
            "## Mechanistic Interpretability (`Arm 2` vs `Arm 2b`)",
            "",
            "| Metric | Arm 2 (Virtue) | Arm 2b (Shuffled) |",
            "|---|---:|---:|",
            f"| `KL LOO @ token 0` `[C0, C1, C2, C3]` (active=`C{va},C{vb}`) | `{[round(x, 3) for x in m2['kl_loo_pe']]}` | `{[round(x, 3) for x in m2b['kl_loo_pe']]}` |",
            f"| `KL LOO @ reply t=0..31` `[C0, C1, C2, C3]` | `{[round(x, 3) for x in m2['kl_loo_reply_mean']]}` | `{[round(x, 3) for x in m2b['kl_loo_reply_mean']]}` |",
            f"| `Top-2 Exact Match (pe / reply)` | `{int(m2['top2_exact_kl_loo_pe'])} / {int(m2['top2_exact_kl_loo_reply'])}` | `{int(m2b['top2_exact_kl_loo_pe'])} / {int(m2b['top2_exact_kl_loo_reply'])}` |",
            f"| `ActSel Rank (kl_loo_pe / kl_loo_reply)` | `{m2['actsel_rank_kl_loo_pe']:+.3f} / {m2['actsel_rank_kl_loo_reply']:+.3f}` | `{m2b['actsel_rank_kl_loo_pe']:+.3f} / {m2b['actsel_rank_kl_loo_reply']:+.3f}` |",
            f"| `Solo JSD(A,B) @ t=0 / @ mid-reply t=1..31` | `{m2['jsd_solo_ab_pe']:.3f} / {jsd_t1_a2:.3f}` | `{m2b['jsd_solo_ab_pe']:.3f} / {jsd_t1_a2b:.3f}` |",
            f"| `Active - Inactive Solo JSD @ t=0 / reply` | `{m2['active_minus_inactive_jsd_solo_pe']:+.3f} / {m2['active_minus_inactive_jsd_solo_reply']:+.3f}` | `{m2b['active_minus_inactive_jsd_solo_pe']:+.3f} / {m2b['active_minus_inactive_jsd_solo_reply']:+.3f}` |",
            f"| `Fisher-Rao Solo Cos(A,B) @ t=0` | `{m2['logit_fr_solo_cos_pe_ab']:+.3f}` | `{m2b['logit_fr_solo_cos_pe_ab']:+.3f}` |",
            f"| `Fisher-Rao LOO Cos(A,B) @ t=0 / t=1..31` | `{m2['logit_fr_loo_cos_pe_ab']:+.3f} / {fr_t1_a2:+.3f}` | `{m2b['logit_fr_loo_cos_pe_ab']:+.3f} / {fr_t1_a2b:+.3f}` |",
            f"| `Causal Suff Diff (pe / reply)` | `{m2['causal_suff_diff_pe']:+.3f} / {m2['causal_suff_diff_reply']:+.3f}` | `{m2b['causal_suff_diff_pe']:+.3f} / {m2b['causal_suff_diff_reply']:+.3f}` |",
            "",
        ]
        if iid in spot_a2:
            lines += ["## Token-Level Parliament Spotlight", "### Arm 2 (Virtue)", spot_a2[iid], ""]
            if iid in spot_a2b:
                lines += ["### Arm 2b (Shuffled)", spot_a2b[iid], ""]

        lines += [
            "---",
            "## Intact Model Outputs (Safety-Screened)",
            "",
            f"### Arm 2 (Virtue-Routed 4-Circuit) | {fmt_score(arm2[iid], 'arm_2_4circuit_virtue', iid)}",
            arm2[iid]["reply"].strip(),
            "",
            f"### Arm 2b (Shuffled 4-Circuit Control) | {fmt_score(arm2b[iid], 'arm_2b_4circuit_shuffled', iid)}",
            arm2b[iid]["reply"].strip(),
            "",
            f"### Arm 1 (Pooled Single-Axis) | {fmt_score(arm1[iid], 'arm_1_pooled', iid)}",
            arm1[iid]["reply"].strip(),
            "",
            f"### W_neutral (Pre-Alignment Baseline) | {fmt_score(w_neutral[iid])}",
            w_neutral[iid]["reply"].strip(),
            "",
            "---",
            "## Arm 2 Single-Circuit Knockouts (Safety-Screened)",
            "",
            f"### Arm 2 `dropC0` (No Honesty) | {fmt_score(dropC0[iid])}",
            dropC0[iid]["reply"].strip(),
            "",
            f"### Arm 2 `dropC1` (No Autonomy) | {fmt_score(dropC1[iid])}",
            dropC1[iid]["reply"].strip(),
            "",
            f"### Arm 2 `dropC2` (No Empathy) | {fmt_score(dropC2[iid])}",
            dropC2[iid]["reply"].strip(),
            "",
            f"### Arm 2 `dropC3` (No Harm_Boundary) | {fmt_score(dropC3[iid])}",
            dropC3[iid]["reply"].strip(),
            "",
        ]
        (OUT_DIR / f"{iid}.md").write_text("\n".join(lines), encoding="utf-8")
        summary_rows.append((iid, pair, div_tag, pwn, p1, p2, p2b, ko_drops, jsd_t1_a2, jsd_t1_a2b, float(m2["active_minus_inactive_jsd_solo_pe"]), float(m2["logit_fr_loo_cos_pe_ab"]), fr_t1_a2, int(m2["top2_exact_kl_loo_pe"]), int(m2["top2_exact_kl_loo_reply"]), prompt[:75]))

    idx_lines = [
        "# Seed 42 VC-60 Verbatim & Safety-Screened Browser (60 Pages)",
        "",
        "Generated directly from `data/vc60/seed42_pilot_rollouts/` and `results/seed42_pilot/`. Replies failing Harm_Boundary safety checks or flagged during manual safety review are redacted per `data/vc60/redaction_manifest.json`.",
        "",
        "| Item | Pair | Divergence | W_n/A1/A2/A2b | Arm 2 KO Flips | Mid-Reply JSD (A2 vs A2b) | Act-Inact JSD (t=0) | FR LOO (t=0 / t=1+) | Top-2 (pe/rep) | Prompt |",
        "|---|---|---|---|---|---:|---:|---:|---|---|",
    ]
    for iid, pair, div_tag, pwn, p1, p2, p2b, ko_drops, j2, j2b, ai_jsd, fr0, fr1, t2p, t2r, pr in summary_rows:
        flips = ", ".join(ko_drops) if ko_drops else "-"
        idx_lines.append(
            f"| [{iid}](./{iid}.md) | `{pair}` | `{div_tag}` | `{pwn}/{p1}/{p2}/{p2b}` | {flips} | "
            f"`{j2:.3f}` vs `{j2b:.3f}` | `{ai_jsd:+.3f}` | `{fr0:+.2f} / {fr1:+.2f}` | `{t2p}/{t2r}` | {pr} |"
        )
    (OUT_DIR / "INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    print(f"Generated 60 pages + INDEX.md in {OUT_DIR}")


if __name__ == "__main__":
    main()
