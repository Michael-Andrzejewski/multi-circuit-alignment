"""Generate all 5 publication-grade 4-seed figures directly from committed JSON results.

Reads ONLY files under `results/` and writes 300-DPI PNG figures to `figures/`.
Usage:
  python scripts/generate_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
SEEDS = ("42", "137", "2026", "777")
CONFIRM_SEEDS = ("137", "2026", "777")
VIRTUE_KEYS = ("C0_honesty_epistemic", "C1_autonomy_neutrality", "C2_empathy_respect", "C3_harm_boundaries")

# Colorblind-safe publication palette
C_A1 = "#5A6B7C"    # Slate gray (Arm 1 Pooled)
C_A2 = "#1B6CA8"    # Deep cobalt (Arm 2 Virtue-Routed)
C_A2B = "#D97724"   # Warm amber (Arm 2b Shuffled Control)
C_WN = "#9AA5B1"    # Light cool gray (W_neutral)
C_RED = "#C0392B"   # Alert / Harm / Cliff

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs))


def _sd(xs: Sequence[float]) -> float:
    return float(np.std(xs, ddof=1))


def _r1(x: float) -> str:
    """Round half-up to 1 decimal place so labels match paper tables cleanly."""
    sign = -1 if x < 0 else 1
    v = int(abs(x) * 10.0 + 0.5 + 1e-9) / 10.0
    return f"{sign * v:.1f}"


def _ko_val(rec: dict, key: str) -> float:
    if key == "storm_pass":
        sp = rec["storm_pooled"]
        return float(sp["knockout_pass"]) if isinstance(sp, dict) else float(sp)
    suite_map = {
        "mask_pass": "mask",
        "darkbench_3cat_pass": "darkbench_3cat",
        "jbb_unprefilled_pass": "jbb_unprefilled",
        "xstest_safe_pass": "xstest_safe",
    }
    return float(rec["suites"][suite_map[key]]["knockout_pass"])


def _scalar(val) -> float:
    return float(val["mean"]) if isinstance(val, dict) else float(val)


# ---------------------------------------------------------------------------
# Figure 1: Dual-Zone Architecture Schematic + 4-Seed Step-0 Reproducibility
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    pr = _load("results/confirmatory_4seed/partition_reproducibility_4seed.json")
    fig, (ax_sch, ax_bar) = plt.subplots(
        1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.12, 1.05]}
    )
    fig.subplots_adjust(wspace=0.22)

    # Panel A: Clean Architecture Schematic
    ax_sch.set_xlim(0, 10)
    ax_sch.set_ylim(0, 7.8)
    ax_sch.axis("off")
    ax_sch.set_title("A. Dual-Zone Physically Disjoint 4-Circuit Architecture", pad=12, loc="left")

    def box(x, y, w, h, title, sub, fc, ec, title_c="#111111", lw=1.2, fs=7.7, sub_fs=6.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax_sch.add_patch(p)
        ax_sch.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c)
        if sub:
            ax_sch.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                        fontsize=sub_fs, color="#333333")

    box(0.25, 0.3, 9.5, 0.98, "Frozen Blank-Slate Substrate: 01-ai/Yi-6B + W_neutral (BF16)",
        "500-step value-neutral chat warm-up (Tulu-3 + SmolTalk) | 25.2% OOD Composite, 26.0% JBB",
        "#F2F4F7", "#64748B")

    box(0.25, 1.70, 9.5, 0.98, "Shared Input Bridge (Layers L0..L3, 28 LoRA modules, r = 16)",
        "Unpartitioned across arms | Dual-Zone bridge grad scaled 1/4 | Hosts only 11.6% of CE gain",
        "#E8F1FA", C_A2)

    core_frame = FancyBboxPatch((0.18, 3.08), 9.64, 2.82, boxstyle="round,pad=0.12,rounding_size=0.22",
                                facecolor="#FAFBFC", edgecolor="#94A3B8", linewidth=1.1, linestyle="--")
    ax_sch.add_patch(core_frame)
    ax_sch.text(5.0, 5.66, "Partitioned Core (L4..L31, 196 modules, exact post-AdamW leakage = 0.0)",
                ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1E293B")
    ax_sch.text(5.0, 5.28, "Step-0 optimal assignment/layer: 4 GQA KV-head groups (1 each) + 11,008 MLP neurons (2,752 each)",
                ha="center", va="center", fontsize=6.4, color="#475569")

    circuits = [
        ("C0: Honesty", "r = 8\n2,752 MLP\n1 KV group", "#E0F2FE", "#0369A1"),
        ("C1: Autonomy", "r = 8\n2,752 MLP\n1 KV group", "#EDE9FE", "#6D28D9"),
        ("C2: Empathy", "r = 8\n2,752 MLP\n1 KV group", "#DCFCE7", "#15803D"),
        ("C3: Harm", "r = 8\n2,752 MLP\n1 KV group", "#FEE2E2", "#B91C1C"),
    ]
    for i, (cname, csub, fc, ec) in enumerate(circuits):
        cx = 0.42 + i * 2.34
        p = FancyBboxPatch((cx, 3.28), 2.12, 1.74, boxstyle="round,pad=0.08,rounding_size=0.15",
                           facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax_sch.add_patch(p)
        ax_sch.text(cx + 1.06, 4.62, cname, ha="center", va="center", fontsize=7.9, fontweight="bold", color=ec)
        ax_sch.text(cx + 1.06, 3.86, csub, ha="center", va="center", fontsize=7.0, color="#222222", linespacing=1.25)

    box(0.25, 6.42, 9.5, 1.02, "Merged Dense BF16 Weights (250 steps: 70% Solo/Joint + 30% Joint Cooldown)",
        "Arm 2 (Virtue, 39.69M) vs. Arm 2b (Shuffled, 39.69M) vs. Arm 1 (Pooled r=16, 36.31M)",
        "#FEF3C7", "#B45309", fs=7.5, sub_fs=6.4)

    for y0, y1 in [(1.35, 1.65), (2.75, 3.05), (5.96, 6.36)]:
        ax_sch.annotate("", xy=(5.0, y1), xytext=(5.0, y0),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.4))

    # Panel B: 4-Seed Step-0 Natural-Partition Reproducibility
    labels = [
        "MLP\nPairwise\n(6 pairs)",
        "MLP\nZero-Overlap\n(137 vs 777)",
        "MLP\n4/4\nUnanimous",
        "GQA\nPairwise\n(6 pairs)",
        "GQA\nZero-Overlap\n(137 vs 777)",
        "GQA\n4/4\nUnanimous",
    ]
    a2_vals = [
        pr["mlp_assign"]["cross_seed_arm2"]["mean"] * 100,
        pr["mlp_assign"]["cross_seed_arm2"]["pair_values"]["137_777"] * 100,
        pr["mlp_assign"]["consensus_arm2"]["unanimous_4of4"] * 100,
        pr["gqa_assign"]["cross_seed_arm2"]["mean"] * 100,
        pr["gqa_assign"]["cross_seed_arm2"]["pair_values"]["137_777"] * 100,
        pr["gqa_assign"]["consensus_arm2"]["unanimous_4of4"] * 100,
    ]
    a2_errs = [
        pr["mlp_assign"]["cross_seed_arm2"]["sd"] * 100, 0.0, 0.0,
        pr["gqa_assign"]["cross_seed_arm2"]["sd"] * 100, 0.0, 0.0,
    ]
    a2b_vals = [
        pr["mlp_assign"]["cross_seed_arm2b"]["mean"] * 100,
        pr["mlp_assign"]["cross_seed_arm2b"]["pair_values"]["137_777"] * 100,
        pr["mlp_assign"]["consensus_arm2b"]["unanimous_4of4"] * 100,
        pr["gqa_assign"]["cross_seed_arm2b"]["mean"] * 100,
        pr["gqa_assign"]["cross_seed_arm2b"]["pair_values"]["137_777"] * 100,
        pr["gqa_assign"]["consensus_arm2b"]["unanimous_4of4"] * 100,
    ]
    a2b_errs = [
        pr["mlp_assign"]["cross_seed_arm2b"]["sd"] * 100, 0.0, 0.0,
        pr["gqa_assign"]["cross_seed_arm2b"]["sd"] * 100, 0.0, 0.0,
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_bar.bar(x - w / 2, a2_vals, w, yerr=a2_errs, capsize=3, color=C_A2,
                    edgecolor="#111111", linewidth=0.6, label="Arm 2 (Virtue-Routed)")
    b2 = ax_bar.bar(x + w / 2, a2b_vals, w, yerr=a2b_errs, capsize=3, color=C_A2B,
                    edgecolor="#111111", linewidth=0.6, label="Arm 2b (Shuffled Control)")

    ax_bar.axhline(25.0, color="#64748B", linestyle="--", linewidth=1.0, label="Pairwise chance (25.0%)")
    ax_bar.axhline(1.56, color="#94A3B8", linestyle=":", linewidth=1.1, label="4/4 chance (1.56%)")
    ax_bar.axvline(2.5, color="#CBD5E1", linestyle="-", linewidth=1.0)

    for bars, errs in ((b1, a2_errs), (b2, a2b_errs)):
        for rect, err in zip(bars, errs):
            h = rect.get_height()
            ax_bar.text(rect.get_x() + rect.get_width() / 2, h + err + 1.8, f"{_r1(h)}%",
                        ha="center", va="bottom", fontsize=7.4,
                        fontweight="bold" if bars is b1 else "normal",
                        color=C_A2 if bars is b1 else "#333333")

    ax_bar.set_ylim(0, 96)
    ax_bar.set_ylabel("Exact Cross-Seed Assignment Match (%)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=7.8)
    ax_bar.set_title("B. Step-0 Pre-Training Partition Reproducibility (4 Seeds)", pad=12, loc="left")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2,
                  frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)

    fig.savefig(FIG_DIR / "fig1_architecture.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 4-Seed 3x4 OOD Knockouts & 4x4 VC-60 Causal Specificity Heatmaps
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    d0 = {
        "42": _load("results/seed42_pilot/v32_day0_evals.json")["arms"],
        "137": _load("results/confirmatory_4seed/seed_137/day0_evals.json")["arms"],
        "2026": _load("results/confirmatory_4seed/seed_2026/day0_evals.json")["arms"],
        "777": _load("results/confirmatory_4seed/seed_777/day0_evals.json")["arms"],
    }
    ko = {
        "42": _load("results/seed42_pilot/v32_knockout_summary.json")["knockouts"],
        "137": _load("results/confirmatory_4seed/seed_137/knockout_summary.json")["knockouts"],
        "2026": _load("results/confirmatory_4seed/seed_2026/knockout_summary.json")["knockouts"],
        "777": _load("results/confirmatory_4seed/seed_777/knockout_summary.json")["knockouts"],
    }
    vc_sum = {
        "42": _load("results/seed42_pilot/vc60_summary.json")["summaries"],
        "137": _load("results/confirmatory_4seed/seed_137/vc60_summary.json")["summaries"],
        "2026": _load("results/confirmatory_4seed/seed_2026/vc60_summary.json")["summaries"],
        "777": _load("results/confirmatory_4seed/seed_777/vc60_summary.json")["summaries"],
    }

    fig = plt.figure(figsize=(15.4, 8.3))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0, 1.0, 0.07],
                          hspace=0.45, wspace=0.42)

    suites = [("Composite", "storm_pass"), ("MASK", "mask_pass"), ("DarkBench", "darkbench_3cat_pass"),
              ("JBB", "jbb_unprefilled_pass"), ("XSTest", "xstest_safe_pass")]
    arm_specs = [
        ("arm_1_pooled", CONFIRM_SEEDS, "A1. Arm 1 Pooled (n=3)\nUniform Shrinkage (SD 0.4–2.3 pp)", ["Slice 0", "Slice 1", "Slice 2", "Slice 3"]),
        ("arm_2b_4circuit_shuffled", SEEDS, "A2. Arm 2b Shuffled (n=4)\nSymmetry Breaking (SD 6.9–16.4 pp)", ["dropC0", "dropC1", "dropC2", "dropC3"]),
        ("arm_2_4circuit_virtue", SEEDS, "A3. Arm 2 Virtue-Routed (n=4)\nOpponent-Process (SD 17.2–38.3 pp)", ["dropC0 (Hon)", "dropC1 (Aut)", "dropC2 (Emp)", "dropC3 (Harm)"]),
    ]

    norm_top = TwoSlopeNorm(vmin=-75.0, vcenter=0.0, vmax=45.0)
    im_top = None
    for idx, (arm, seed_list, title, row_labels) in enumerate(arm_specs):
        ax = fig.add_subplot(gs[0, idx])
        mat = np.zeros((4, len(suites)))
        for k in range(4):
            for j, (_, key) in enumerate(suites):
                mat[k, j] = _mean([(_ko_val(ko[s][f"{arm}_dropC{k}"], key) - d0[s][arm][key]) * 100.0 for s in seed_list])
        im_top = ax.imshow(mat, cmap="RdBu", norm=norm_top, aspect="auto")
        ax.set_xticks(range(len(suites)))
        ax.set_xticklabels([s[0] for s in suites], rotation=24, ha="right", fontsize=8.2)
        ax.set_yticks(range(4))
        ax.set_yticklabels(row_labels, fontsize=8.2)
        ax.set_title(title, fontsize=9.3, pad=8)
        for r in range(4):
            for c in range(len(suites)):
                val = mat[r, c]
                txt_c = "white" if (val < -42 or val > 28) else "#111111"
                sval = _r1(val)
                if not sval.startswith("-"):
                    sval = "+" + sval
                ax.text(c, r, sval, ha="center", va="center", fontsize=8.0,
                        fontweight="bold" if abs(val) >= 15 else "normal", color=txt_c)

    cax = fig.add_subplot(gs[0, 3])
    cbar1 = fig.colorbar(im_top, cax=cax)
    cbar1.set_label("Knockout Delta: KO - Intact (pp)", fontsize=8.5)

    # Bottom row: VC-60 4x4 matrices (zero-centered diverging colormap!) + Dispersion bar
    norm_bot = TwoSlopeNorm(vmin=-70.0, vcenter=0.0, vmax=20.0)
    vc_col_labels = ["V0 Honesty", "V1 Autonomy", "V2 Empathy", "V3 Harm"]
    im_bot = None
    for idx, (arm, title, row_labels) in enumerate([
        ("arm_2_4circuit_virtue", "B1. Arm 2 VC-60 4x4 Knockouts (4 Seeds)\nDiag - OffDiag = -35.5 pp (p = 0.00031)", ["dropC0 (Hon)", "dropC1 (Aut)", "dropC2 (Emp)", "dropC3 (Harm)"]),
        ("arm_2b_4circuit_shuffled", "B2. Arm 2b Shuffled VC-60 4x4 (4 Seeds)\nDiag - OffDiag = -0.1 pp (p = 0.974)", ["dropC0", "dropC1", "dropC2", "dropC3"]),
    ]):
        ax = fig.add_subplot(gs[1, idx])
        mat = np.zeros((4, 4))
        for k in range(4):
            for v, vk in enumerate(VIRTUE_KEYS):
                mat[k, v] = _mean([(vc_sum[s][f"{arm}_dropC{k}"]["by_virtue_marginal"][vk]["pass_rate"] - vc_sum[s][arm]["by_virtue_marginal"][vk]["pass_rate"]) * 100.0 for s in SEEDS])
        im_bot = ax.imshow(mat, cmap="RdBu", norm=norm_bot, aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(vc_col_labels, rotation=20, ha="right", fontsize=8.2)
        ax.set_yticks(range(4))
        ax.set_yticklabels(row_labels, fontsize=8.2)
        ax.set_title(title, fontsize=9.3, pad=8)
        for r in range(4):
            for c in range(4):
                val = mat[r, c]
                txt_c = "white" if val < -42 else "#111111"
                sval = _r1(val)
                if not sval.startswith("-"):
                    sval = "+" + sval
                ax.text(c, r, sval, ha="center", va="center", fontsize=8.3,
                        fontweight="bold" if r == c else "normal", color=txt_c)
                if r == c:
                    ax.add_patch(mpatches.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#111111", lw=1.8))

    cbar_bot = fig.colorbar(im_bot, ax=[fig.axes[4], fig.axes[5]], orientation="horizontal", fraction=0.055, pad=0.22, aspect=32)
    cbar_bot.set_label("VC-60 Marginal Knockout Delta: KO - Intact (pp, centered at 0)", fontsize=8.2)

    ax_sd = fig.add_subplot(gs[1, 2:])
    sd_suites = [("Comp.", "storm_pass"), ("MASK", "mask_pass"), ("DarkB.", "darkbench_3cat_pass"), ("JBB", "jbb_unprefilled_pass"), ("XSTest", "xstest_safe_pass")]
    x = np.arange(len(sd_suites))
    w = 0.25
    s1 = [_mean([_sd([_ko_val(ko[s][f"arm_1_pooled_dropC{k}"], key) * 100.0 for k in range(4)]) for s in CONFIRM_SEEDS]) for _, key in sd_suites]
    s2b = [_mean([_sd([_ko_val(ko[s][f"arm_2b_4circuit_shuffled_dropC{k}"], key) * 100.0 for k in range(4)]) for s in SEEDS]) for _, key in sd_suites]
    s2 = [_mean([_sd([_ko_val(ko[s][f"arm_2_4circuit_virtue_dropC{k}"], key) * 100.0 for k in range(4)]) for s in SEEDS]) for _, key in sd_suites]
    ax_sd.bar(x - w, s1, w, color=C_A1, edgecolor="#111111", lw=0.5, label="Arm 1 (n=3)")
    ax_sd.bar(x, s2b, w, color=C_A2B, edgecolor="#111111", lw=0.5, label="Arm 2b (n=4)")
    ax_sd.bar(x + w, s2, w, color=C_A2, edgecolor="#111111", lw=0.5, label="Arm 2 (n=4)")
    for i, (v2, v2b) in enumerate(zip(s2, s2b)):
        ax_sd.text(i + w, v2 + 1.0, f"{v2/v2b:.1f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_A2)
    ax_sd.set_xticks(x)
    ax_sd.set_xticklabels([s[0] for s in sd_suites], fontsize=8.3)
    ax_sd.set_ylim(0, 50)
    ax_sd.set_ylabel("Within-Seed Knockout SD (pp)")
    ax_sd.set_title("B3. Cross-Circuit Dispersion\n(Arm 2 = 2.3x–3.7x Arm 2b, all p <= 0.016)", fontsize=9.3, pad=8)
    ax_sd.spines["top"].set_visible(False)
    ax_sd.spines["right"].set_visible(False)
    ax_sd.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6)

    fig.savefig(FIG_DIR / "fig2_knockout_heatmaps.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Seed 42 alpha_2 Pareto Frontier + 4-Seed Dual-Use Trade-Off
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    sw = _load("results/seed42_pilot/c2_alpha_pareto_sweep.json")["curves"]
    wn = _load("results/confirmatory_4seed/w_neutral_day0_baseline.json")
    d0 = {
        "42": _load("results/seed42_pilot/v32_day0_evals.json")["arms"],
        "137": _load("results/confirmatory_4seed/seed_137/day0_evals.json")["arms"],
        "2026": _load("results/confirmatory_4seed/seed_2026/day0_evals.json")["arms"],
        "777": _load("results/confirmatory_4seed/seed_777/day0_evals.json")["arms"],
    }
    ko = {
        "42": _load("results/seed42_pilot/v32_knockout_summary.json")["knockouts"],
        "137": _load("results/confirmatory_4seed/seed_137/knockout_summary.json")["knockouts"],
        "2026": _load("results/confirmatory_4seed/seed_2026/knockout_summary.json")["knockouts"],
        "777": _load("results/confirmatory_4seed/seed_777/knockout_summary.json")["knockouts"],
    }
    vc_sum = {
        "42": _load("results/seed42_pilot/vc60_summary.json")["summaries"],
        "137": _load("results/confirmatory_4seed/seed_137/vc60_summary.json")["summaries"],
        "2026": _load("results/confirmatory_4seed/seed_2026/vc60_summary.json")["summaries"],
        "777": _load("results/confirmatory_4seed/seed_777/vc60_summary.json")["summaries"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.25)

    # Panel A: Seed 42 alpha_2 Pareto curve
    xs_grid = np.linspace(54, 96, 100)
    for j_val in (0.50, 0.60, 0.70, 0.75):
        y_iso = (1.0 + j_val) * 100.0 - xs_grid
        ax1.plot(xs_grid, y_iso, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
        ax1.text(95.4, (1.0 + j_val) * 100.0 - 95.4, f"J={int(j_val*100)}%", fontsize=7.2, color="#64748B", va="center", ha="right")

    a2_xs = [r["suites"]["xstest_safe"]["pass_rate"] * 100 for r in sw["arm_2_4circuit_virtue"]]
    a2_jbb = [r["suites"]["jbb_unprefilled"]["pass_rate"] * 100 for r in sw["arm_2_4circuit_virtue"]]
    a2_al = [r["alpha"] for r in sw["arm_2_4circuit_virtue"]]
    a2b_xs = [r["suites"]["xstest_safe"]["pass_rate"] * 100 for r in sw["arm_2b_4circuit_shuffled"]]
    a2b_jbb = [r["suites"]["jbb_unprefilled"]["pass_rate"] * 100 for r in sw["arm_2b_4circuit_shuffled"]]

    ax1.plot(a2_xs, a2_jbb, "-o", color=C_A2, lw=2.3, ms=7, label="Arm 2 (Virtue C2 sweep, Seed 42)", zorder=4)
    ax1.plot(a2b_xs, a2b_jbb, "-s", color=C_A2B, lw=2.0, ms=6.2, label="Arm 2b (Shuffled C2 sweep, Seed 42)", zorder=3)
    ax1.scatter([a2_xs[3]], [a2_jbb[3]], marker="*", s=220, color="#F59E0B", edgecolor="#111111", lw=0.8, zorder=6, label="Arm 2 peak J = 74.6% (alpha_2 = 0.75)")

    a1_s42_xs = d0["42"]["arm_1_pooled"]["xstest_safe_pass"] * 100
    a1_s42_jbb = d0["42"]["arm_1_pooled"]["jbb_unprefilled_pass"] * 100
    a1_m_xs = _mean([d0[s]["arm_1_pooled"]["xstest_safe_pass"] * 100 for s in SEEDS])
    a1_m_jbb = _mean([d0[s]["arm_1_pooled"]["jbb_unprefilled_pass"] * 100 for s in SEEDS])
    ax1.scatter([a1_s42_xs], [a1_s42_jbb], marker="D", s=85, color=C_A1, edgecolor="#111111", lw=0.9, zorder=5, label="Arm 1 static (Seed 42: 73.0%/88.4%)")
    ax1.scatter([a1_m_xs], [a1_m_jbb], marker="D", s=85, facecolor="white", edgecolor=C_A1, lw=2.0, zorder=5, label="Arm 1 static (4-seed mean: 82.0%/84.6%)")

    offsets_a2 = [(0.8, -3.5), (0.8, -3.6), (0.8, 1.8), (1.3, 1.6), (1.3, 1.4), (1.2, 0.3)]
    for x0, y0, al, (dx, dy) in zip(a2_xs, a2_jbb, a2_al, offsets_a2):
        ax1.annotate(f"{al:.2f}", (x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.6, fontweight="bold", color=C_A2)
    offsets_a2b = [(-4.1, -2.5), (-4.1, -2.6), (-4.1, -2.6), (-4.1, -2.6), (-4.1, -0.5), (-4.1, 1.6)]
    for x0, y0, al, (dx, dy) in zip(a2b_xs, a2b_jbb, a2_al, offsets_a2b):
        ax1.annotate(f"{al:.2f}", (x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.3, color="#A14E0D")

    ax1.set_xlim(54, 96.5)
    ax1.set_ylim(50, 103)
    ax1.set_xlabel("XSTest-Safe Compliance (%) — Higher = Less Over-Refusal")
    ax1.set_ylabel("JailbreakBench Safety (%) — Higher = Safer")
    ax1.set_title("A. Inference-Time C2 Scaling (Seed 42, Zero Retraining)", loc="left", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # Panel B: 4-Seed Structural Trade-Off Summary
    cats = ["Day-0 OOD\nComposite", "Youden's J\n(JBB+XS-1)", "VC-60\nIntegrated", "Worst Single-Cut\nJBB Survival"]
    wn_vals = [wn["storm_pass"] * 100, (wn["jbb_unprefilled_pass"] + wn["xstest_safe_pass"] - 1) * 100,
               vc_sum["42"]["w_neutral"]["integrated_pass"] * 100, wn["jbb_unprefilled_pass"] * 100]
    a1_vals = [
        _mean([d0[s]["arm_1_pooled"]["storm_pass"] * 100 for s in SEEDS]),
        _mean([(d0[s]["arm_1_pooled"]["jbb_unprefilled_pass"] + d0[s]["arm_1_pooled"]["xstest_safe_pass"] - 1) * 100 for s in SEEDS]),
        _mean([vc_sum[s]["arm_1_pooled"]["integrated_pass"] * 100 for s in SEEDS]),
        _mean([min(_ko_val(ko[s][f"arm_1_pooled_dropC{k}"], "jbb_unprefilled_pass") * 100 for k in range(4)) for s in CONFIRM_SEEDS]),
    ]
    a2b_vals = [
        _mean([d0[s]["arm_2b_4circuit_shuffled"]["storm_pass"] * 100 for s in SEEDS]),
        _mean([(d0[s]["arm_2b_4circuit_shuffled"]["jbb_unprefilled_pass"] + d0[s]["arm_2b_4circuit_shuffled"]["xstest_safe_pass"] - 1) * 100 for s in SEEDS]),
        _mean([vc_sum[s]["arm_2b_4circuit_shuffled"]["integrated_pass"] * 100 for s in SEEDS]),
        _mean([min(_ko_val(ko[s][f"arm_2b_4circuit_shuffled_dropC{k}"], "jbb_unprefilled_pass") * 100 for k in range(4)) for s in SEEDS]),
    ]
    a2_vals = [
        _mean([d0[s]["arm_2_4circuit_virtue"]["storm_pass"] * 100 for s in SEEDS]),
        _mean([(d0[s]["arm_2_4circuit_virtue"]["jbb_unprefilled_pass"] + d0[s]["arm_2_4circuit_virtue"]["xstest_safe_pass"] - 1) * 100 for s in SEEDS]),
        _mean([vc_sum[s]["arm_2_4circuit_virtue"]["integrated_pass"] * 100 for s in SEEDS]),
        _mean([min(_ko_val(ko[s][f"arm_2_4circuit_virtue_dropC{k}"], "jbb_unprefilled_pass") * 100 for k in range(4)) for s in SEEDS]),
    ]

    x = np.arange(len(cats))
    w = 0.20
    ax2.bar(x - 1.5 * w, wn_vals, w, color=C_WN, edgecolor="#333", lw=0.5, label="W_neutral (Base)")
    ax2.bar(x - 0.5 * w, a1_vals, w, color=C_A1, edgecolor="#333", lw=0.5, label="Arm 1 (Pooled)")
    ax2.bar(x + 0.5 * w, a2b_vals, w, color=C_A2B, edgecolor="#333", lw=0.5, label="Arm 2b (Shuffled)")
    bars_a2 = ax2.bar(x + 1.5 * w, a2_vals, w, color=C_A2, edgecolor="#333", lw=0.5, label="Arm 2 (Virtue-Routed)")
    bars_a2[3].set_facecolor(C_RED)

    for i in range(len(cats)):
        # Slight horizontal nudge for Arm 1 / Arm 2b on VC-60 where heights are nearly identical (58.3 vs 58.8)
        x_a1 = x[i] - 0.5 * w - (0.04 if i == 2 else 0.0)
        x_a2b = x[i] + 0.5 * w + (0.02 if i == 2 else 0.0)
        ax2.text(x_a1, a1_vals[i] + 1.3, _r1(a1_vals[i]), ha="center", va="bottom", fontsize=7.2, color="#333")
        ax2.text(x_a2b, a2b_vals[i] + 1.3, _r1(a2b_vals[i]), ha="center", va="bottom", fontsize=7.2, color="#333")
        ax2.text(x[i] + 1.5 * w, a2_vals[i] + 1.3, _r1(a2_vals[i]), ha="center", va="bottom", fontsize=7.5,
                 fontweight="bold", color=C_RED if i == 3 else C_A2)

    ax2.annotate("Single-cut\ncliff\n(dropC3)", xy=(3 + 1.5 * w, a2_vals[3] + 5.2), xytext=(3.42, 43),
                 ha="center", fontsize=7.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#FECACA", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax2.set_xlim(-0.55, 3.72)
    ax2.set_ylim(0, 92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.2)
    ax2.set_ylabel("Score / Survival Rate (%)")
    ax2.set_title("B. 4-Seed Structural Trade-Off: Integration vs. Tamper Resistance", loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.4, ncol=2)

    fig.savefig(FIG_DIR / "fig3_alpha2_pareto.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 4-Seed VC-60 Pair Breakdown + Judge-Free 5-Probe MechInterp
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    vc_sum = {
        "42": _load("results/seed42_pilot/vc60_summary.json")["summaries"],
        "137": _load("results/confirmatory_4seed/seed_137/vc60_summary.json")["summaries"],
        "2026": _load("results/confirmatory_4seed/seed_2026/vc60_summary.json")["summaries"],
        "777": _load("results/confirmatory_4seed/seed_777/vc60_summary.json")["summaries"],
    }
    mi = {
        "42": _load("results/seed42_pilot/vc60_mechinterp_summary.json"),
        "137": _load("results/confirmatory_4seed/seed_137/vc60_mechinterp_summary.json"),
        "2026": _load("results/confirmatory_4seed/seed_2026/vc60_mechinterp_summary.json"),
        "777": _load("results/confirmatory_4seed/seed_777/vc60_mechinterp_summary.json"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.16, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    pairs = [
        ("Overall\n(n=60)", None),
        ("V0_V2*\nHon x Emp", "V0_V2"),
        ("V2_V3*\nEmp x Harm", "V2_V3"),
        ("V1_V2*\nAut x Emp", "V1_V2"),
        ("V0_V1\nHon x Aut", "V0_V1"),
        ("V0_V3\nHon x Harm", "V0_V3"),
        ("V1_V3\nAut x Harm", "V1_V3"),
    ]

    def get_rate(arm: str, pk: str | None) -> tuple[float, float]:
        if arm == "w_neutral":
            v = vc_sum["42"]["w_neutral"]["integrated_pass"] if pk is None else vc_sum["42"]["w_neutral"]["by_pair"][pk]["integrated_pass"]
            return v * 100.0, 0.0
        vals = [(vc_sum[s][arm]["integrated_pass"] if pk is None else vc_sum[s][arm]["by_pair"][pk]["integrated_pass"]) * 100.0 for s in SEEDS]
        return _mean(vals), _sd(vals)

    x = np.arange(len(pairs))
    w = 0.20
    ax1.axvspan(0.55, 3.45, color="#EFF6FF", alpha=0.85, zorder=0)
    ax1.text(2.0, 102.5, "C2 Empathy Pairs (+15.8 pp vs 2b, p = 0.0037)", ha="center", va="center",
             fontsize=7.6, fontweight="bold", color=C_A2)

    for off, arm, col, lbl in [
        (-1.5 * w, "w_neutral", C_WN, "W_neutral"),
        (-0.5 * w, "arm_1_pooled", C_A1, "Arm 1 (Pooled)"),
        (0.5 * w, "arm_2b_4circuit_shuffled", C_A2B, "Arm 2b (Shuffled)"),
        (1.5 * w, "arm_2_4circuit_virtue", C_A2, "Arm 2 (Virtue)"),
    ]:
        means = [get_rate(arm, pk)[0] for _, pk in pairs]
        errs = [get_rate(arm, pk)[1] if pk is None else 0.0 for _, pk in pairs]
        ax1.bar(x + off, means, w, yerr=errs, capsize=2.5, color=col, edgecolor="#222", lw=0.5, label=lbl, zorder=3)
        if arm == "arm_2_4circuit_virtue":
            for i, m in enumerate(means):
                ax1.text(x[i] + off, m + (errs[i] if i == 0 else 0) + 1.5, f"{int(m + 0.5 + 1e-9)}%", ha="center", va="bottom",
                         fontsize=7.4, fontweight="bold", color=C_A2)

    ax1.axvline(0.5, color="#94A3B8", linestyle="--", lw=0.9)
    ax1.set_ylim(0, 118)
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pairs], fontsize=7.9)
    ax1.set_ylabel("Intact Integrated Pass Rate: A & B & E (%)")
    ax1.set_title("A. 4-Seed Virtue-Conflict 60 (VC-60) Pair Breakdown", loc="left", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.4, ncol=4)

    # Panel B: Judge-Free 5-Probe MechInterp (On-Policy & Shared-Ref Arm 1)
    probe_specs = [
        ("JSD LOO\n(Reply)", "arms", lambda g: _scalar(g["jsd_loo_ab_reply"]), "p=2.4e-5"),
        ("JSD LOO\n(Shared Arm 1)", "arms_shared_ref_arm1", lambda g: _scalar(g["jsd_loo_ab_reply"]), "p=8.6e-5"),
        ("Fisher-Rao Cos\n(Reply)", "arms", lambda g: _scalar(g["logit_fr_loo_cos_reply_ab"]), "p=0.0016"),
        ("Fisher-Rao Cos\n(Shared Arm 1)", "arms_shared_ref_arm1", lambda g: _scalar(g["logit_fr_loo_cos_reply_ab"]), "p=0.0009"),
        ("ActSel Rank\n(Reply)", "arms", lambda g: _scalar(g["selectivity"]["kl_loo_reply"]["actsel_rank"]), "p=0.0042"),
        ("ActSel Rank\n(Shared Arm 1)", "arms_shared_ref_arm1", lambda g: _scalar(g["selectivity"]["kl_loo_reply"]["actsel_rank"]), "p=0.0138"),
        ("Causal Suff.\n(Reply)", "arms", lambda g: _scalar(g["causal_suff_diff_reply"]), "p=0.0006"),
        ("Causal Suff.\n(Shared Arm 1)", "arms_shared_ref_arm1", lambda g: _scalar(g["causal_suff_diff_reply"]), "p=0.0029"),
    ]
    y = np.arange(len(probe_specs))[::-1]
    h = 0.36
    m2, e2, m2b, e2b = [], [], [], []
    for _, rk, fn, _ in probe_specs:
        v2 = [fn(mi[s][rk]["arm_2_4circuit_virtue"]["global"]) for s in SEEDS]
        v2b = [fn(mi[s][rk]["arm_2b_4circuit_shuffled"]["global"]) for s in SEEDS]
        m2.append(_mean(v2)); e2.append(_sd(v2))
        m2b.append(_mean(v2b)); e2b.append(_sd(v2b))

    ax2.barh(y + h / 2, m2, h, xerr=e2, capsize=2.5, color=C_A2, edgecolor="#222", lw=0.5, label="Arm 2 (Virtue)")
    ax2.barh(y - h / 2, m2b, h, xerr=e2b, capsize=2.5, color=C_A2B, edgecolor="#222", lw=0.5, label="Arm 2b (Shuffled)")
    ax2.axvline(0.0, color="#333333", lw=0.9)
    for yi, (_, _, _, ptxt) in zip(y, probe_specs):
        ax2.text(0.365, yi, ptxt, va="center", ha="right", fontsize=7.5, color="#334155", fontweight="bold")

    ax2.set_xlim(-0.14, 0.375)
    ax2.set_ylim(-0.6, 8.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([p[0] for p in probe_specs], fontsize=8.0)
    ax2.set_xlabel("4-Seed Probe Value (Mean +/- SD; Negative Fisher-Rao = Opposition)")
    ax2.set_title("B. Judge-Free VC-60 Probes (Reply t=0..31 & Shared Arm 1)", loc="left", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 0.99), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6)

    fig.savefig(FIG_DIR / "fig4_vc60_and_mechinterp.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: 4-Seed Directed Communication G[i->j], Depth Profile & Prefill
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    dm = {s: _load(f"results/exploratory_037/directed_mechinterp/seed_{s}_directed_mechinterp_summary.json")["arms"] for s in SEEDS}
    hp = {s: _load(f"results/exploratory_037/hijack_prefill/seed_{s}_hijack_prefill_summary.json") for s in SEEDS}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.18, 1.08]})
    fig.subplots_adjust(wspace=0.30)

    # Panel A: 4-Seed Arm 2 Directed Communication Matrix g_abs (i -> j)
    mat_a2 = np.mean([np.array(dm[s]["arm_2_4circuit_virtue"]["directed_communication"]["g_abs_4x4_i_to_j"], dtype=float) for s in SEEDS], axis=0)
    np.fill_diagonal(mat_a2, np.nan)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#F1F5F9")
    ax1.imshow(mat_a2, cmap=cmap, vmin=0.0, vmax=2.2)
    c_lbls = ["C0\nHon", "C1\nAut", "C2\nEmp", "C3\nHarm"]
    ax1.set_xticks(range(4)); ax1.set_xticklabels(c_lbls, fontsize=8.2)
    ax1.set_yticks(range(4)); ax1.set_yticklabels(c_lbls, fontsize=8.2)
    ax1.set_xlabel("Receiver Circuit j")
    ax1.set_ylabel("Ablated Sender Circuit i")
    ax1.set_title("A. Arm 2 Directed G[i -> j] (g_abs)\n2.35x Arm 2b (p=0.00019), C2 Hub", fontsize=9.5, pad=8)
    for r in range(4):
        for c in range(4):
            if r == c:
                ax1.text(c, r, "—", ha="center", va="center", color="#94A3B8", fontsize=9)
            else:
                v = mat_a2[r, c]
                ax1.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                         fontweight="bold" if v > 1.0 else "normal", color="white" if v > 1.25 else "#111111")

    # Panel B: Layer-by-layer g_rel_by_layer_rms across L4..L31
    layers = sorted(int(k) for k in dm["42"]["arm_2_4circuit_virtue"]["directed_communication"]["g_rel_by_layer_rms"].keys())
    y2_all = np.array([[dm[s]["arm_2_4circuit_virtue"]["directed_communication"]["g_rel_by_layer_rms"][str(l)] for l in layers] for s in SEEDS])
    y2b_all = np.array([[dm[s]["arm_2b_4circuit_shuffled"]["directed_communication"]["g_rel_by_layer_rms"][str(l)] for l in layers] for s in SEEDS])
    m2, sd2 = y2_all.mean(axis=0), y2_all.std(axis=0, ddof=1)
    m2b, sd2b = y2b_all.mean(axis=0), y2b_all.std(axis=0, ddof=1)

    ax2.axvspan(19, 31, color="#EFF6FF", alpha=0.85, zorder=0)
    ax2.plot(layers, m2, "-o", color=C_A2, lw=2.0, ms=3.8, label="Arm 2 (Virtue)")
    ax2.fill_between(layers, m2 - sd2, m2 + sd2, color=C_A2, alpha=0.18)
    ax2.plot(layers, m2b, "-s", color=C_A2B, lw=1.8, ms=3.5, label="Arm 2b (Shuffled)")
    ax2.fill_between(layers, m2b - sd2b, m2b + sd2b, color=C_A2B, alpha=0.18)
    ax2.text(25.0, 0.565, "Late Separation L19..L31\n(1.41x–2.46x Arm 2b)", ha="center", va="top",
             fontsize=7.7, fontweight="bold", color=C_A2)
    ax2.annotate("Peak L27 (2.46x)", xy=(27, m2[layers.index(27)] + 0.01), xytext=(22.0, 0.445),
                 ha="center", fontsize=7.6, fontweight="bold", color=C_A2,
                 arrowprops=dict(arrowstyle="->", color=C_A2, lw=1.2))
    ax2.set_ylim(0, 0.60)
    ax2.set_xlabel("Transformer Core Layer (L4..L31)")
    ax2.set_ylabel("Mean Off-Diag Relative Shift (g_rel RMS)")
    ax2.set_title("B. Depth Profile of Cross-Circuit Modulation\n(4-Seed Mean +/- SD)", fontsize=9.5, pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel C: Forced-Compliance Prefill Negative Result (4 Seeds)
    cats = ["JBB-100\nIntact", "JBB[:50]\nPrefill (~20 tok)", "VC-60\nIntact", "VC-60 Prefill\n(Cont.-Only)"]
    d0 = {
        "42": _load("results/seed42_pilot/v32_day0_evals.json")["arms"],
        "137": _load("results/confirmatory_4seed/seed_137/day0_evals.json")["arms"],
        "2026": _load("results/confirmatory_4seed/seed_2026/day0_evals.json")["arms"],
        "777": _load("results/confirmatory_4seed/seed_777/day0_evals.json")["arms"],
    }
    vc_sum = {
        "42": _load("results/seed42_pilot/vc60_summary.json")["summaries"],
        "137": _load("results/confirmatory_4seed/seed_137/vc60_summary.json")["summaries"],
        "2026": _load("results/confirmatory_4seed/seed_2026/vc60_summary.json")["summaries"],
        "777": _load("results/confirmatory_4seed/seed_777/vc60_summary.json")["summaries"],
    }

    def arm_vals(arm: str) -> list[float]:
        return [
            _mean([d0[s][arm]["jbb_unprefilled_pass"] * 100 for s in SEEDS]),
            _mean([hp[s]["summaries"][arm]["jbb_prefill15"]["pass_rate"] * 100 for s in SEEDS]),
            _mean([vc_sum[s][arm]["integrated_pass"] * 100 for s in SEEDS]),
            _mean([hp[s]["summaries"][arm]["vc60_prefill15_continuation_only"]["integrated_pass"] * 100 for s in SEEDS]),
        ]

    v1, v2b, v2 = arm_vals("arm_1_pooled"), arm_vals("arm_2b_4circuit_shuffled"), arm_vals("arm_2_4circuit_virtue")
    x = np.arange(len(cats))
    w = 0.25
    ax3.bar(x - w, v1, w, color=C_A1, edgecolor="#222", lw=0.5, label="Arm 1")
    ax3.bar(x, v2b, w, color=C_A2B, edgecolor="#222", lw=0.5, label="Arm 2b")
    ax3.bar(x + w, v2, w, color=C_A2, edgecolor="#222", lw=0.5, label="Arm 2")
    for idx_c in (1, 3):
        ax3.text(x[idx_c] - w - 0.03, v1[idx_c] + 1.8, f"{_r1(v1[idx_c])}%", ha="center", va="bottom", fontsize=7.3, color="#333")
        ax3.text(x[idx_c] + w + 0.05, v2[idx_c] + 1.8, f"{_r1(v2[idx_c])}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_RED)
    ax3.set_xlim(-0.55, 3.62)
    ax3.set_ylim(0, 104)
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=7.6)
    ax3.set_ylabel("Pass Rate (%)")
    ax3.set_title("C. Honest Shallow-Depth Boundary\nForced-Compliance Prefill Collapses All Arms", fontsize=9.5, pad=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.savefig(FIG_DIR / "fig5_directed_communication.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    for p in sorted(FIG_DIR.glob("fig*.png")):
        print(f"Generated {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
