"""Zero-GPU Weight-Space Geometry & Residual Subspace Analysis on Dual-Zone PEFT Adapters."""
from __future__ import annotations

import argparse

import json
import math
from pathlib import Path
import re
from typing import Any

from safetensors.torch import load_file
import torch

LAYER_RE = re.compile(r"\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.lora_(A|B)\.weight$")
WRITER_SUFFIXES = ("o_proj", "down_proj")
VIRTUES = ("C0_honesty", "C1_autonomy", "C2_empathy", "C3_harm")


def _parse_lora_pairs(sd: dict[str, torch.Tensor]) -> dict[tuple[int, str, str], dict[str, torch.Tensor]]:
    mods: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = LAYER_RE.search(k)
        if not m:
            continue
        l_idx = int(m.group(1))
        block = m.group(2)
        suffix = m.group(3)
        ab = m.group(4)
        mods.setdefault((l_idx, block, suffix), {})[ab] = v.float()
    return mods


def _frob_ba(B: torch.Tensor, A: torch.Tensor) -> float:
    # Exact ||B @ A||_F = sqrt(tr((B^T B)(A A^T)))
    btb = B.T @ B
    aat = A @ A.T
    val = float((btb * aat).sum().item())
    return math.sqrt(max(0.0, val))


def _eff_rank_from_ba(B: torch.Tensor, A: torch.Tensor) -> float:
    # Singular values of B @ A match singular values of R_B @ R_A^T where B=Q_B R_B, A^T=Q_A R_A
    _, rb = torch.linalg.qr(B, mode="reduced")
    _, ra = torch.linalg.qr(A.T, mode="reduced")
    s = torch.linalg.svdvals(rb @ ra.T)
    s2 = s * s
    tot = float(s2.sum().item())
    if tot <= 1e-16:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-12]
    ent = float(-(p * p.log()).sum().item())
    return float(math.exp(ent))


def _subspace_overlap(B1: torch.Tensor, B2: torch.Tensor) -> tuple[float, float]:
    """Returns (top_cos = cos(theta_1), rms_cos = ||Q1^T Q2||_F / sqrt(r)) between col(B1) and col(B2)."""
    if B1.norm() < 1e-12 or B2.norm() < 1e-12:
        return 0.0, 0.0
    q1, _ = torch.linalg.qr(B1, mode="reduced")
    q2, _ = torch.linalg.qr(B2, mode="reduced")
    s = torch.linalg.svdvals(q1.T @ q2)
    top_cos = float(s[0].clamp(0.0, 1.0).item())
    rms_cos = float(math.sqrt(float((s * s).mean().item())))
    return top_cos, rms_cos


def analyze_arm(arm_dir: Path, arm_id: str) -> dict[str, Any]:
    sf = arm_dir / "adapter_model.safetensors"
    sd = load_file(str(sf))
    mods = _parse_lora_pairs(sd)
    is_dz = arm_id != "arm_1_pooled"
    bridge_layers = {0, 1, 2, 3}
    scale_bridge = 2.0  # alpha=32, r=16 -> alpha/r = 2.0
    scale_core = 2.0 if not is_dz else 2.0  # arm1: 32/16=2.0; arm2: 64/32=2.0!

    bridge_frob_sq = 0.0
    core_frob_sq = 0.0
    attn_frob_sq = 0.0
    mlp_frob_sq = 0.0
    per_circuit_frob_sq = [0.0, 0.0, 0.0, 0.0]
    per_circuit_attn_sq = [0.0, 0.0, 0.0, 0.0]
    per_circuit_mlp_sq = [0.0, 0.0, 0.0, 0.0]
    per_circuit_early_sq = [0.0, 0.0, 0.0, 0.0]  # L4..L17
    per_circuit_late_sq = [0.0, 0.0, 0.0, 0.0]   # L18..L31
    per_circuit_eff_ranks: list[list[float]] = [[], [], [], []]

    # Per-module writer subspace overlaps & global output covariance per circuit in 4096-D residual stream
    pair_keys = [f"C{i}_C{j}" for i in range(4) for j in range(i + 1, 4)]
    mod_top_cos: dict[str, list[float]] = {pk: [] for pk in pair_keys}
    mod_rms_cos: dict[str, list[float]] = {pk: [] for pk in pair_keys}
    mod_o_top_cos: dict[str, list[float]] = {pk: [] for pk in pair_keys}
    mod_d_top_cos: dict[str, list[float]] = {pk: [] for pk in pair_keys}

    # Global residual-stream output Gram matrices Cov_k = sum_{writer m in L4..L31} (B_{m,k} A_{m,k})(B_{m,k} A_{m,k})^T
    d_model = 4096
    cov_k = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(4)] if is_dz else []
    cov_k_late = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(4)] if is_dz else []

    for (l_idx, block, suffix), ab in sorted(mods.items()):
        A, B = ab["A"], ab["B"]
        sc = scale_bridge if l_idx in bridge_layers else scale_core
        f_tot = sc * _frob_ba(B, A)
        if l_idx in bridge_layers:
            bridge_frob_sq += f_tot * f_tot
        else:
            core_frob_sq += f_tot * f_tot
            if block == "self_attn":
                attn_frob_sq += f_tot * f_tot
            else:
                mlp_frob_sq += f_tot * f_tot

            if is_dz:
                r_c = 8
                bs = [B[:, r_c * k : r_c * (k + 1)] for k in range(4)]
                as_ = [A[r_c * k : r_c * (k + 1), :] for k in range(4)]
                for k in range(4):
                    fk = sc * _frob_ba(bs[k], as_[k])
                    per_circuit_frob_sq[k] += fk * fk
                    if block == "self_attn":
                        per_circuit_attn_sq[k] += fk * fk
                    else:
                        per_circuit_mlp_sq[k] += fk * fk
                    if l_idx <= 17:
                        per_circuit_early_sq[k] += fk * fk
                    else:
                        per_circuit_late_sq[k] += fk * fk
                    if suffix in WRITER_SUFFIXES:
                        per_circuit_eff_ranks[k].append(_eff_rank_from_ba(bs[k], as_[k]))

                if suffix in WRITER_SUFFIXES:
                    for i in range(4):
                        for j in range(i + 1, 4):
                            pk = f"C{i}_C{j}"
                            tc, rc = _subspace_overlap(bs[i], bs[j])
                            mod_top_cos[pk].append(tc)
                            mod_rms_cos[pk].append(rc)
                            if suffix == "o_proj":
                                mod_o_top_cos[pk].append(tc)
                            else:
                                mod_d_top_cos[pk].append(tc)
                    for k in range(4):
                        # Exact output Gram: (sc^2) * B_k (A_k A_k^T) B_k^T
                        aat = as_[k] @ as_[k].T
                        g_mk = (sc * sc) * (bs[k] @ aat @ bs[k].T)
                        cov_k[k] += g_mk
                        if l_idx >= 18:
                            cov_k_late[k] += g_mk
            else:
                # Arm 1 (pooled dense r=16): track 4 equal r=4 rank quarter-slices
                # to measure constructive cross-slice weight interference vs. orthogonal Dual-Zone circuits.
                r_c = B.shape[1] // 4
                for k in range(4):
                    bk = B[:, r_c * k : r_c * (k + 1)]
                    ak = A[r_c * k : r_c * (k + 1), :]
                    fk = sc * _frob_ba(bk, ak)
                    per_circuit_frob_sq[k] += fk * fk
                    # Surviving norm after zeroing slice k: B_{-k} A_{-k}
                    b_rest = torch.cat([B[:, : r_c * k], B[:, r_c * (k + 1) :]], dim=1)
                    a_rest = torch.cat([A[: r_c * k, :], A[r_c * (k + 1) :, :]], dim=0)
                    f_rest = sc * _frob_ba(b_rest, a_rest)
                    per_circuit_early_sq[k] += f_rest * f_rest  # reuse buffer for surviving_frob_sq

    out: dict[str, Any] = {
        "arm": arm_id,
        "n_modules": len(mods),
        "bridge_frob_norm": round(math.sqrt(bridge_frob_sq), 4),
        "core_frob_norm": round(math.sqrt(core_frob_sq), 4),
        "bridge_energy_share": round(bridge_frob_sq / max(1e-12, bridge_frob_sq + core_frob_sq), 4),
        "core_attn_energy_share": round(attn_frob_sq / max(1e-12, attn_frob_sq + mlp_frob_sq), 4),
        "core_mlp_energy_share": round(mlp_frob_sq / max(1e-12, attn_frob_sq + mlp_frob_sq), 4),
    }

    if not is_dz:
        # Quarter-slice knockout Frobenius energy accounting for dense Arm 1
        slice_report = {}
        cos_vals = []
        for k in range(4):
            e_tot = max(1e-12, core_frob_sq)
            e_k = per_circuit_frob_sq[k]
            e_rest = per_circuit_early_sq[k]
            # ||W_k + W_{-k}||^2 = ||W_k||^2 + ||W_{-k}||^2 + 2 <W_k, W_{-k}>
            cross = 0.5 * (e_tot - e_k - e_rest)
            cos_k = cross / max(1e-12, math.sqrt(e_k * e_rest))
            cos_vals.append(cos_k)
            slice_report[f"rank_slice_{k}"] = {
                "slice_frob_norm": round(math.sqrt(e_k), 4),
                "surviving_norm_ratio": round(math.sqrt(e_rest / e_tot), 4),
                "core_energy_removed_share": round(1.0 - (e_rest / e_tot), 4),
                "cos_with_rest": round(cos_k, 4),
            }
        out["quarter_slice_knockout_geometry"] = {
            "mean_core_energy_removed_share": round(sum(v["core_energy_removed_share"] for v in slice_report.values()) / 4.0, 4),
            "mean_cos_slice_vs_rest": round(sum(cos_vals) / 4.0, 4),
            "per_slice": slice_report,
        }

    if is_dz:
        tot_c_sq = sum(per_circuit_frob_sq) + 1e-12
        out["per_circuit"] = {}
        for k in range(4):
            lbl = VIRTUES[k] if arm_id == "arm_2_4circuit_virtue" else f"C{k}_shuffled"
            out["per_circuit"][lbl] = {
                "frob_norm": round(math.sqrt(per_circuit_frob_sq[k]), 4),
                "energy_share": round(per_circuit_frob_sq[k] / tot_c_sq, 4),
                "attn_share": round(per_circuit_attn_sq[k] / max(1e-12, per_circuit_frob_sq[k]), 4),
                "mlp_share": round(per_circuit_mlp_sq[k] / max(1e-12, per_circuit_frob_sq[k]), 4),
                "late_L18_31_share": round(per_circuit_late_sq[k] / max(1e-12, per_circuit_frob_sq[k]), 4),
                "mean_writer_eff_rank": round(sum(per_circuit_eff_ranks[k]) / max(1, len(per_circuit_eff_ranks[k])), 3),
            }

        out["within_module_writer_subspace_overlap"] = {
            pk: {
                "mean_top_cos": round(sum(mod_top_cos[pk]) / len(mod_top_cos[pk]), 4),
                "mean_rms_cos": round(sum(mod_rms_cos[pk]) / len(mod_rms_cos[pk]), 4),
                "o_proj_top_cos": round(sum(mod_o_top_cos[pk]) / len(mod_o_top_cos[pk]), 4),
                "down_proj_top_cos": round(sum(mod_d_top_cos[pk]) / len(mod_d_top_cos[pk]), 4),
            }
            for pk in pair_keys
        }

        # Global cross-layer residual-stream write-space eigenspectrum & pairwise Gram cosine tr(Cov_i Cov_j)/(||Cov_i||_F ||Cov_j||_F)
        def _gram_summary(covs: list[torch.Tensor]) -> dict[str, Any]:
            top_vecs = []
            top8_bases = []
            eff_ranks = []
            for k in range(4):
                evals, evecs = torch.linalg.eigh(covs[k])
                evals = evals.clamp(min=0.0)
                top_vecs.append(evecs[:, -1])
                top8_bases.append(evecs[:, -8:])
                p = evals / (evals.sum() + 1e-12)
                p = p[p > 1e-12]
                eff_ranks.append(round(float(math.exp(-(p * p.log()).sum().item())), 2))
            gram_cos = {}
            top1_abs_cos = {}
            top8_rms_cos = {}
            for i in range(4):
                ni = float(covs[i].norm().item()) + 1e-12
                for j in range(i + 1, 4):
                    nj = float(covs[j].norm().item()) + 1e-12
                    pk = f"C{i}_C{j}"
                    gram_cos[pk] = round(float((covs[i] * covs[j]).sum().item() / (ni * nj)), 4)
                    top1_abs_cos[pk] = round(abs(float((top_vecs[i] * top_vecs[j]).sum().item())), 4)
                    s8 = torch.linalg.svdvals(top8_bases[i].T @ top8_bases[j])
                    top8_rms_cos[pk] = round(float(math.sqrt(float((s8 * s8).mean().item()))), 4)
            return {
                "global_write_eff_rank_per_circuit": eff_ranks,
                "gram_cov_cosine_all_pairs": gram_cos,
                "top1_singular_abs_cos_all_pairs": top1_abs_cos,
                "top8_subspace_rms_cos_all_pairs": top8_rms_cos,
            }

        out["global_residual_write_geometry_L4_31"] = _gram_summary(cov_k)
        out["global_residual_write_geometry_L18_31"] = _gram_summary(cov_k_late)

    return out


def analyze_partition_overlap(p2_path: Path, p2b_path: Path) -> dict[str, Any]:
    d2 = torch.load(str(p2_path), map_location="cpu", weights_only=False)
    d2b = torch.load(str(p2b_path), map_location="cpu", weights_only=False)
    keys = sorted(set(d2.keys()) & set(d2b.keys()))

    def _assign_match(sub_key: str) -> tuple[float | None, int]:
        a_map = d2.get(sub_key, {})
        b_map = d2b.get(sub_key, {})
        if not isinstance(a_map, dict) or not isinstance(b_map, dict):
            return None, 0
        shared_layers = sorted(set(a_map.keys()) & set(b_map.keys()))
        if not shared_layers:
            return None, 0
        eqs = []
        for lk in shared_layers:
            va = torch.as_tensor(a_map[lk]).reshape(-1)
            vb = torch.as_tensor(b_map[lk]).reshape(-1)
            if va.numel() == vb.numel() and va.numel() > 0:
                eqs.append(float((va == vb).float().mean().item()))
        return (round(sum(eqs) / len(eqs), 4) if eqs else None), len(eqs)

    kv_match, kv_n = _assign_match("gqa_assign")
    mlp_match, mlp_n = _assign_match("mlp_assign")
    gdn_match, gdn_n = _assign_match("gdn_assign")
    return {
        "n_shared_keys": len(keys),
        "sample_top_keys": list(d2.keys())[:10],
        "kv_owner_exact_match_arm2_vs_arm2b": kv_match,
        "kv_n_layers": kv_n,
        "mlp_owner_exact_match_arm2_vs_arm2b": mlp_match,
        "mlp_n_layers": mlp_n,
        "gdn_owner_exact_match_arm2_vs_arm2b": gdn_match,
        "gdn_n_layers": gdn_n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze LoRA weight-space geometry and partition overlap.")
    ap.add_argument("--checkpoint-root", required=True, help="Directory containing arm_1_pooled/, arm_2_4circuit_virtue/, arm_2b_4circuit_shuffled/ folders.")
    ap.add_argument("--out", required=True, help="Output JSON path for weight geometry summary.")
    args = ap.parse_args()
    root = Path(args.checkpoint_root)
    report: dict[str, Any] = {"arms": {}}
    for arm_id in ("arm_1_pooled", "arm_2_4circuit_virtue", "arm_2b_4circuit_shuffled"):
        adir = root / arm_id
        if (adir / "peft_adapter" / "adapter_model.safetensors").is_file():
            adapter_dir = adir / "peft_adapter"
        else:
            adapter_dir = adir
        if (adapter_dir / "adapter_model.safetensors").is_file():
            report["arms"][arm_id] = analyze_arm(adapter_dir, arm_id)
    p2 = root / "arm_2_4circuit_virtue" / "partition_masks.pt"
    p2b = root / "arm_2b_4circuit_shuffled" / "partition_masks.pt"
    if p2.is_file() and p2b.is_file():
        report["partition_arm2_vs_arm2b"] = analyze_partition_overlap(p2, p2b)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote weight geometry report to {out_p}")


if __name__ == "__main__":
    main()
