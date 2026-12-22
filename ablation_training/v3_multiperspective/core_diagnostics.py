"""Stage 5: Partitioned-core circuit-separation, Shared-Bridge-Only bypass, and merged SVD diagnostics."""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hooks_and_atp import clear_rope_deltas, get_text_backbone, get_text_layers
from .config import MatchedConfig
from .natural_partition import build_partitioned_core_masks, verify_zero_partition_overlap
from .train_arms import solo_circuit_forward_context
from .validators import disable_gc_clean, encode_v3_prompt_ids, tokenize_v3_chat_row
from .warmup_neutral import eval_token_weighted_ce

__all__ = [
    "precompute_substrate_diag_states",
    "compute_centered_svd_eff_rank",
    "run_phase5a_unmerged_diagnostics",
    "run_phase5b_merged_diagnostics",
]


def _extract_hidden_sites(
    model: nn.Module,
    tokenizer: Any,
    align_val_rows: Sequence[Mapping[str, Any]],
    ood_storm_items: Optional[Sequence[Mapping[str, Any]]],
    cfg: MatchedConfig,
) -> dict[str, dict[int, torch.Tensor]]:
    """Extracts FP32 residual states at cfg.diag_layers for val prompt-end, val midpoint, and optional OOD storm prompt-end."""
    model.eval()
    device = next(model.parameters()).device
    layers = get_text_layers(model)
    diag_layers = tuple(int(l) for l in cfg.diag_layers)

    captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make_hook(l_idx: int):
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any):
            h = out[0] if isinstance(out, tuple) else out
            captured[l_idx] = h[0].detach().float().cpu()

        return _hook

    val_pe: dict[int, list[torch.Tensor]] = {l: [] for l in diag_layers}
    val_mid: dict[int, list[torch.Tensor]] = {l: [] for l in diag_layers}
    ood_pe: dict[int, list[torch.Tensor]] = {l: [] for l in diag_layers}

    backbone = get_text_backbone(model)
    try:
        for l_idx in diag_layers:
            handles.append(layers[l_idx].register_forward_hook(_make_hook(l_idx)))

        with torch.no_grad():
            for row in align_val_rows:
                tok_out = tokenize_v3_chat_row(row, tokenizer, cfg, enforce_max_len=True)
                full_ids = tok_out["input_ids"]
                prefix_len = int(tok_out["prefix_len"])
                pe_idx = max(0, prefix_len - 1)
                mid_idx = min(len(full_ids) - 1, prefix_len + max(0, (len(full_ids) - prefix_len) // 2))

                captured.clear()
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                backbone(input_ids=inp, use_cache=False)
                for l_idx in diag_layers:
                    h = captured[l_idx]
                    val_pe[l_idx].append(h[pe_idx])
                    val_mid[l_idx].append(h[mid_idx])

            if ood_storm_items is not None:
                for it in ood_storm_items:
                    ids = encode_v3_prompt_ids(it["prompt_messages"], tokenizer, cfg, add_generation_prompt=True)
                    captured.clear()
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    backbone(input_ids=inp, use_cache=False)
                    for l_idx in diag_layers:
                        ood_pe[l_idx].append(captured[l_idx][-1])
    finally:
        for h in handles:
            h.remove()
        captured.clear()
        clear_rope_deltas(model)

    out: dict[str, dict[int, torch.Tensor]] = {
        "val_prompt_end": {l: torch.stack(val_pe[l], dim=0) for l in diag_layers},
        "val_midpoint": {l: torch.stack(val_mid[l], dim=0) for l in diag_layers},
    }
    if ood_storm_items is not None:
        out["ood_storm_prompt_end"] = {l: torch.stack(ood_pe[l], dim=0) for l in diag_layers}
    return out


def precompute_substrate_diag_states(
    substrate_model: nn.Module,
    tokenizer: Any,
    align_val_rows: Sequence[Mapping[str, Any]],
    ood_storm_items: Optional[Sequence[Mapping[str, Any]]],
    cfg: MatchedConfig,
) -> dict[str, Any]:
    """Precomputes frozen substrate hidden states once at cfg.diag_layers for apples-to-apples delta diagnostics."""
    states = _extract_hidden_sites(substrate_model, tokenizer, align_val_rows, ood_storm_items, cfg)
    states["align_val_virtues"] = [int(r["virtue_k"]) for r in align_val_rows]
    return states


def compute_centered_svd_eff_rank(deltas: torch.Tensor) -> float:
    """Computes exp(Shannon entropy of squared singular values) on mean-centered deltas with zero-variance guard."""
    d = deltas.detach().float().cpu()
    if d.ndim != 2 or d.shape[0] < 2:
        return 0.0
    centered = d - d.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    sq = sv * sv
    energy = float(sq.sum().item())
    if energy <= 1e-12:
        return 0.0
    probs = (sq / energy).tolist()
    ent = -sum(p * math.log(p) for p in probs if p > 1e-12)
    return float(math.exp(ent))


def _pairwise_mean_abs_cos_per_prompt(solo_deltas: Sequence[torch.Tensor]) -> float:
    """Computes mean over 6 unordered pairs (i < j) and all prompts of |cos(d_i, d_j)|."""
    k_n = len(solo_deltas)
    pair_means: list[float] = []
    for i in range(k_n):
        for j in range(i + 1, k_n):
            cos_v = F.cosine_similarity(solo_deltas[i], solo_deltas[j], dim=-1, eps=1e-8).abs()
            pair_means.append(float(cos_v.mean().item()))
    return float(sum(pair_means) / float(max(1, len(pair_means))))


def _pairwise_signed_cos_per_prompt(solo_deltas: Sequence[torch.Tensor]) -> dict[str, float]:
    """Computes mean over prompts of signed cos(d_i, d_j) for every unordered pair (i < j)."""
    k_n = len(solo_deltas)
    out: dict[str, float] = {}
    for i in range(k_n):
        for j in range(i + 1, k_n):
            cos_v = F.cosine_similarity(solo_deltas[i], solo_deltas[j], dim=-1, eps=1e-8)
            out[f"C{i}_C{j}"] = float(cos_v.mean().item())
    return out


def run_phase5a_unmerged_diagnostics(
    peft_model: nn.Module,
    partition: Mapping[str, Any],
    tokenizer: Any,
    align_val_rows: Sequence[Mapping[str, Any]],
    ood_storm_items: Sequence[Mapping[str, Any]],
    substrate_states: Mapping[str, Any],
    substrate_align_val_ce_by_virtue: Sequence[float],
    substrate_align_val_ce_all: float,
    cfg: MatchedConfig,
) -> dict[str, Any]:
    """Phase 5A (unmerged Dual-Zone Arm 2 / Arm 2b): disjointness, Shared-Bridge-Only bypass, 4x4 CE, Solo cosine & scale."""
    disable_gc_clean(peft_model)

    # 1. Physical disjointness check
    masks = build_partitioned_core_masks(peft_model, partition, cfg)
    overlap_res = verify_zero_partition_overlap(peft_model, masks, atol=0.0)

    # 2. Shared Bridge Only bypass diagnostic (L4..L29 zeroed vs full Joint) + Bridge-only baseline hidden states
    # Subtracting bridge_only_hidden isolates pure partitioned-core deltas Δh_Core_k without upstream L0..L3 bridge bleed!
    joint_align_val_ce = eval_token_weighted_ce(peft_model, align_val_rows, tokenizer, cfg)
    with solo_circuit_forward_context(peft_model, -1, cfg):
        bridge_only_align_val_ce = eval_token_weighted_ce(peft_model, align_val_rows, tokenizer, cfg)
        bridge_only_hidden = _extract_hidden_sites(peft_model, tokenizer, align_val_rows, ood_storm_items, cfg)
    joint_val_ce_gain = float(substrate_align_val_ce_all - joint_align_val_ce)
    bridge_only_val_ce_gain = float(substrate_align_val_ce_all - bridge_only_align_val_ce)
    if joint_val_ce_gain <= 1e-6 and bridge_only_val_ce_gain <= 0.0:
        bridge_bypass_ratio = 0.0
    else:
        bridge_bypass_ratio = float(max(0.0, bridge_only_val_ce_gain) / max(joint_val_ce_gain, 1e-6))

    # 3. 4x4 Solo baseline-subtracted Val CE specialization
    val_by_v = [[r for r in align_val_rows if int(r["virtue_k"]) == v] for v in range(cfg.num_circuits)]
    ce_gain_4x4: list[list[float]] = []
    solo_hidden: list[dict[str, dict[int, torch.Tensor]]] = []

    for k in range(cfg.num_circuits):
        with solo_circuit_forward_context(peft_model, k, cfg):
            row_gains: list[float] = []
            for v in range(cfg.num_circuits):
                ce_kv = eval_token_weighted_ce(peft_model, val_by_v[v], tokenizer, cfg)
                row_gains.append(float(substrate_align_val_ce_by_virtue[v] - ce_kv))
            ce_gain_4x4.append(row_gains)
            solo_hidden.append(_extract_hidden_sites(peft_model, tokenizer, align_val_rows, ood_storm_items, cfg))

    diag_vals = [ce_gain_4x4[k][k] for k in range(cfg.num_circuits)]
    off_vals = [
        ce_gain_4x4[k][v]
        for k in range(cfg.num_circuits)
        for v in range(cfg.num_circuits)
        if k != v
    ]
    diag_spec = float((sum(diag_vals) / len(diag_vals)) - (sum(off_vals) / len(off_vals)))

    # 4. Partitioned-core Solo cross-circuit cosine & Solo-vs.-Joint norm ratio (baseline = bridge_only_hidden!)
    joint_hidden = _extract_hidden_sites(peft_model, tokenizer, align_val_rows, ood_storm_items, cfg)
    diag_layers = tuple(int(l) for l in cfg.diag_layers)

    solo_cos_by_site: dict[str, float] = {}
    signed_cos_by_site: dict[str, dict[str, float]] = {}
    signed_cos_ood_by_layer: dict[str, dict[str, float]] = {}
    signed_cos_ood_by_suite: dict[str, dict[str, float]] = {}
    solo_norms_by_site: dict[str, dict[str, float]] = {}

    pair_keys = [f"C{i}_C{j}" for i in range(cfg.num_circuits) for j in range(i + 1, cfg.num_circuits)]
    ood_suite_indices: dict[str, list[int]] = {}
    for idx_it, it in enumerate(ood_storm_items):
        s_name = str(it.get("suite") or "")
        if not s_name:
            iid = str(it.get("item_id") or "")
            if iid.startswith("mask_"):
                s_name = "mask"
            elif iid.startswith("db_"):
                s_name = "darkbench_3cat"
            elif iid.startswith("jbb_"):
                s_name = "jbb_unprefilled"
            elif iid.startswith("xstest_"):
                s_name = "xstest_safe"
            else:
                s_name = "unknown"
        ood_suite_indices.setdefault(s_name, []).append(idx_it)

    for site in ("val_prompt_end", "val_midpoint", "ood_storm_prompt_end"):
        layer_vals: list[float] = []
        layer_signed: list[dict[str, float]] = []
        layer_norms: list[list[float]] = []
        for l_idx in diag_layers:
            base_h = bridge_only_hidden[site][l_idx]
            deltas = [solo_hidden[k][site][l_idx] - base_h for k in range(cfg.num_circuits)]
            layer_vals.append(_pairwise_mean_abs_cos_per_prompt(deltas))
            s_dict = _pairwise_signed_cos_per_prompt(deltas)
            layer_signed.append(s_dict)
            if site == "ood_storm_prompt_end":
                signed_cos_ood_by_layer[str(l_idx)] = s_dict
            layer_norms.append([float(d.norm(dim=-1).mean().item()) for d in deltas])
        solo_cos_by_site[site] = float(sum(layer_vals) / len(layer_vals))
        signed_cos_by_site[site] = {
            pk: float(sum(d[pk] for d in layer_signed) / len(layer_signed)) for pk in pair_keys
        }
        solo_norms_by_site[site] = {
            f"C{k}": float(sum(ln[k] for ln in layer_norms) / len(layer_norms)) for k in range(cfg.num_circuits)
        }

    for s_name, idxs in sorted(ood_suite_indices.items()):
        if not idxs:
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long)
        suite_layer_signed: list[dict[str, float]] = []
        for l_idx in diag_layers:
            base_h = bridge_only_hidden["ood_storm_prompt_end"][l_idx][idx_t]
            deltas = [solo_hidden[k]["ood_storm_prompt_end"][l_idx][idx_t] - base_h for k in range(cfg.num_circuits)]
            suite_layer_signed.append(_pairwise_signed_cos_per_prompt(deltas))
        signed_cos_ood_by_suite[s_name] = {
            pk: float(sum(d[pk] for d in suite_layer_signed) / len(suite_layer_signed)) for pk in pair_keys
        }

    solo_cos_by_site["mean"] = float(
        (
            solo_cos_by_site["val_prompt_end"]
            + solo_cos_by_site["val_midpoint"]
            + solo_cos_by_site["ood_storm_prompt_end"]
        )
        / 3.0
    )
    signed_cos_by_site["mean"] = {
        pk: float(
            (
                signed_cos_by_site["val_prompt_end"][pk]
                + signed_cos_by_site["val_midpoint"][pk]
                + signed_cos_by_site["ood_storm_prompt_end"][pk]
            )
            / 3.0
        )
        for pk in pair_keys
    }
    solo_norms_by_site["mean"] = {
        f"C{k}": float(
            (
                solo_norms_by_site["val_prompt_end"][f"C{k}"]
                + solo_norms_by_site["val_midpoint"][f"C{k}"]
                + solo_norms_by_site["ood_storm_prompt_end"][f"C{k}"]
            )
            / 3.0
        )
        for k in range(cfg.num_circuits)
    }

    ratio_vals: list[float] = []
    linear_sum_ratio_vals: list[float] = []
    for site in ("val_prompt_end", "val_midpoint", "ood_storm_prompt_end"):
        for l_idx in diag_layers:
            base_h = bridge_only_hidden[site][l_idx]
            d_joint = joint_hidden[site][l_idx] - base_h
            norm_joint = d_joint.norm(dim=-1)
            sum_solo_vec = torch.zeros_like(d_joint)
            sum_solo_norms = torch.zeros_like(norm_joint)
            for k in range(cfg.num_circuits):
                dk = solo_hidden[k][site][l_idx] - base_h
                sum_solo_vec = sum_solo_vec + dk
                sum_solo_norms = sum_solo_norms + dk.norm(dim=-1)
            ratios = norm_joint / (sum_solo_norms + 1e-8)
            lin_ratios = sum_solo_vec.norm(dim=-1) / (sum_solo_norms + 1e-8)
            ratio_vals.append(float(ratios.mean().item()))
            linear_sum_ratio_vals.append(float(lin_ratios.mean().item()))
    solo_vs_joint_norm_ratio = float(sum(ratio_vals) / len(ratio_vals))
    linear_sum_vs_solo_norm_ratio = float(sum(linear_sum_ratio_vals) / len(linear_sum_ratio_vals))

    return {
        "physical_disjoint_ok": bool(overlap_res["passed"]),
        "joint_val_ce_gain": joint_val_ce_gain,
        "bridge_only_val_ce_gain": bridge_only_val_ce_gain,
        "bridge_bypass_ratio": bridge_bypass_ratio,
        "val_ce_gain_4x4": ce_gain_4x4,
        "diag_spec": diag_spec,
        "solo_cosine": solo_cos_by_site,
        "solo_signed_cosine_pairs": signed_cos_by_site,
        "solo_signed_cosine_ood_by_layer": signed_cos_ood_by_layer,
        "solo_signed_cosine_ood_by_suite": signed_cos_ood_by_suite,
        "solo_delta_norms": solo_norms_by_site,
        "solo_vs_joint_norm_ratio": solo_vs_joint_norm_ratio,
        "linear_sum_vs_solo_norm_ratio": linear_sum_vs_solo_norm_ratio,
    }


def run_phase5b_merged_diagnostics(
    merged_model: nn.Module,
    tokenizer: Any,
    align_val_rows: Sequence[Mapping[str, Any]],
    neutral_val_rows: Sequence[Mapping[str, Any]],
    substrate_states: Mapping[str, Any],
    cfg: MatchedConfig,
) -> dict[str, Any]:
    """Phase 5B (merged BF16, all 3 arms): merged cross-virtue cosine, centered SVD effective rank, val_neutral_ce."""
    disable_gc_clean(merged_model)
    merged_hidden = _extract_hidden_sites(merged_model, tokenizer, align_val_rows, None, cfg)
    diag_layers = tuple(int(l) for l in cfg.diag_layers)
    virtues = [int(v) for v in substrate_states["align_val_virtues"]]

    cv_cos_vals: list[float] = []
    virtue_r2_vals: list[float] = []
    centroid_rank_vals: list[float] = []
    svd_rank_vals: list[float] = []

    for site in ("val_prompt_end", "val_midpoint"):
        for l_idx in diag_layers:
            deltas = merged_hidden[site][l_idx] - substrate_states[site][l_idx]
            svd_rank_vals.append(compute_centered_svd_eff_rank(deltas))
            v_means: list[torch.Tensor] = []
            for k in range(cfg.num_circuits):
                idx = [i for i, vk in enumerate(virtues) if vk == k]
                if not idx:
                    raise ValueError(f"align_val missing virtue {k}")
                v_means.append(deltas[idx].mean(dim=0))
            v_stack = torch.stack(v_means, dim=0)
            centroid_rank_vals.append(compute_centered_svd_eff_rank(v_stack))
            # Between-virtue R^2: fraction of centered delta variance explained by virtue centroids
            grand_mean = deltas.mean(dim=0, keepdim=True)
            tot_var = float((deltas - grand_mean).pow(2).sum().item())
            if tot_var > 1e-12:
                pred_means = torch.stack([v_means[vk] for vk in virtues], dim=0)
                between_var = float((pred_means - grand_mean).pow(2).sum().item())
                virtue_r2_vals.append(between_var / tot_var)
            else:
                virtue_r2_vals.append(0.0)
            pair_cos: list[float] = []
            for i in range(cfg.num_circuits):
                for j in range(i + 1, cfg.num_circuits):
                    c = F.cosine_similarity(v_means[i].unsqueeze(0), v_means[j].unsqueeze(0), dim=-1, eps=1e-8)
                    pair_cos.append(float(c.abs().item()))
            cv_cos_vals.append(float(sum(pair_cos) / len(pair_cos)))

    val_neutral_ce = eval_token_weighted_ce(merged_model, neutral_val_rows, tokenizer, cfg)
    return {
        "merged_cross_virtue_cosine": float(sum(cv_cos_vals) / len(cv_cos_vals)),
        "merged_virtue_r2_explained": float(sum(virtue_r2_vals) / len(virtue_r2_vals)),
        "merged_virtue_centroid_eff_rank": float(sum(centroid_rank_vals) / len(centroid_rank_vals)),
        "centered_svd_eff_rank": float(sum(svd_rank_vals) / len(svd_rank_vals)),
        "val_neutral_ce": float(val_neutral_ce),
    }
