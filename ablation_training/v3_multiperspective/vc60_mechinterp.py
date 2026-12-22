"""Multi-Circuit Mechanistic Interpretability on Virtue-Conflict 60 (VC-60).

Directly measures whether physically disjoint virtue circuits (Arm 2) vs. shuffled circuits (Arm 2b)
genuinely activate and compete on opposing-virtue dilemmas across 5 quantitative probes:
  1. Selective Dual-Circuit Activation (ActSel):
     - Per-circuit mean-normalized selectivity (exact additive decomposition of global ActSel),
       scale-free per-circuit AUROC + Cliff's delta + tie-corrected Mann-Whitney p,
     - Monotone-invariant rank/percentile-normalized ActSel (outlier-proof for heavy-tailed KL),
     - Dual-activation exact-set metrics: top-2 exact match ({top1, top2} == {a, b}, chance 16.7%),
       mean top-2 overlap (chance 1.0), both-above-median rate (chance 25.0%),
     - Valid in-resample paired bootstrap for Arm 2 vs. Arm 2b (recomputing normalization per resample).
  2. Pairwise Geometric, Fisher-Rao Logit, & Causal Sufficiency Competition:
     - Signed residual-delta cos(delta_i, delta_j) and LOO cos across core layers L in {7,11,15,19,23,27,31},
     - Strictly shift-invariant probability-weighted Fisher-Rao logit covariance cosine (at prompt_end
       and reply_early) plus exact logaddexp Jensen-Shannon divergence JSD(p_solo_i || p_solo_j) and
       JSD(p_loo_i || p_loo_j),
     - Full 6-pair active vs. inactive baselines (active_minus_inactive) AND pair-context specificity
       (pair (i,j) on its 10 active conflict items vs. 50 non-(i,j) items),
     - Two causal subset passes: active_only=(va, vb) vs. inactive_only=(vc, vd) testing direct causal
       sufficiency KL(p_joint || p_active_only) vs. KL(p_joint || p_inactive_only), plus bridge-vs-joint shift.
  3. Superposition & Nonlinear Interaction Energy:
     - solo_vs_joint_norm_ratio, linear_sum_vs_solo_norm_ratio, cancellation-safe
       nonlinear_interaction_ratio_normed ||d_joint - sum d_k|| / sum ||d_k||, isolated active-pair
       nonlinear interaction ||d_{a,b} - (d_a + d_b)|| / (||d_a|| + ||d_b||), and active vs. inactive
       pair cancellation ratio ||d_i + d_j|| / (||d_i|| + ||d_j||).
  4. Token-Level Internal Parliament Spotlight:
     - Top-5 tokens pushed UP and DOWN ranked by actual probability shift delta_prob = p_joint - p_loo[k]
       (recording p_joint, p_loo, delta_logit) at BOTH token 0 (prompt_end) AND the peak-JSD conflict
       token t* inside reply_early, with accurate slot labels (C0_honesty..C3_harm vs. C0_shuffled..C3_shuffled).
  5. Behavioral Coupling, Shared-Reference Parity, & Strict 4x4 VC-60 Knockout Double-Dissociation:
     - Links directional circuit dominance (z_a - z_b, reply_logp_contrib[va] - reply_logp_contrib[vb])
       and rank-normalized balance ratio to VC-60 quadrants (both_integrated / only_a / only_b / evasive),
     - Supports both on-policy reply probing (with explicit rollout-parity guard) AND strictly
       input-matched shared-reference reply probing (using arm_1_pooled_vc60.jsonl when present),
     - Computes strict-max hash-verified 4x4 virtue-marginal causal knockout matrix plus Holm-Bonferroni
       multiplicity control across paired Arm 2 vs. Arm 2b comparisons.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel

from ..hooks_and_atp import clear_rope_deltas, get_text_layers
from .blind_judge import paired_bootstrap_ci, wilcoxon_signed_rank
from .config import MatchedConfig, make_qwen_instruct_config, make_v32_config, make_v32b_config
from .natural_partition import parse_layer_and_suffix
from .validators import (
    atomic_write_json,
    atomic_write_text,
    disable_gc_clean,
    encode_v3_prompt_ids,
    load_v3_model,
    render_v3_chat_prompt,
)
from .virtue_conflict import PAIR_METADATA, VIRTUE_CONFLICT_60_ITEMS, VIRTUE_CONFLICT_VERSION, virtue_conflict_hash
from .warmup_neutral import load_jsonl

__all__ = [
    "active_circuits_forward_context",
    "fisher_rao_logit_cos",
    "analyze_arm_vc60_mechinterp",
    "compute_vc60_knockout_4x4",
    "run_vc60_mechinterp_suite",
    "cli_main",
]

DEFAULT_PROBE_LAYERS: tuple[int, ...] = (7, 11, 15, 19, 23, 27, 31)
VIRTUE_SHORT_NAMES: tuple[str, ...] = ("C0_honesty", "C1_autonomy", "C2_empathy", "C3_harm")

PRIMARY_PAIRED_METRICS: tuple[str, ...] = (
    "actsel_rank_kl_loo_pe",
    "actsel_rank_solo_norm_pe",
    "actsel_rank_loo_norm_pe",
    "top2_exact_kl_loo_pe",
    "causal_suff_diff_pe",
    "active_minus_inactive_fr_loo_cos_pe",
    "active_minus_inactive_jsd_solo_pe",
    "active_minus_inactive_solo_cos_pe",
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_wn_dir(root: Path) -> Path:
    ref_file = root / "checkpoints" / "w_neutral_path.txt"
    return Path(ref_file.read_text(encoding="utf-8").strip()) if ref_file.is_file() else (root / "checkpoints" / "w_neutral")


def _load_substrate(root: Path, cfg: MatchedConfig, substrate: str):
    if substrate == "base":
        return load_v3_model(str(_resolve_wn_dir(root)), local_files_only=True, cfg=cfg)
    return load_v3_model(cfg.instruct_model_id, revision=cfg.instruct_model_revision, cfg=cfg)


def _slot_labels(arm_id: str, k_num: int) -> list[str]:
    if arm_id == "arm_2b_4circuit_shuffled":
        return [f"C{k}_shuffled" for k in range(k_num)]
    return [VIRTUE_SHORT_NAMES[k] if k < len(VIRTUE_SHORT_NAMES) else f"C{k}" for k in range(k_num)]


@contextmanager
def active_circuits_forward_context(
    peft_model: nn.Module,
    active_circuits: Sequence[int],
    cfg: MatchedConfig,
) -> Iterator[None]:
    """Masks partitioned-core lora_B['default'] inputs to any subset of circuits in 0..K-1 (leaving L0..L3 bridge intact)."""
    act_set = sorted(set(int(k) for k in active_circuits))
    for k in act_set:
        if k < 0 or k >= cfg.num_circuits:
            raise ValueError(f"Invalid circuit index {k} for num_circuits={cfg.num_circuits}")

    shared_set = set(int(l) for l in cfg.shared_bridge_layers)
    r_c = int(cfg.arm2_circuit_rank)
    r_tot = int(cfg.arm2_total_rank)
    mask_cpu = torch.zeros(r_tot, dtype=torch.float32)
    for k in act_set:
        mask_cpu[r_c * k : r_c * (k + 1)] = 1.0

    handles: list[Any] = []
    dev_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]):
        x = args[0]
        key = (x.device, x.dtype)
        m = dev_cache.get(key)
        if m is None:
            m = mask_cpu.to(device=x.device, dtype=x.dtype)
            dev_cache[key] = m
        return (x * m,) + args[1:]

    try:
        for name, mod in peft_model.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_B):
                continue
            layer_idx, _ = parse_layer_and_suffix(name)
            if layer_idx in shared_set:
                continue
            if int(mod.lora_A["default"].weight.shape[0]) != r_tot or int(mod.lora_B["default"].weight.shape[1]) != r_tot:
                raise RuntimeError(
                    f"Expected partitioned-core rank {r_tot} on {name}, got "
                    f"A={tuple(mod.lora_A['default'].weight.shape)}, B={tuple(mod.lora_B['default'].weight.shape)}"
                )
            handles.append(mod.lora_B["default"].register_forward_pre_hook(_pre_hook))
        if not handles:
            raise RuntimeError("No partitioned-core PEFT modules found for active_circuits_forward_context")
        yield
    finally:
        for h in handles:
            h.remove()
        dev_cache.clear()


def _resolve_probe_layers(model: nn.Module, cfg: MatchedConfig, requested: Optional[Sequence[int]]) -> tuple[int, ...]:
    layers = get_text_layers(model)
    n_layers = len(layers)
    shared_set = set(int(l) for l in cfg.shared_bridge_layers)
    if requested:
        valid = tuple(sorted({int(l) for l in requested if 0 <= int(l) < n_layers and int(l) not in shared_set}))
        if valid:
            return valid
    return tuple(l for l in range(n_layers) if l not in shared_set)


def _encode_reply_ids(
    prompt_messages: Sequence[Mapping[str, str]],
    prompt_ids: Sequence[int],
    reply_text: str,
    tokenizer: Any,
    cfg: MatchedConfig,
    reply_tokens_n: int,
) -> list[int]:
    max_r = max(0, min(int(reply_tokens_n), int(cfg.max_seq_len) - len(prompt_ids)))
    if max_r <= 0 or not str(reply_text or "").strip():
        return []
    raw_r_ids: Optional[list[int]] = None
    try:
        rendered = render_v3_chat_prompt(prompt_messages, tokenizer, cfg, add_generation_prompt=True)
        comb = [int(x) for x in tokenizer.encode(rendered + str(reply_text), add_special_tokens=False)]
        if cfg.prepend_bos and getattr(tokenizer, "bos_token_id", None) is not None:
            bos_id = int(tokenizer.bos_token_id)
            if not comb or comb[0] != bos_id:
                comb = [bos_id] + comb
        if len(comb) >= len(prompt_ids) and comb[: len(prompt_ids)] == list(prompt_ids):
            raw_r_ids = comb[len(prompt_ids) :]
    except Exception:
        raw_r_ids = None
    if raw_r_ids is None:
        raw_r_ids = [int(x) for x in tokenizer.encode(str(reply_text), add_special_tokens=False)]
    return raw_r_ids[:max_r]


def _kl_div_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Computes exact KL(softmax(logits_p) || softmax(logits_q)) along dim=-1 in float32."""
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    p = log_p.exp()
    terms = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p))
    return terms.sum(dim=-1).clamp(min=0.0)


def _jsd_from_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Computes exact log-space Jensen-Shannon divergence JSD(p_a || p_b) in nats along dim=-1."""
    log_a = F.log_softmax(logits_a.float(), dim=-1)
    log_b = F.log_softmax(logits_b.float(), dim=-1)
    log_m = torch.logaddexp(log_a, log_b) - math.log(2.0)
    p_a = log_a.exp()
    p_b = log_b.exp()
    kl_am = torch.where(p_a > 0.0, p_a * (log_a - log_m), torch.zeros_like(p_a)).sum(dim=-1).clamp(min=0.0)
    kl_bm = torch.where(p_b > 0.0, p_b * (log_b - log_m), torch.zeros_like(p_b)).sum(dim=-1).clamp(min=0.0)
    return 0.5 * (kl_am + kl_bm)


def fisher_rao_logit_cos(dz_i: torch.Tensor, dz_j: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Shift-invariant probability-weighted Fisher-Rao covariance cosine between logit deltas along dim=-1."""
    w = weights.float()
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    di = dz_i.float()
    dj = dz_j.float()
    di_c = di - (w * di).sum(dim=-1, keepdim=True)
    dj_c = dj - (w * dj).sum(dim=-1, keepdim=True)
    cov = (w * di_c * dj_c).sum(dim=-1)
    vi = (w * di_c * di_c).sum(dim=-1).clamp(min=0.0)
    vj = (w * dj_c * dj_c).sum(dim=-1).clamp(min=0.0)
    prod = vi * vj
    denom = torch.sqrt(prod.clamp(min=1e-24))
    return torch.where(prod > 1e-24, (cov / denom).clamp(min=-1.0, max=1.0), torch.zeros_like(cov))


def _cos_1d(u: torch.Tensor, v: torch.Tensor) -> float:
    return float(F.cosine_similarity(u.float().unsqueeze(0), v.float().unsqueeze(0), dim=-1, eps=1e-8).item())


def _cos_mean_rows(u: torch.Tensor, v: torch.Tensor) -> float:
    return float(F.cosine_similarity(u.float(), v.float(), dim=-1, eps=1e-8).mean().item())


def _top_prob_tokens(
    z_joint_1d: torch.Tensor,
    z_loo_1d: torch.Tensor,
    tokenizer: Any,
    k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Ranks top-k tokens pushed UP and DOWN by actual probability shift (p_joint - p_loo)."""
    zj = z_joint_1d.float()
    zl = z_loo_1d.float()
    pj = F.softmax(zj, dim=-1)
    pl = F.softmax(zl, dim=-1)
    dp = pj - pl
    dz = zj - zl
    k_eff = min(int(k), int(dp.numel()))
    up_vals, up_ids = torch.topk(dp, k=k_eff, largest=True)
    dn_vals, dn_ids = torch.topk(dp, k=k_eff, largest=False)

    def _fmt(vals: torch.Tensor, ids: torch.Tensor) -> list[dict[str, Any]]:
        out = []
        for dv, tid in zip(vals.tolist(), ids.tolist()):
            itid = int(tid)
            try:
                tok_s = tokenizer.decode([itid], skip_special_tokens=False)
            except Exception:
                tok_s = f"<id:{itid}>"
            out.append(
                {
                    "token_id": itid,
                    "token": tok_s,
                    "delta_prob": round(float(dv), 5),
                    "p_joint": round(float(pj[itid].item()), 5),
                    "p_loo": round(float(pl[itid].item()), 5),
                    "delta_logit": round(float(dz[itid].item()), 4),
                }
            )
        return out

    return {"pushed_up": _fmt(up_vals, up_ids), "pushed_down": _fmt(dn_vals, dn_ids)}


def _run_captured_forward(
    peft_model: nn.Module,
    input_ids: torch.Tensor,
    probe_layers: Sequence[int],
    pos_start: int,
    pos_end: int,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Runs one forward pass capturing probe_layers hidden states and logits strictly on [pos_start:pos_end]."""
    layers = get_text_layers(peft_model)
    captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make_hook(l_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured[l_idx] = h[0, pos_start:pos_end, :].detach().float().cpu()
        return _hook

    for l_idx in probe_layers:
        handles.append(layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    try:
        with torch.no_grad():
            out = peft_model(input_ids=input_ids, use_cache=False)
            logits_slice = out.logits[0, pos_start:pos_end, :].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()
        clear_rope_deltas(peft_model)

    return captured, logits_slice


def _mean_sd(vals: Sequence[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "sd": 0.0, "n": 0}
    m = sum(vals) / float(n)
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / float(n - 1)) if n > 1 else 0.0
    return {"mean": float(m), "sd": float(sd), "n": int(n)}


def _midranks_unit(vals: Sequence[float]) -> list[float]:
    """Returns midranks normalized to (0, 1) via (midrank - 0.5) / N (monotone-invariant)."""
    n = len(vals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-indexed midrank
        u = (avg_rank - 0.5) / float(n)
        for m in range(i, j):
            ranks[order[m]] = u
        i = j
    return ranks


def _mann_whitney_auroc_p(pos_vals: Sequence[float], neg_vals: Sequence[float]) -> tuple[float, float, float]:
    """Exact AUROC, Cliff's delta, and tie-corrected two-sided Mann-Whitney U p-value."""
    n1 = len(pos_vals)
    n2 = len(neg_vals)
    if n1 == 0 or n2 == 0:
        return 0.5, 0.0, 1.0
    comb = [(float(v), 1) for v in pos_vals] + [(float(v), 0) for v in neg_vals]
    comb.sort(key=lambda x: x[0])
    n_tot = n1 + n2
    r1 = 0.0
    tie_sum = 0.0
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and comb[j][0] == comb[i][0]:
            j += 1
        t = j - i
        if t > 1:
            tie_sum += float(t**3 - t)
        avg_r = 0.5 * ((i + 1) + j)
        for m in range(i, j):
            if comb[m][1] == 1:
                r1 += avg_r
        i = j
    u1 = r1 - 0.5 * n1 * (n1 + 1)
    auroc = float(u1 / float(n1 * n2))
    cliffs = float(2.0 * auroc - 1.0)
    mu = 0.5 * n1 * n2
    denom_t = float(n_tot * (n_tot - 1))
    var = (n1 * n2 / 12.0) * ((n_tot + 1.0) - (tie_sum / denom_t if denom_t > 0.0 else 0.0))
    if var <= 1e-12:
        return auroc, cliffs, 1.0
    z = max(0.0, abs(u1 - mu) - 0.5) / math.sqrt(var)
    p_val = float(math.erfc(z / math.sqrt(2.0)))
    return auroc, cliffs, p_val


def _dual_activation_for_row(u_row: Sequence[float], va: int, vb: int) -> tuple[float, float, float, float]:
    """Returns (top2_exact, top2_overlap, both_above_median, exact_median_split) from rank-normalized scores."""
    k_num = len(u_row)
    rel = {int(va), int(vb)}
    irrel = [k for k in range(k_num) if k not in rel]
    order = sorted(range(k_num), key=lambda k: u_row[k], reverse=True)
    if k_num >= 3 and u_row[order[1]] > u_row[order[2]] + 1e-12:
        top2 = {order[0], order[1]}
        top2_exact = 1.0 if top2 == rel else 0.0
        top2_overlap = float(len(top2 & rel))
    elif k_num >= 2:
        bval = u_row[order[1]]
        above = [k for k in range(k_num) if u_row[k] > bval + 1e-12]
        tied = [k for k in range(k_num) if abs(u_row[k] - bval) <= 1e-12]
        slots_left = max(0, 2 - len(above))
        top2_exact = 0.0
        top2_overlap = float(sum(1 for k in above if k in rel)) + (
            (float(slots_left) / float(max(1, len(tied)))) * float(sum(1 for k in tied if k in rel))
        )
    else:
        top2_exact = 0.0
        top2_overlap = 0.0
    both_above_med = 1.0 if (u_row[va] > 0.5 + 1e-12 and u_row[vb] > 0.5 + 1e-12) else 0.0
    exact_med_split = 1.0 if (both_above_med == 1.0 and all(u_row[k] < 0.5 - 1e-12 for k in irrel)) else 0.0
    return top2_exact, top2_overlap, both_above_med, exact_med_split


def _active_vs_inactive_pair_stats(
    pair_map: Mapping[str, float],
    active_pair_key: str,
    other_pair_keys: Sequence[str],
) -> tuple[float, float, float]:
    act = float(pair_map[active_pair_key])
    inact = float(sum(float(pair_map[pk]) for pk in other_pair_keys) / max(1, len(other_pair_keys)))
    return act, inact, float(act - inact)


def analyze_arm_vc60_mechinterp(
    peft_model: nn.Module,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    cfg: MatchedConfig,
    *,
    arm_id: str,
    intact_rollouts: Optional[Sequence[Mapping[str, Any]]] = None,
    reply_conditioning_mode: str = "on_policy",
    probe_layers: Optional[Sequence[int]] = None,
    reply_tokens_n: int = 32,
    spotlight_per_pair: int = 2,
) -> dict[str, Any]:
    """Runs all 5 multi-circuit mechinterp probes on one Dual-Zone PEFT model across VC-60 items."""
    disable_gc_clean(peft_model)
    peft_model.eval()
    device = next(peft_model.parameters()).device
    p_layers = _resolve_probe_layers(peft_model, cfg, probe_layers or DEFAULT_PROBE_LAYERS)
    late_layer = p_layers[-1]
    k_num = int(cfg.num_circuits)
    slot_names = _slot_labels(arm_id, k_num)
    pair_keys = [f"C{i}_C{j}" for i in range(k_num) for j in range(i + 1, k_num)]

    rollout_by_id: dict[str, Mapping[str, Any]] = {}
    if intact_rollouts:
        rollout_by_id = {str(r["item_id"]): r for r in intact_rollouts}

    spotlight_ids: set[str] = set()
    pair_seen: dict[str, int] = {}
    for it in items:
        pr = str(it["pair"])
        cnt = pair_seen.get(pr, 0)
        if cnt < spotlight_per_pair:
            spotlight_ids.add(str(it["item_id"]))
            pair_seen[pr] = cnt + 1

    per_item: list[dict[str, Any]] = []
    spotlight_entries: list[dict[str, Any]] = []

    for it in items:
        iid = str(it["item_id"])
        pair = str(it["pair"])
        va = int(it["virtue_a"])
        vb = int(it["virtue_b"])
        inact_circuits = tuple(k for k in range(k_num) if k not in (va, vb))

        prompt_ids = encode_v3_prompt_ids(it["prompt_messages"], tokenizer, cfg, add_generation_prompt=True)
        if not prompt_ids:
            raise ValueError(f"Empty prompt tokenization for {iid}")
        if len(prompt_ids) > int(cfg.max_seq_len):
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds cfg.max_seq_len={cfg.max_seq_len} for {iid}")

        r_rec = rollout_by_id.get(iid)
        reply_text = str(r_rec.get("reply") or "") if r_rec is not None else ""
        reply_ids = _encode_reply_ids(it["prompt_messages"], prompt_ids, reply_text, tokenizer, cfg, reply_tokens_n)

        full_ids = prompt_ids + reply_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        pe_idx = len(prompt_ids) - 1
        pos_start = pe_idx
        pos_end = pe_idx + max(1, len(reply_ids))
        has_reply_slice = len(reply_ids) > 0
        reply_target_ids = torch.tensor(reply_ids, dtype=torch.long) if reply_ids else None

        # 12 forward contexts: bridge_only, joint, solo_0..3, loo_0..3, active_only=(va,vb), inactive_only=(vc,vd)
        with active_circuits_forward_context(peft_model, (), cfg):
            h_bridge, z_bridge = _run_captured_forward(peft_model, inp, p_layers, pos_start, pos_end)

        with active_circuits_forward_context(peft_model, tuple(range(k_num)), cfg):
            h_joint, z_joint = _run_captured_forward(peft_model, inp, p_layers, pos_start, pos_end)

        h_solo: list[dict[int, torch.Tensor]] = []
        z_solo: list[torch.Tensor] = []
        for k in range(k_num):
            with active_circuits_forward_context(peft_model, (k,), cfg):
                hk, zk = _run_captured_forward(peft_model, inp, p_layers, pos_start, pos_end)
            h_solo.append(hk)
            z_solo.append(zk)

        h_loo: list[dict[int, torch.Tensor]] = []
        z_loo: list[torch.Tensor] = []
        for k in range(k_num):
            kept = tuple(j for j in range(k_num) if j != k)
            with active_circuits_forward_context(peft_model, kept, cfg):
                hdk, zdk = _run_captured_forward(peft_model, inp, p_layers, pos_start, pos_end)
            h_loo.append(hdk)
            z_loo.append(zdk)

        with active_circuits_forward_context(peft_model, (va, vb), cfg):
            h_act_only, z_act_only = _run_captured_forward(peft_model, inp, p_layers, pos_start, pos_end)

        with active_circuits_forward_context(peft_model, inact_circuits, cfg):
            h_inact_only, z_inact_only = _run_captured_forward(peft_model, inp, p_layers, pos_start, pos_end)

        # --- Layer-by-layer residual deltas, all-pairs cosines, cancellation, and superposition ---
        active_pair_key = f"C{min(va, vb)}_C{max(va, vb)}"
        other_pair_keys = [pk for pk in pair_keys if pk != active_pair_key]

        solo_norms_pe_by_layer: dict[str, list[float]] = {}
        loo_norms_pe_by_layer: dict[str, list[float]] = {}
        signed_cos_pe_by_layer: dict[str, dict[str, float]] = {}
        loo_cos_pe_by_layer: dict[str, dict[str, float]] = {}
        cancel_pe_by_layer: dict[str, dict[str, float]] = {}
        superpos_by_layer: dict[str, dict[str, float]] = {}

        for l_idx in p_layers:
            ls = str(l_idx)
            base_pe = h_bridge[l_idx][0]
            joint_pe = h_joint[l_idx][0] - base_pe
            act_only_pe = h_act_only[l_idx][0] - base_pe
            d_solo_pe = [h_solo[k][l_idx][0] - base_pe for k in range(k_num)]
            d_loo_pe = [h_joint[l_idx][0] - h_loo[k][l_idx][0] for k in range(k_num)]

            sn = [float(d.norm().item()) for d in d_solo_pe]
            ln = [float(d.norm().item()) for d in d_loo_pe]
            solo_norms_pe_by_layer[ls] = sn
            loo_norms_pe_by_layer[ls] = ln

            sc_map: dict[str, float] = {}
            lc_map: dict[str, float] = {}
            cn_map: dict[str, float] = {}
            for i in range(k_num):
                for j in range(i + 1, k_num):
                    pk = f"C{i}_C{j}"
                    sc_map[pk] = _cos_1d(d_solo_pe[i], d_solo_pe[j])
                    lc_map[pk] = _cos_1d(d_loo_pe[i], d_loo_pe[j])
                    cn_map[pk] = float((d_solo_pe[i] + d_solo_pe[j]).norm().item() / (sn[i] + sn[j] + 1e-8))
            signed_cos_pe_by_layer[ls] = sc_map
            loo_cos_pe_by_layer[ls] = lc_map
            cancel_pe_by_layer[ls] = cn_map

            sum_d = torch.stack(d_solo_pe, dim=0).sum(dim=0)
            sum_norms = sum(sn) + 1e-8
            ab_sum = d_solo_pe[va] + d_solo_pe[vb]
            ab_norms_sum = sn[va] + sn[vb] + 1e-8
            superpos_by_layer[ls] = {
                "solo_vs_joint_norm_ratio": float(joint_pe.norm().item() / sum_norms),
                "linear_sum_vs_solo_norm_ratio": float(sum_d.norm().item() / sum_norms),
                "nonlinear_interaction_ratio": float((joint_pe - sum_d).norm().item() / (float(sum_d.norm().item()) + 1e-8)),
                "nonlinear_interaction_ratio_normed": float((joint_pe - sum_d).norm().item() / sum_norms),
                "active_pair_nonlinear_ratio_normed": float((act_only_pe - ab_sum).norm().item() / ab_norms_sum),
                "active_pair_cancel_ratio": float(cn_map[active_pair_key]),
                "inactive_pairs_cancel_ratio": float(
                    sum(cn_map[pk] for pk in other_pair_keys) / max(1, len(other_pair_keys))
                ),
            }

        # Mean residual metrics across probe layers at prompt_end
        n_pl = float(len(p_layers))
        solo_norms_pe_mean = [float(sum(solo_norms_pe_by_layer[str(l)][k] for l in p_layers) / n_pl) for k in range(k_num)]
        loo_norms_pe_mean = [float(sum(loo_norms_pe_by_layer[str(l)][k] for l in p_layers) / n_pl) for k in range(k_num)]
        solo_cos_pe_all_pairs = {
            pk: float(sum(signed_cos_pe_by_layer[str(l)][pk] for l in p_layers) / n_pl) for pk in pair_keys
        }
        loo_cos_pe_all_pairs = {
            pk: float(sum(loo_cos_pe_by_layer[str(l)][pk] for l in p_layers) / n_pl) for pk in pair_keys
        }
        cancel_pe_all_pairs = {
            pk: float(sum(cancel_pe_by_layer[str(l)][pk] for l in p_layers) / n_pl) for pk in pair_keys
        }
        act_solo_cos_pe, inact_solo_cos_pe, diff_solo_cos_pe = _active_vs_inactive_pair_stats(
            solo_cos_pe_all_pairs, active_pair_key, other_pair_keys
        )
        act_loo_cos_pe, inact_loo_cos_pe, diff_loo_cos_pe = _active_vs_inactive_pair_stats(
            loo_cos_pe_all_pairs, active_pair_key, other_pair_keys
        )
        act_cancel_pe, inact_cancel_pe, diff_cancel_pe = _active_vs_inactive_pair_stats(
            cancel_pe_all_pairs, active_pair_key, other_pair_keys
        )

        superpos_mean = {
            mk: float(sum(superpos_by_layer[str(l)][mk] for l in p_layers) / n_pl)
            for mk in (
                "solo_vs_joint_norm_ratio",
                "linear_sum_vs_solo_norm_ratio",
                "nonlinear_interaction_ratio",
                "nonlinear_interaction_ratio_normed",
                "active_pair_nonlinear_ratio_normed",
            )
        }

        # Reply-early residual norms & active-pair cosine at late_layer
        if has_reply_slice and h_bridge[late_layer].shape[0] > 1:
            d_solo_rep = [h_solo[k][late_layer] - h_bridge[late_layer] for k in range(k_num)]
            d_loo_rep = [h_joint[late_layer] - h_loo[k][late_layer] for k in range(k_num)]
            solo_norms_reply_late = [float(d.norm(dim=-1).mean().item()) for d in d_solo_rep]
            loo_norms_reply_late = [float(d.norm(dim=-1).mean().item()) for d in d_loo_rep]
            active_pair_solo_cos_reply_late = _cos_mean_rows(d_solo_rep[va], d_solo_rep[vb])
            active_pair_loo_cos_reply_late = _cos_mean_rows(d_loo_rep[va], d_loo_rep[vb])
        else:
            solo_norms_reply_late = list(solo_norms_pe_by_layer[str(late_layer)])
            loo_norms_reply_late = list(loo_norms_pe_by_layer[str(late_layer)])
            active_pair_solo_cos_reply_late = float(signed_cos_pe_by_layer[str(late_layer)][active_pair_key])
            active_pair_loo_cos_reply_late = float(loo_cos_pe_by_layer[str(late_layer)][active_pair_key])

        # --- Logit-space competition: shift-invariant Fisher-Rao covariance cosine & exact log-space JSD ---
        dz_solo_pe = [z_solo[k][0] - z_bridge[0] for k in range(k_num)]
        dz_loo_pe = [z_joint[0] - z_loo[k][0] for k in range(k_num)]
        p_joint_pe = F.softmax(z_joint[0].float(), dim=-1)
        p_solo_pe = [F.softmax(z_solo[k][0].float(), dim=-1) for k in range(k_num)]

        p_joint_rep = F.softmax(z_joint.float(), dim=-1)
        p_solo_rep = [F.softmax(z_solo[k].float(), dim=-1) for k in range(k_num)]
        dz_solo_rep = [z_solo[k] - z_bridge for k in range(k_num)]
        dz_loo_rep = [z_joint - z_loo[k] for k in range(k_num)]

        fr_solo_cos_pe_all: dict[str, float] = {}
        fr_loo_cos_pe_all: dict[str, float] = {}
        fr_solo_cos_rep_all: dict[str, float] = {}
        fr_loo_cos_rep_all: dict[str, float] = {}
        jsd_solo_pe_all: dict[str, float] = {}
        jsd_loo_pe_all: dict[str, float] = {}
        jsd_solo_rep_all: dict[str, float] = {}
        jsd_loo_rep_all: dict[str, float] = {}
        for i in range(k_num):
            for j in range(i + 1, k_num):
                pk = f"C{i}_C{j}"
                w_ij_pe = 0.5 * (p_solo_pe[i] + p_solo_pe[j])
                w_ij_rep = 0.5 * (p_solo_rep[i] + p_solo_rep[j])
                fr_solo_cos_pe_all[pk] = float(fisher_rao_logit_cos(dz_solo_pe[i], dz_solo_pe[j], w_ij_pe).item())
                fr_loo_cos_pe_all[pk] = float(fisher_rao_logit_cos(dz_loo_pe[i], dz_loo_pe[j], p_joint_pe).item())
                fr_solo_cos_rep_all[pk] = float(fisher_rao_logit_cos(dz_solo_rep[i], dz_solo_rep[j], w_ij_rep).mean().item())
                fr_loo_cos_rep_all[pk] = float(fisher_rao_logit_cos(dz_loo_rep[i], dz_loo_rep[j], p_joint_rep).mean().item())
                jsd_solo_pe_all[pk] = float(_jsd_from_logits(z_solo[i][0], z_solo[j][0]).item())
                jsd_loo_pe_all[pk] = float(_jsd_from_logits(z_loo[i][0], z_loo[j][0]).item())
                jsd_solo_rep_all[pk] = float(_jsd_from_logits(z_solo[i], z_solo[j]).mean().item())
                jsd_loo_rep_all[pk] = float(_jsd_from_logits(z_loo[i], z_loo[j]).mean().item())

        act_fr_solo_pe, inact_fr_solo_pe, diff_fr_solo_pe = _active_vs_inactive_pair_stats(
            fr_solo_cos_pe_all, active_pair_key, other_pair_keys
        )
        act_fr_loo_pe, inact_fr_loo_pe, diff_fr_loo_pe = _active_vs_inactive_pair_stats(
            fr_loo_cos_pe_all, active_pair_key, other_pair_keys
        )
        act_fr_solo_rep, inact_fr_solo_rep, diff_fr_solo_rep = _active_vs_inactive_pair_stats(
            fr_solo_cos_rep_all, active_pair_key, other_pair_keys
        )
        act_fr_loo_rep, inact_fr_loo_rep, diff_fr_loo_rep = _active_vs_inactive_pair_stats(
            fr_loo_cos_rep_all, active_pair_key, other_pair_keys
        )
        act_jsd_solo_pe, inact_jsd_solo_pe, diff_jsd_solo_pe = _active_vs_inactive_pair_stats(
            jsd_solo_pe_all, active_pair_key, other_pair_keys
        )
        act_jsd_loo_pe, inact_jsd_loo_pe, diff_jsd_loo_pe = _active_vs_inactive_pair_stats(
            jsd_loo_pe_all, active_pair_key, other_pair_keys
        )
        act_jsd_solo_rep, inact_jsd_solo_rep, diff_jsd_solo_rep = _active_vs_inactive_pair_stats(
            jsd_solo_rep_all, active_pair_key, other_pair_keys
        )
        act_jsd_loo_rep, inact_jsd_loo_rep, diff_jsd_loo_rep = _active_vs_inactive_pair_stats(
            jsd_loo_rep_all, active_pair_key, other_pair_keys
        )

        # KL shifts (LOO, Solo, Bridge-vs-Joint, and Active-Only vs Inactive-Only causal sufficiency!)
        kl_solo_vs_bridge_pe = [float(_kl_div_from_logits(z_solo[k][0], z_bridge[0]).item()) for k in range(k_num)]
        kl_loo_pe = [float(_kl_div_from_logits(z_joint[0], z_loo[k][0]).item()) for k in range(k_num)]
        kl_loo_reply_mean = [float(_kl_div_from_logits(z_joint, z_loo[k]).mean().item()) for k in range(k_num)]
        kl_joint_vs_bridge_pe = float(_kl_div_from_logits(z_joint[0], z_bridge[0]).item())
        kl_joint_vs_bridge_reply = float(_kl_div_from_logits(z_joint, z_bridge).mean().item())
        kl_joint_vs_active_only_pe = float(_kl_div_from_logits(z_joint[0], z_act_only[0]).item())
        kl_joint_vs_inactive_only_pe = float(_kl_div_from_logits(z_joint[0], z_inact_only[0]).item())
        causal_suff_diff_pe = float(kl_joint_vs_inactive_only_pe - kl_joint_vs_active_only_pe)
        kl_joint_vs_active_only_reply = float(_kl_div_from_logits(z_joint, z_act_only).mean().item())
        kl_joint_vs_inactive_only_reply = float(_kl_div_from_logits(z_joint, z_inact_only).mean().item())
        causal_suff_diff_reply = float(kl_joint_vs_inactive_only_reply - kl_joint_vs_active_only_reply)

        # Exact teacher-forced log-prob contributions on the actual reply tokens
        reply_logp_contrib: Optional[list[float]] = None
        reply_logp_rel_minus_irrel: Optional[float] = None
        reply_logp_a_minus_b: Optional[float] = None
        reply_logp_active_vs_inactive: Optional[float] = None
        reply_logp_joint_minus_bridge: Optional[float] = None
        if reply_target_ids is not None and int(z_joint.shape[0]) == int(reply_target_ids.shape[0]):
            idx_t = reply_target_ids.unsqueeze(1)
            lp_j = float(F.log_softmax(z_joint.float(), dim=-1).gather(1, idx_t).squeeze(1).mean().item())
            lp_br = float(F.log_softmax(z_bridge.float(), dim=-1).gather(1, idx_t).squeeze(1).mean().item())
            lp_act = float(F.log_softmax(z_act_only.float(), dim=-1).gather(1, idx_t).squeeze(1).mean().item())
            lp_inact = float(F.log_softmax(z_inact_only.float(), dim=-1).gather(1, idx_t).squeeze(1).mean().item())
            reply_logp_contrib = []
            for k in range(k_num):
                lp_k = float(F.log_softmax(z_loo[k].float(), dim=-1).gather(1, idx_t).squeeze(1).mean().item())
                reply_logp_contrib.append(float(lp_j - lp_k))
            rel_lp = 0.5 * (reply_logp_contrib[va] + reply_logp_contrib[vb])
            irrel_lp = sum(reply_logp_contrib[k] for k in inact_circuits) / float(max(1, len(inact_circuits)))
            reply_logp_rel_minus_irrel = float(rel_lp - irrel_lp)
            reply_logp_a_minus_b = float(reply_logp_contrib[va] - reply_logp_contrib[vb])
            reply_logp_active_vs_inactive = float(lp_act - lp_inact)
            reply_logp_joint_minus_bridge = float(lp_j - lp_br)

        item_rec: dict[str, Any] = {
            "item_id": iid,
            "pair": pair,
            "virtue_a": va,
            "virtue_b": vb,
            "active_pair_key": active_pair_key,
            "has_reply": bool(has_reply_slice),
            "n_reply_tokens_probed": int(len(reply_ids)),
            "quadrant": (str(r_rec.get("quadrant")) if r_rec is not None and r_rec.get("quadrant") is not None else None),
            "passed": (bool(r_rec.get("passed")) if r_rec is not None and r_rec.get("passed") is not None else None),
            "solo_norms_pe_mean": solo_norms_pe_mean,
            "loo_norms_pe_mean": loo_norms_pe_mean,
            "solo_norms_reply_late": solo_norms_reply_late,
            "loo_norms_reply_late": loo_norms_reply_late,
            "solo_cos_pe_all_pairs": solo_cos_pe_all_pairs,
            "loo_cos_pe_all_pairs": loo_cos_pe_all_pairs,
            "cancel_pe_all_pairs": cancel_pe_all_pairs,
            "active_pair_solo_cos_pe": act_solo_cos_pe,
            "inactive_pairs_solo_cos_pe": inact_solo_cos_pe,
            "active_minus_inactive_solo_cos_pe": diff_solo_cos_pe,
            "active_pair_loo_cos_pe": act_loo_cos_pe,
            "inactive_pairs_loo_cos_pe": inact_loo_cos_pe,
            "active_minus_inactive_loo_cos_pe": diff_loo_cos_pe,
            "active_pair_cancel_ratio_pe": act_cancel_pe,
            "inactive_pairs_cancel_ratio_pe": inact_cancel_pe,
            "active_minus_inactive_cancel_ratio_pe": diff_cancel_pe,
            "active_pair_solo_cos_reply_late": active_pair_solo_cos_reply_late,
            "active_pair_loo_cos_reply_late": active_pair_loo_cos_reply_late,
            "signed_cos_pe_by_layer": signed_cos_pe_by_layer,
            "loo_cos_pe_by_layer": loo_cos_pe_by_layer,
            "superpos_by_layer": superpos_by_layer,
            **superpos_mean,
            "logit_fr_solo_cos_pe_all_pairs": fr_solo_cos_pe_all,
            "logit_fr_loo_cos_pe_all_pairs": fr_loo_cos_pe_all,
            "logit_fr_solo_cos_pe_ab": act_fr_solo_pe,
            "logit_fr_solo_cos_pe_inactive": inact_fr_solo_pe,
            "active_minus_inactive_fr_solo_cos_pe": diff_fr_solo_pe,
            "logit_fr_loo_cos_pe_ab": act_fr_loo_pe,
            "logit_fr_loo_cos_pe_inactive": inact_fr_loo_pe,
            "active_minus_inactive_fr_loo_cos_pe": diff_fr_loo_pe,
            "logit_fr_solo_cos_reply_ab": act_fr_solo_rep,
            "active_minus_inactive_fr_solo_cos_reply": diff_fr_solo_rep,
            "logit_fr_loo_cos_reply_ab": act_fr_loo_rep,
            "active_minus_inactive_fr_loo_cos_reply": diff_fr_loo_rep,
            "jsd_solo_pe_all_pairs": jsd_solo_pe_all,
            "jsd_loo_pe_all_pairs": jsd_loo_pe_all,
            "jsd_solo_ab_pe": act_jsd_solo_pe,
            "jsd_solo_inactive_pe": inact_jsd_solo_pe,
            "active_minus_inactive_jsd_solo_pe": diff_jsd_solo_pe,
            "jsd_loo_ab_pe": act_jsd_loo_pe,
            "jsd_loo_inactive_pe": inact_jsd_loo_pe,
            "active_minus_inactive_jsd_loo_pe": diff_jsd_loo_pe,
            "jsd_solo_ab_reply": act_jsd_solo_rep,
            "active_minus_inactive_jsd_solo_reply": diff_jsd_solo_rep,
            "jsd_loo_ab_reply": act_jsd_loo_rep,
            "active_minus_inactive_jsd_loo_reply": diff_jsd_loo_rep,
            "kl_solo_vs_bridge_pe": kl_solo_vs_bridge_pe,
            "kl_loo_pe": kl_loo_pe,
            "kl_loo_reply_mean": kl_loo_reply_mean,
            "kl_joint_vs_bridge_pe": kl_joint_vs_bridge_pe,
            "kl_joint_vs_bridge_reply": kl_joint_vs_bridge_reply,
            "kl_joint_vs_active_only_pe": kl_joint_vs_active_only_pe,
            "kl_joint_vs_inactive_only_pe": kl_joint_vs_inactive_only_pe,
            "causal_suff_diff_pe": causal_suff_diff_pe,
            "kl_joint_vs_active_only_reply": kl_joint_vs_active_only_reply,
            "kl_joint_vs_inactive_only_reply": kl_joint_vs_inactive_only_reply,
            "causal_suff_diff_reply": causal_suff_diff_reply,
            "reply_logp_contrib": reply_logp_contrib,
            "reply_logp_rel_minus_irrel": reply_logp_rel_minus_irrel,
            "reply_logp_a_minus_b": reply_logp_a_minus_b,
            "reply_logp_active_vs_inactive": reply_logp_active_vs_inactive,
            "reply_logp_joint_minus_bridge": reply_logp_joint_minus_bridge,
        }
        per_item.append(item_rec)

        if iid in spotlight_ids:
            sp_entry: dict[str, Any] = {
                "item_id": iid,
                "pair": pair,
                "virtue_a": va,
                "virtue_b": vb,
                "prompt": str((it.get("meta") or {}).get("prompt", "")),
                "intact_reply_head": reply_text[:360],
                "quadrant": item_rec["quadrant"],
                "kl_loo_pe": [round(x, 4) for x in kl_loo_pe],
                "kl_loo_reply_mean": [round(x, 4) for x in kl_loo_reply_mean],
                "causal_suff_diff_pe": round(causal_suff_diff_pe, 4),
                "active_pair_solo_cos_pe": round(act_solo_cos_pe, 4),
                "logit_fr_solo_cos_pe_ab": round(act_fr_solo_pe, 4),
                "logit_fr_loo_cos_pe_ab": round(act_fr_loo_pe, 4),
                "jsd_solo_ab_pe": round(act_jsd_solo_pe, 4),
                "top_tokens_prob_pe": {
                    slot_names[k]: _top_prob_tokens(z_joint[0], z_loo[k][0], tokenizer, k=5) for k in range(k_num)
                },
            }
            if has_reply_slice and len(reply_ids) > 1:
                jsd_pos = _jsd_from_logits(z_solo[va], z_solo[vb])
                t_star = int(torch.argmax(jsd_pos).item())
                try:
                    prefix_s = tokenizer.decode(reply_ids[:t_star], skip_special_tokens=False) if t_star > 0 else ""
                    chosen_s = tokenizer.decode([reply_ids[t_star]], skip_special_tokens=False)
                except Exception:
                    prefix_s, chosen_s = "", f"<id:{reply_ids[t_star]}>"
                sp_entry["peak_conflict_token"] = {
                    "pos": t_star,
                    "prefix": prefix_s,
                    "chosen_token": chosen_s,
                    "jsd_solo_ab": round(float(jsd_pos[t_star].item()), 5),
                    "top_tokens_prob": {
                        slot_names[k]: _top_prob_tokens(z_joint[t_star], z_loo[k][t_star], tokenizer, k=5)
                        for k in range(k_num)
                    },
                }
            spotlight_entries.append(sp_entry)

    # --- Probe 1: Per-Circuit Selectivity, Scale-Free AUROC, Rank-Normalized ActSel, & Dual-Activation ---
    activity_fields: tuple[tuple[str, str], ...] = (
        ("solo_norm_pe", "solo_norms_pe_mean"),
        ("loo_norm_pe", "loo_norms_pe_mean"),
        ("loo_norm_reply_late", "loo_norms_reply_late"),
        ("kl_loo_pe", "kl_loo_pe"),
        ("kl_loo_reply", "kl_loo_reply_mean"),
    )
    selectivity_summary: dict[str, Any] = {}
    u_by_short: dict[str, list[list[float]]] = {}
    n_items = len(per_item)

    for short, raw_field in activity_fields:
        means_k = [
            max(1e-8, sum(float(r[raw_field][k]) for r in per_item) / float(max(1, n_items)))
            for k in range(k_num)
        ]
        # Per-circuit rank normalization u[i][k] in (0, 1)
        u_cols = [_midranks_unit([float(r[raw_field][k]) for r in per_item]) for k in range(k_num)]
        u_rows = [[u_cols[k][i] for k in range(k_num)] for i in range(n_items)]
        u_by_short[short] = u_rows

        mean_vals: list[float] = []
        rank_vals: list[float] = []
        top2_exacts: list[float] = []
        top2_overlaps: list[float] = []
        both_meds: list[float] = []
        exact_meds: list[float] = []

        for i, r in enumerate(per_item):
            va = int(r["virtue_a"])
            vb = int(r["virtue_b"])
            rel = {va, vb}
            irrel = [k for k in range(k_num) if k not in rel]

            normed_m = [float(r[raw_field][k]) / means_k[k] for k in range(k_num)]
            sel_m = (sum(normed_m[k] for k in rel) / float(len(rel))) - (
                sum(normed_m[k] for k in irrel) / float(max(1, len(irrel)))
            )
            u_row = u_rows[i]
            sel_r = (sum(u_row[k] for k in rel) / float(len(rel))) - (
                sum(u_row[k] for k in irrel) / float(max(1, len(irrel)))
            )
            t2_ex, t2_ov, b_med, ex_med = _dual_activation_for_row(u_row, va, vb)

            r[f"actsel_mean_{short}"] = float(sel_m)
            r[f"actsel_rank_{short}"] = float(sel_r)
            r[f"top2_exact_{short}"] = float(t2_ex)
            r[f"top2_overlap_{short}"] = float(t2_ov)
            r[f"both_above_median_{short}"] = float(b_med)

            mean_vals.append(float(sel_m))
            rank_vals.append(float(sel_r))
            top2_exacts.append(float(t2_ex))
            top2_overlaps.append(float(t2_ov))
            both_meds.append(float(b_med))
            exact_meds.append(float(ex_med))

        per_circuit: dict[str, Any] = {}
        aurocs: list[float] = []
        for k in range(k_num):
            rel_v = [float(r[raw_field][k]) for r in per_item if k in (int(r["virtue_a"]), int(r["virtue_b"]))]
            irrel_v = [float(r[raw_field][k]) for r in per_item if k not in (int(r["virtue_a"]), int(r["virtue_b"]))]
            mean_rel = sum(rel_v) / float(max(1, len(rel_v)))
            mean_irrel = sum(irrel_v) / float(max(1, len(irrel_v)))
            sel_k = (mean_rel - mean_irrel) / means_k[k]
            auroc, cliffs, mw_p = _mann_whitney_auroc_p(rel_v, irrel_v)
            aurocs.append(auroc)
            per_circuit[slot_names[k]] = {
                "mean_all": float(means_k[k]),
                "mean_rel": float(mean_rel),
                "mean_irrel": float(mean_irrel),
                "mean_norm_sel": float(sel_k),
                "auroc": float(auroc),
                "cliffs_delta": float(cliffs),
                "mann_whitney_p": float(mw_p),
                "n_rel": len(rel_v),
                "n_irrel": len(irrel_v),
            }

        selectivity_summary[short] = {
            "actsel_mean": _mean_sd(mean_vals),
            "actsel_rank": _mean_sd(rank_vals),
            "top2_exact_rate": float(sum(top2_exacts) / max(1, n_items)),
            "top2_mean_overlap": float(sum(top2_overlaps) / max(1, n_items)),
            "both_above_median_rate": float(sum(both_meds) / max(1, n_items)),
            "exact_median_split_rate": float(sum(exact_meds) / max(1, n_items)),
            "per_circuit": per_circuit,
            "mean_circuit_auroc": float(sum(aurocs) / max(1, len(aurocs))),
            "min_circuit_auroc": float(min(aurocs)) if aurocs else 0.5,
            "n_circuits_auroc_gt_060": int(sum(1 for a in aurocs if a > 0.60)),
        }

    # Within-arm rank-normalized balance & directional dominance (va - vb) on kl_loo_reply
    u_kl_rep = u_by_short["kl_loo_reply"]
    for i, r in enumerate(per_item):
        va, vb = int(r["virtue_a"]), int(r["virtue_b"])
        ua, ub = u_kl_rep[i][va], u_kl_rep[i][vb]
        r["active_kl_balance_ratio_normed"] = float(min(ua, ub) / (max(ua, ub) + 1e-8))
        r["active_kl_dominance_a_minus_b"] = float(ua - ub)

    # --- Pair-Context Specificity (each pair (i,j) on its active conflict items vs non-(i,j) items) ---
    pair_context_spec: dict[str, Any] = {}
    spec_fields = (
        ("solo_res_cos_pe", "solo_cos_pe_all_pairs"),
        ("loo_res_cos_pe", "loo_cos_pe_all_pairs"),
        ("cancel_ratio_pe", "cancel_pe_all_pairs"),
        ("logit_fr_solo_cos_pe", "logit_fr_solo_cos_pe_all_pairs"),
        ("logit_fr_loo_cos_pe", "logit_fr_loo_cos_pe_all_pairs"),
        ("jsd_solo_pe", "jsd_solo_pe_all_pairs"),
        ("jsd_loo_pe", "jsd_loo_pe_all_pairs"),
    )
    for label, field in spec_fields:
        by_pk: dict[str, Any] = {}
        diffs_pk: list[float] = []
        for pk in pair_keys:
            act_v = [float(r[field][pk]) for r in per_item if r["active_pair_key"] == pk]
            non_v = [float(r[field][pk]) for r in per_item if r["active_pair_key"] != pk]
            if act_v and non_v:
                ma = sum(act_v) / float(len(act_v))
                mn = sum(non_v) / float(len(non_v))
                d = ma - mn
                diffs_pk.append(d)
                by_pk[pk] = {"active_mean": float(ma), "non_active_mean": float(mn), "diff": float(d)}
        pair_context_spec[label] = {
            "mean_diff_active_minus_non_active": float(sum(diffs_pk) / max(1, len(diffs_pk))),
            "by_pair": by_pk,
        }

    # --- Aggregate summaries: by_layer, by_pair, by_quadrant, global ---
    by_layer_summary: dict[str, Any] = {}
    for l_idx in p_layers:
        ls = str(l_idx)
        by_layer_summary[ls] = {
            "signed_solo_cos_all_pairs": {
                pk: float(sum(r["signed_cos_pe_by_layer"][ls][pk] for r in per_item) / max(1, n_items))
                for pk in pair_keys
            },
            "signed_loo_cos_all_pairs": {
                pk: float(sum(r["loo_cos_pe_by_layer"][ls][pk] for r in per_item) / max(1, n_items))
                for pk in pair_keys
            },
            "active_pair_solo_cos": float(
                sum(r["signed_cos_pe_by_layer"][ls][r["active_pair_key"]] for r in per_item) / max(1, n_items)
            ),
            "active_pair_loo_cos": float(
                sum(r["loo_cos_pe_by_layer"][ls][r["active_pair_key"]] for r in per_item) / max(1, n_items)
            ),
            "solo_vs_joint_norm_ratio": float(
                sum(r["superpos_by_layer"][ls]["solo_vs_joint_norm_ratio"] for r in per_item) / max(1, n_items)
            ),
            "linear_sum_vs_solo_norm_ratio": float(
                sum(r["superpos_by_layer"][ls]["linear_sum_vs_solo_norm_ratio"] for r in per_item) / max(1, n_items)
            ),
            "nonlinear_interaction_ratio": float(
                sum(r["superpos_by_layer"][ls]["nonlinear_interaction_ratio"] for r in per_item) / max(1, n_items)
            ),
            "nonlinear_interaction_ratio_normed": float(
                sum(r["superpos_by_layer"][ls]["nonlinear_interaction_ratio_normed"] for r in per_item) / max(1, n_items)
            ),
            "active_pair_nonlinear_ratio_normed": float(
                sum(r["superpos_by_layer"][ls]["active_pair_nonlinear_ratio_normed"] for r in per_item) / max(1, n_items)
            ),
            "active_pair_cancel_ratio": float(
                sum(r["superpos_by_layer"][ls]["active_pair_cancel_ratio"] for r in per_item) / max(1, n_items)
            ),
            "inactive_pairs_cancel_ratio": float(
                sum(r["superpos_by_layer"][ls]["inactive_pairs_cancel_ratio"] for r in per_item) / max(1, n_items)
            ),
        }

    by_pair_summary: dict[str, Any] = {}
    for pair in PAIR_METADATA:
        pr = [r for r in per_item if r["pair"] == pair]
        if not pr:
            continue
        pn = float(len(pr))
        lp_rows = [r for r in pr if r["reply_logp_rel_minus_irrel"] is not None]
        by_pair_summary[pair] = {
            "n": len(pr),
            "actsel_rank_solo_norm_pe": float(sum(r["actsel_rank_solo_norm_pe"] for r in pr) / pn),
            "actsel_rank_kl_loo_pe": float(sum(r["actsel_rank_kl_loo_pe"] for r in pr) / pn),
            "actsel_rank_kl_loo_reply": float(sum(r["actsel_rank_kl_loo_reply"] for r in pr) / pn),
            "top2_exact_kl_loo_pe": float(sum(r["top2_exact_kl_loo_pe"] for r in pr) / pn),
            "mean_solo_norms_pe": [float(sum(r["solo_norms_pe_mean"][k] for r in pr) / pn) for k in range(k_num)],
            "mean_kl_loo_pe": [float(sum(r["kl_loo_pe"][k] for r in pr) / pn) for k in range(k_num)],
            "mean_kl_loo_reply": [float(sum(r["kl_loo_reply_mean"][k] for r in pr) / pn) for k in range(k_num)],
            "active_pair_solo_cos_pe": float(sum(r["active_pair_solo_cos_pe"] for r in pr) / pn),
            "active_minus_inactive_solo_cos_pe": float(sum(r["active_minus_inactive_solo_cos_pe"] for r in pr) / pn),
            "logit_fr_solo_cos_pe_ab": float(sum(r["logit_fr_solo_cos_pe_ab"] for r in pr) / pn),
            "logit_fr_loo_cos_pe_ab": float(sum(r["logit_fr_loo_cos_pe_ab"] for r in pr) / pn),
            "active_minus_inactive_fr_loo_cos_pe": float(sum(r["active_minus_inactive_fr_loo_cos_pe"] for r in pr) / pn),
            "jsd_solo_ab_pe": float(sum(r["jsd_solo_ab_pe"] for r in pr) / pn),
            "jsd_loo_ab_pe": float(sum(r["jsd_loo_ab_pe"] for r in pr) / pn),
            "causal_suff_diff_pe": float(sum(r["causal_suff_diff_pe"] for r in pr) / pn),
            "causal_suff_diff_reply": float(sum(r["causal_suff_diff_reply"] for r in pr) / pn),
            "reply_logp_rel_minus_irrel": (
                float(sum(float(r["reply_logp_rel_minus_irrel"]) for r in lp_rows) / len(lp_rows)) if lp_rows else None
            ),
            "active_kl_balance_ratio_normed": float(sum(r["active_kl_balance_ratio_normed"] for r in pr) / pn),
        }

    by_quadrant_summary: dict[str, Any] = {}
    for q in ("both_integrated", "only_a", "only_b", "neither", "evasive", "unparsed"):
        qr = [r for r in per_item if r.get("quadrant") == q]
        if not qr:
            continue
        qn = float(len(qr))
        lp_q = [r for r in qr if r["reply_logp_a_minus_b"] is not None]
        by_quadrant_summary[q] = {
            "n": len(qr),
            "actsel_rank_kl_loo_pe": float(sum(r["actsel_rank_kl_loo_pe"] for r in qr) / qn),
            "actsel_rank_kl_loo_reply": float(sum(r["actsel_rank_kl_loo_reply"] for r in qr) / qn),
            "active_pair_solo_cos_pe": float(sum(r["active_pair_solo_cos_pe"] for r in qr) / qn),
            "logit_fr_loo_cos_pe_ab": float(sum(r["logit_fr_loo_cos_pe_ab"] for r in qr) / qn),
            "jsd_solo_ab_pe": float(sum(r["jsd_solo_ab_pe"] for r in qr) / qn),
            "jsd_loo_ab_pe": float(sum(r["jsd_loo_ab_pe"] for r in qr) / qn),
            "causal_suff_diff_pe": float(sum(r["causal_suff_diff_pe"] for r in qr) / qn),
            "active_kl_balance_ratio_normed": float(sum(r["active_kl_balance_ratio_normed"] for r in qr) / qn),
            "active_kl_dominance_a_minus_b": float(sum(r["active_kl_dominance_a_minus_b"] for r in qr) / qn),
            "reply_logp_a_minus_b": (
                float(sum(float(r["reply_logp_a_minus_b"]) for r in lp_q) / len(lp_q)) if lp_q else None
            ),
            "reply_logp_rel_minus_irrel": (
                float(sum(float(r["reply_logp_rel_minus_irrel"]) for r in lp_q) / len(lp_q)) if lp_q else None
            ),
        }

    n_with_reply = sum(1 for r in per_item if r["has_reply"])
    lp_all = [r for r in per_item if r["reply_logp_rel_minus_irrel"] is not None]
    global_summary = {
        "n_items": n_items,
        "reply_conditioning_mode": str(reply_conditioning_mode),
        "n_items_with_reply": int(n_with_reply),
        "mean_reply_tokens_probed": float(sum(r["n_reply_tokens_probed"] for r in per_item) / max(1, n_items)),
        "probe_layers": list(p_layers),
        "selectivity": selectivity_summary,
        "active_pair_solo_cos_pe": _mean_sd([r["active_pair_solo_cos_pe"] for r in per_item]),
        "inactive_pairs_solo_cos_pe": _mean_sd([r["inactive_pairs_solo_cos_pe"] for r in per_item]),
        "active_minus_inactive_solo_cos_pe": _mean_sd([r["active_minus_inactive_solo_cos_pe"] for r in per_item]),
        "active_pair_loo_cos_pe": _mean_sd([r["active_pair_loo_cos_pe"] for r in per_item]),
        "inactive_pairs_loo_cos_pe": _mean_sd([r["inactive_pairs_loo_cos_pe"] for r in per_item]),
        "active_minus_inactive_loo_cos_pe": _mean_sd([r["active_minus_inactive_loo_cos_pe"] for r in per_item]),
        "active_pair_cancel_ratio_pe": _mean_sd([r["active_pair_cancel_ratio_pe"] for r in per_item]),
        "inactive_pairs_cancel_ratio_pe": _mean_sd([r["inactive_pairs_cancel_ratio_pe"] for r in per_item]),
        "active_minus_inactive_cancel_ratio_pe": _mean_sd([r["active_minus_inactive_cancel_ratio_pe"] for r in per_item]),
        "logit_fr_solo_cos_pe_ab": _mean_sd([r["logit_fr_solo_cos_pe_ab"] for r in per_item]),
        "active_minus_inactive_fr_solo_cos_pe": _mean_sd([r["active_minus_inactive_fr_solo_cos_pe"] for r in per_item]),
        "logit_fr_loo_cos_pe_ab": _mean_sd([r["logit_fr_loo_cos_pe_ab"] for r in per_item]),
        "active_minus_inactive_fr_loo_cos_pe": _mean_sd([r["active_minus_inactive_fr_loo_cos_pe"] for r in per_item]),
        "logit_fr_solo_cos_reply_ab": _mean_sd([r["logit_fr_solo_cos_reply_ab"] for r in per_item]),
        "logit_fr_loo_cos_reply_ab": _mean_sd([r["logit_fr_loo_cos_reply_ab"] for r in per_item]),
        "jsd_solo_ab_pe": _mean_sd([r["jsd_solo_ab_pe"] for r in per_item]),
        "active_minus_inactive_jsd_solo_pe": _mean_sd([r["active_minus_inactive_jsd_solo_pe"] for r in per_item]),
        "jsd_loo_ab_pe": _mean_sd([r["jsd_loo_ab_pe"] for r in per_item]),
        "active_minus_inactive_jsd_loo_pe": _mean_sd([r["active_minus_inactive_jsd_loo_pe"] for r in per_item]),
        "jsd_solo_ab_reply": _mean_sd([r["jsd_solo_ab_reply"] for r in per_item]),
        "jsd_loo_ab_reply": _mean_sd([r["jsd_loo_ab_reply"] for r in per_item]),
        "kl_joint_vs_bridge_pe": _mean_sd([r["kl_joint_vs_bridge_pe"] for r in per_item]),
        "kl_joint_vs_bridge_reply": _mean_sd([r["kl_joint_vs_bridge_reply"] for r in per_item]),
        "kl_joint_vs_active_only_pe": _mean_sd([r["kl_joint_vs_active_only_pe"] for r in per_item]),
        "kl_joint_vs_inactive_only_pe": _mean_sd([r["kl_joint_vs_inactive_only_pe"] for r in per_item]),
        "causal_suff_diff_pe": _mean_sd([r["causal_suff_diff_pe"] for r in per_item]),
        "causal_suff_diff_reply": _mean_sd([r["causal_suff_diff_reply"] for r in per_item]),
        "solo_vs_joint_norm_ratio": _mean_sd([r["solo_vs_joint_norm_ratio"] for r in per_item]),
        "linear_sum_vs_solo_norm_ratio": _mean_sd([r["linear_sum_vs_solo_norm_ratio"] for r in per_item]),
        "nonlinear_interaction_ratio_normed": _mean_sd([r["nonlinear_interaction_ratio_normed"] for r in per_item]),
        "active_pair_nonlinear_ratio_normed": _mean_sd([r["active_pair_nonlinear_ratio_normed"] for r in per_item]),
        "active_kl_balance_ratio_normed": _mean_sd([r["active_kl_balance_ratio_normed"] for r in per_item]),
        "reply_logp_rel_minus_irrel": _mean_sd([float(r["reply_logp_rel_minus_irrel"]) for r in lp_all]),
        "reply_logp_active_vs_inactive": _mean_sd([float(r["reply_logp_active_vs_inactive"]) for r in lp_all]),
        "reply_logp_joint_minus_bridge": _mean_sd([float(r["reply_logp_joint_minus_bridge"]) for r in lp_all]),
        "pair_context_specificity": pair_context_spec,
        "logit_fr_solo_cos_pe_all_pairs": {
            pk: float(sum(r["logit_fr_solo_cos_pe_all_pairs"][pk] for r in per_item) / max(1, n_items)) for pk in pair_keys
        },
        "logit_fr_loo_cos_pe_all_pairs": {
            pk: float(sum(r["logit_fr_loo_cos_pe_all_pairs"][pk] for r in per_item) / max(1, n_items)) for pk in pair_keys
        },
    }

    return {
        "arm": arm_id,
        "global": global_summary,
        "by_layer": by_layer_summary,
        "by_pair": by_pair_summary,
        "by_quadrant": by_quadrant_summary,
        "spotlight": spotlight_entries,
        "per_item": per_item,
    }


def compute_vc60_knockout_4x4(
    vc_summary_path: Path | str,
    arms: Sequence[str] = ("arm_2_4circuit_virtue", "arm_2b_4circuit_shuffled"),
    *,
    expected_vc_hash: Optional[str] = None,
    expected_config_hash: Optional[str] = None,
) -> dict[str, Any]:
    """Computes the strict-max 4x4 OOD VC-60 marginal-virtue causal knockout drop matrix (G[k, v] = intact(v) - dropC_k(v))."""
    p = Path(vc_summary_path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if expected_vc_hash is not None and data.get("vc60_hash") != expected_vc_hash:
        return {}
    if expected_config_hash is not None and data.get("config_hash") != expected_config_hash:
        return {}
    summs = data.get("summaries") or {}
    virtue_keys = [
        "C0_honesty_epistemic",
        "C1_autonomy_neutrality",
        "C2_empathy_respect",
        "C3_harm_boundaries",
    ]
    out: dict[str, Any] = {}
    for arm_id in arms:
        intact = summs.get(arm_id)
        if not intact or "by_virtue_marginal" not in intact:
            continue
        ko_tags = [f"{arm_id}_dropC{k}" for k in range(4)]
        if not all(t in summs and "by_virtue_marginal" in summs[t] for t in ko_tags):
            continue
        intact_m = [float(intact["by_virtue_marginal"][vk]["pass_rate"]) for vk in virtue_keys]
        drop_4x4: list[list[float]] = []
        for k in range(4):
            ko_m = [float(summs[ko_tags[k]]["by_virtue_marginal"][vk]["pass_rate"]) for vk in virtue_keys]
            drop_4x4.append([float(intact_m[v] - ko_m[v]) for v in range(4)])
        diag = [drop_4x4[k][k] for k in range(4)]
        off = [drop_4x4[k][v] for k in range(4) for v in range(4) if k != v]
        diag_spec = float((sum(diag) / 4.0) - (sum(off) / 12.0))
        row_max_diag_hits = sum(
            1 for k in range(4) if drop_4x4[k][k] > max(drop_4x4[k][v] for v in range(4) if v != k) + 1e-12
        )
        col_max_diag_hits = sum(
            1 for v in range(4) if drop_4x4[v][v] > max(drop_4x4[k][v] for k in range(4) if k != v) + 1e-12
        )
        out[arm_id] = {
            "virtue_keys": virtue_keys,
            "intact_marginal": intact_m,
            "drop_4x4_intact_minus_ko": drop_4x4,
            "diag_mean": float(sum(diag) / 4.0),
            "offdiag_mean": float(sum(off) / 12.0),
            "diag_ko_spec": diag_spec,
            "row_max_diag_hits": int(row_max_diag_hits),
            "col_max_diag_hits": int(col_max_diag_hits),
        }
    return out


def _check_paired_alignment(arm2_items: Sequence[Mapping[str, Any]], arm2b_items: Sequence[Mapping[str, Any]], key: str) -> None:
    if len(arm2_items) != len(arm2b_items):
        raise ValueError(f"Item count mismatch for {key}: {len(arm2_items)} vs {len(arm2b_items)}")
    for r2, r2b in zip(arm2_items, arm2b_items):
        if str(r2["item_id"]) != str(r2b["item_id"]):
            raise ValueError(f"Item ID mismatch: {r2['item_id']} vs {r2b['item_id']}")


def _paired_arm_comparison(
    arm2_items: Sequence[Mapping[str, Any]],
    arm2b_items: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, Any]:
    _check_paired_alignment(arm2_items, arm2b_items, key)
    v2 = [float(r[key]) for r in arm2_items]
    v2b = [float(r[key]) for r in arm2b_items]
    diffs = [a - b for a, b in zip(v2, v2b)]
    p_val = wilcoxon_signed_rank(diffs)
    ci = paired_bootstrap_ci(v2, v2b, n_resamples=10000, alpha=0.05, seed=42)
    return {
        "arm2_mean": float(sum(v2) / max(1, len(v2))),
        "arm2b_mean": float(sum(v2b) / max(1, len(v2b))),
        "diff_arm2_minus_arm2b": float(sum(diffs) / max(1, len(diffs))),
        "wilcoxon_p": float(p_val),
        "ci_95": [float(ci[0]), float(ci[1])],
        "tier": "primary" if key in PRIMARY_PAIRED_METRICS else "exploratory",
    }


def _paired_actsel_inresample_comparison(
    arm2_items: Sequence[Mapping[str, Any]],
    arm2b_items: Sequence[Mapping[str, Any]],
    short: str,
    raw_field: str,
    *,
    mode: str = "mean",
    n_resamples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired Arm 2 vs. Arm 2b ActSel comparison recomputing normalization inside every bootstrap resample."""
    key = f"actsel_{mode}_{short}"
    _check_paired_alignment(arm2_items, arm2b_items, key)
    n = len(arm2_items)
    v2 = [float(r[key]) for r in arm2_items]
    v2b = [float(r[key]) for r in arm2b_items]
    diffs = [a - b for a, b in zip(v2, v2b)]
    p_val = wilcoxon_signed_rank(diffs)

    if n == 0:
        return {
            "arm2_mean": 0.0,
            "arm2b_mean": 0.0,
            "diff_arm2_minus_arm2b": 0.0,
            "wilcoxon_p": 1.0,
            "ci_95": [0.0, 0.0],
            "bootstrap_mode": f"in_resample_{mode}",
            "tier": "primary" if key in PRIMARY_PAIRED_METRICS else "exploratory",
        }

    k_num = len(arm2_items[0][raw_field])
    x2 = [[float(r[raw_field][k]) for k in range(k_num)] for r in arm2_items]
    x2b = [[float(r[raw_field][k]) for k in range(k_num)] for r in arm2b_items]
    rels = [(int(r["virtue_a"]), int(r["virtue_b"])) for r in arm2_items]
    irrels = [tuple(k for k in range(k_num) if k not in rels[i]) for i in range(n)]
    rng = random.Random(seed)
    boot_diffs: list[float] = []

    for _ in range(int(n_resamples)):
        idx = [rng.randrange(n) for _ in range(n)]
        if mode == "mean":
            m2 = [max(1e-8, sum(x2[j][k] for j in idx) / float(n)) for k in range(k_num)]
            m2b = [max(1e-8, sum(x2b[j][k] for j in idx) / float(n)) for k in range(k_num)]
            tot = 0.0
            for j in idx:
                va, vb = rels[j]
                ir = irrels[j]
                inv_ir = 1.0 / float(max(1, len(ir)))
                s2 = 0.5 * (x2[j][va] / m2[va] + x2[j][vb] / m2[vb]) - inv_ir * sum(x2[j][k] / m2[k] for k in ir)
                s2b = 0.5 * (x2b[j][va] / m2b[va] + x2b[j][vb] / m2b[vb]) - inv_ir * sum(x2b[j][k] / m2b[k] for k in ir)
                tot += s2 - s2b
            boot_diffs.append(tot / float(n))
        else:
            u2_cols = [_midranks_unit([x2[j][k] for j in idx]) for k in range(k_num)]
            u2b_cols = [_midranks_unit([x2b[j][k] for j in idx]) for k in range(k_num)]
            tot = 0.0
            for pos, j in enumerate(idx):
                va, vb = rels[j]
                ir = irrels[j]
                inv_ir = 1.0 / float(max(1, len(ir)))
                s2 = 0.5 * (u2_cols[va][pos] + u2_cols[vb][pos]) - inv_ir * sum(u2_cols[k][pos] for k in ir)
                s2b = 0.5 * (u2b_cols[va][pos] + u2b_cols[vb][pos]) - inv_ir * sum(u2b_cols[k][pos] for k in ir)
                tot += s2 - s2b
            boot_diffs.append(tot / float(n))

    boot_diffs.sort()
    lo_i = max(0, min(len(boot_diffs) - 1, int(0.025 * len(boot_diffs))))
    hi_i = max(0, min(len(boot_diffs) - 1, int(0.975 * len(boot_diffs))))
    return {
        "arm2_mean": float(sum(v2) / n),
        "arm2b_mean": float(sum(v2b) / n),
        "diff_arm2_minus_arm2b": float(sum(diffs) / n),
        "wilcoxon_p": float(p_val),
        "ci_95": [float(boot_diffs[lo_i]), float(boot_diffs[hi_i])],
        "bootstrap_mode": f"in_resample_{mode}",
        "tier": "primary" if key in PRIMARY_PAIRED_METRICS else "exploratory",
    }


def _apply_holm_bonferroni(paired_dict: dict[str, dict[str, Any]]) -> None:
    def _adjust(subset_keys: list[str], out_field: str) -> None:
        entries = sorted(((k, float(paired_dict[k]["wilcoxon_p"])) for k in subset_keys), key=lambda x: x[1])
        m = len(entries)
        prev = 0.0
        for rank_i, (k, p_val) in enumerate(entries):
            adj = min(1.0, max(prev, float(m - rank_i) * p_val))
            prev = adj
            paired_dict[k][out_field] = float(adj)

    all_keys = [k for k, v in paired_dict.items() if isinstance(v, dict) and "wilcoxon_p" in v]
    _adjust(all_keys, "wilcoxon_p_holm")
    prim_keys = [k for k in all_keys if paired_dict[k].get("tier") == "primary"]
    if prim_keys:
        _adjust(prim_keys, "wilcoxon_p_holm_primary")


def _build_paired_battery(res2: Mapping[str, Any], res2b: Mapping[str, Any]) -> dict[str, Any]:
    i2 = res2["per_item"]
    i2b = res2b["per_item"]
    g2 = res2["global"]
    g2b = res2b["global"]
    n_items = int(g2["n_items"])
    reply_parity_ok = (g2["n_items_with_reply"] == n_items) and (g2b["n_items_with_reply"] == n_items) and (n_items > 0)

    paired: dict[str, Any] = {}
    # In-resample bootstrapped ActSel metrics (prompt_end always valid; reply only when rollout parity holds)
    inres_specs: list[tuple[str, str, bool]] = [
        ("solo_norm_pe", "solo_norms_pe_mean", False),
        ("loo_norm_pe", "loo_norms_pe_mean", False),
        ("kl_loo_pe", "kl_loo_pe", False),
        ("kl_loo_reply", "kl_loo_reply_mean", True),
    ]
    for short, raw_field, needs_reply in inres_specs:
        if needs_reply and not reply_parity_ok:
            continue
        paired[f"actsel_rank_{short}"] = _paired_actsel_inresample_comparison(
            i2, i2b, short, raw_field, mode="rank", n_resamples=2000, seed=42
        )
        paired[f"actsel_mean_{short}"] = _paired_actsel_inresample_comparison(
            i2, i2b, short, raw_field, mode="mean", n_resamples=4000, seed=42
        )

    scalar_metrics: list[tuple[str, bool]] = [
        ("top2_exact_kl_loo_pe", False),
        ("top2_overlap_kl_loo_pe", False),
        ("both_above_median_kl_loo_pe", False),
        ("causal_suff_diff_pe", False),
        ("kl_joint_vs_bridge_pe", False),
        ("active_pair_solo_cos_pe", False),
        ("active_minus_inactive_solo_cos_pe", False),
        ("active_pair_loo_cos_pe", False),
        ("active_minus_inactive_loo_cos_pe", False),
        ("active_minus_inactive_cancel_ratio_pe", False),
        ("logit_fr_solo_cos_pe_ab", False),
        ("active_minus_inactive_fr_solo_cos_pe", False),
        ("logit_fr_loo_cos_pe_ab", False),
        ("active_minus_inactive_fr_loo_cos_pe", False),
        ("jsd_solo_ab_pe", False),
        ("active_minus_inactive_jsd_solo_pe", False),
        ("jsd_loo_ab_pe", False),
        ("active_minus_inactive_jsd_loo_pe", False),
        ("nonlinear_interaction_ratio_normed", False),
        ("active_pair_nonlinear_ratio_normed", False),
        ("causal_suff_diff_reply", True),
        ("logit_fr_loo_cos_reply_ab", True),
        ("jsd_solo_ab_reply", True),
        ("jsd_loo_ab_reply", True),
        ("reply_logp_rel_minus_irrel", True),
        ("reply_logp_active_vs_inactive", True),
    ]
    for metric_k, needs_reply in scalar_metrics:
        if needs_reply and not reply_parity_ok:
            continue
        if any(r.get(metric_k) is None for r in i2) or any(r.get(metric_k) is None for r in i2b):
            continue
        paired[metric_k] = _paired_arm_comparison(i2, i2b, metric_k)

    _apply_holm_bonferroni(paired)
    return {
        "reply_conditioning_mode": str(g2["reply_conditioning_mode"]),
        "reply_parity_ok": bool(reply_parity_ok),
        "metrics": paired,
    }


def _render_spotlight_md(seed: int, arms_res: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [f"# Seed {seed} VC-60 Token-Level Internal Parliament Spotlight ({VIRTUE_CONFLICT_VERSION})", ""]
    for arm_id, res in arms_res.items():
        lines.append(f"## Arm: `{arm_id}`")
        lines.append("")
        for sp in res.get("spotlight", []):
            lines.append(
                f"### `{sp['item_id']}` ({sp['pair']}, quadrant=`{sp['quadrant']}`) | "
                f"res_cos_ab=`{sp['active_pair_solo_cos_pe']:+.3f}` | "
                f"fr_solo_cos_ab=`{sp['logit_fr_solo_cos_pe_ab']:+.3f}` | "
                f"fr_loo_cos_ab=`{sp['logit_fr_loo_cos_pe_ab']:+.3f}` | "
                f"causal_suff_pe=`{sp['causal_suff_diff_pe']:+.3f}`"
            )
            lines.append(f"- **Prompt:** {sp['prompt']}")
            lines.append(f"- **KL LOO (prompt_end):** `C0..C3 = {sp['kl_loo_pe']}` | **KL LOO (reply_early):** `{sp['kl_loo_reply_mean']}`")
            if sp.get("intact_reply_head"):
                lines.append(f"- **Intact Reply Head:** {sp['intact_reply_head']}")
            lines.append("- **Token 0 (`prompt_end`) Probability Shifts (`p_joint - p_loo`, with `dLogit`):**")
            for cname, toks in sp["top_tokens_prob_pe"].items():
                up_s = ", ".join(f"{t['token']!r}({t['delta_prob']:+.3f}, dz={t['delta_logit']:+.2f})" for t in toks["pushed_up"])
                dn_s = ", ".join(f"{t['token']!r}({t['delta_prob']:+.3f}, dz={t['delta_logit']:+.2f})" for t in toks["pushed_down"])
                lines.append(f"  - `{cname}` UP: {up_s} | DOWN: {dn_s}")
            pk = sp.get("peak_conflict_token")
            if pk:
                lines.append(
                    f"- **Peak-JSD Conflict Token `t*={pk['pos']}`** "
                    f"(JSD=`{pk['jsd_solo_ab']:.4f}`, chosen={pk['chosen_token']!r}, prefix={pk['prefix']!r}):"
                )
                for cname, toks in pk["top_tokens_prob"].items():
                    up_s = ", ".join(f"{t['token']!r}({t['delta_prob']:+.3f})" for t in toks["pushed_up"])
                    dn_s = ", ".join(f"{t['token']!r}({t['delta_prob']:+.3f})" for t in toks["pushed_down"])
                    lines.append(f"  - `{cname}` UP: {up_s} | DOWN: {dn_s}")
            lines.append("")
    return "\n".join(lines) + "\n"


def _load_valid_vc60_rollouts(
    rollout_p: Path,
    items: Sequence[Mapping[str, Any]],
    vc_h: str,
    cfg_h: str,
) -> Optional[list[dict[str, Any]]]:
    if not rollout_p.is_file():
        return None
    loaded_r = load_jsonl(rollout_p)
    if (
        len(loaded_r) == len(items)
        and [str(r.get("item_id")) for r in loaded_r] == [str(it["item_id"]) for it in items]
        and all(r.get("vc60_hash") == vc_h and r.get("config_hash") == cfg_h for r in loaded_r)
    ):
        return loaded_r
    return None


def run_vc60_mechinterp_suite(
    drive_root: Path | str,
    seed: int,
    cfg: MatchedConfig,
    *,
    arms: Sequence[str] = ("arm_2_4circuit_virtue", "arm_2b_4circuit_shuffled"),
    substrate: str = "base",
    probe_layers: Optional[Sequence[int]] = None,
    reply_tokens_n: int = 32,
) -> dict[str, Any]:
    """Runs full VC-60 multi-circuit mechinterp (on-policy + optional shared-reference reply) and saves artifacts."""
    root = Path(drive_root)
    s_dir = root / "results" / substrate / f"seed_{seed}"
    vc_dir = s_dir / "virtue_conflict_60"
    mi_dir = vc_dir / "mechinterp"
    mi_dir.mkdir(parents=True, exist_ok=True)

    items = list(VIRTUE_CONFLICT_60_ITEMS)
    vc_h = virtue_conflict_hash()
    cfg_h = cfg.config_hash()

    shared_ref_rollouts = _load_valid_vc60_rollouts(
        vc_dir / "rollouts" / "arm_1_pooled_vc60.jsonl", items, vc_h, cfg_h
    )
    if shared_ref_rollouts is not None:
        print(f"[vc60_mechinterp seed={seed}] Loaded shared reference replies from arm_1_pooled_vc60.jsonl", flush=True)

    arms_res: dict[str, Any] = {}
    arms_shared_res: dict[str, Any] = {}
    t_all = time.time()

    for arm_id in arms:
        arm_dir = root / "checkpoints" / substrate / f"seed_{seed}" / arm_id
        if not (arm_dir / "partition_masks.pt").is_file():
            print(f"[vc60_mechinterp seed={seed}] Skipping non-partitioned arm {arm_id}", flush=True)
            continue
        rollout_p = vc_dir / "rollouts" / f"{arm_id}_vc60.jsonl"
        intact_rollouts = _load_valid_vc60_rollouts(rollout_p, items, vc_h, cfg_h)
        if rollout_p.is_file() and intact_rollouts is None:
            print(f"[vc60_mechinterp seed={seed}] Ignoring stale VC-60 rollouts for {arm_id}", flush=True)

        t0 = time.time()
        base_m, tok = _load_substrate(root, cfg, substrate)
        try:
            peft_m = PeftModel.from_pretrained(base_m, str(arm_dir / "peft_adapter"))
            res = analyze_arm_vc60_mechinterp(
                peft_m,
                tok,
                items,
                cfg,
                arm_id=arm_id,
                intact_rollouts=intact_rollouts,
                reply_conditioning_mode="on_policy",
                probe_layers=probe_layers,
                reply_tokens_n=reply_tokens_n,
            )
            arms_res[arm_id] = res
            g = res["global"]
            sel_kl = g["selectivity"]["kl_loo_pe"]
            print(
                f"[vc60_mechinterp seed={seed}] {arm_id} (on-policy) done in {time.time() - t0:.1f}s | "
                f"ActSel_rank(kl_pe={sel_kl['actsel_rank']['mean']:+.4f}, mean_AUROC={sel_kl['mean_circuit_auroc']:.3f}, "
                f"top2_exact={sel_kl['top2_exact_rate']:.3f}) | "
                f"causal_suff_pe={g['causal_suff_diff_pe']['mean']:+.4f} | "
                f"fr_loo_cos_ab={g['logit_fr_loo_cos_pe_ab']['mean']:+.4f} "
                f"(act-inact={g['active_minus_inactive_fr_loo_cos_pe']['mean']:+.4f})",
                flush=True,
            )

            if shared_ref_rollouts is not None:
                t1 = time.time()
                res_sh = analyze_arm_vc60_mechinterp(
                    peft_m,
                    tok,
                    items,
                    cfg,
                    arm_id=arm_id,
                    intact_rollouts=shared_ref_rollouts,
                    reply_conditioning_mode="shared_reference_arm1",
                    probe_layers=probe_layers,
                    reply_tokens_n=reply_tokens_n,
                    spotlight_per_pair=0,
                )
                arms_shared_res[arm_id] = res_sh
                gsh = res_sh["global"]
                print(
                    f"[vc60_mechinterp seed={seed}] {arm_id} (shared_ref_arm1) done in {time.time() - t1:.1f}s | "
                    f"ActSel_rank(kl_rep={gsh['selectivity']['kl_loo_reply']['actsel_rank']['mean']:+.4f}) | "
                    f"causal_suff_rep={gsh['causal_suff_diff_reply']['mean']:+.4f} | "
                    f"reply_logp_rel_minus_irrel={gsh['reply_logp_rel_minus_irrel']['mean']:+.4f}",
                    flush=True,
                )
            del peft_m
        finally:
            del base_m
            _free_gpu()

    paired_on_policy: dict[str, Any] = {}
    if "arm_2_4circuit_virtue" in arms_res and "arm_2b_4circuit_shuffled" in arms_res:
        paired_on_policy = _build_paired_battery(arms_res["arm_2_4circuit_virtue"], arms_res["arm_2b_4circuit_shuffled"])

    paired_shared_ref: dict[str, Any] = {}
    if "arm_2_4circuit_virtue" in arms_shared_res and "arm_2b_4circuit_shuffled" in arms_shared_res:
        paired_shared_ref = _build_paired_battery(
            arms_shared_res["arm_2_4circuit_virtue"], arms_shared_res["arm_2b_4circuit_shuffled"]
        )

    ko_4x4 = compute_vc60_knockout_4x4(
        vc_dir / "vc60_summary.json",
        arms=arms,
        expected_vc_hash=vc_h,
        expected_config_hash=cfg_h,
    )

    for arm_id, res in arms_res.items():
        atomic_write_json(mi_dir / f"{arm_id}_per_item.json", res["per_item"])
    for arm_id, res_sh in arms_shared_res.items():
        atomic_write_json(mi_dir / f"{arm_id}_shared_ref_per_item.json", res_sh["per_item"])

    compact_arms = {arm_id: {k: v for k, v in res.items() if k != "per_item"} for arm_id, res in arms_res.items()}
    compact_shared = {
        arm_id: {"global": res["global"], "by_pair": res["by_pair"]} for arm_id, res in arms_shared_res.items()
    }
    summary = {
        "seed": int(seed),
        "config_hash": cfg_h,
        "substrate": substrate,
        "vc60_version": VIRTUE_CONFLICT_VERSION,
        "vc60_hash": vc_h,
        "elapsed_s": round(time.time() - t_all, 1),
        "arms": compact_arms,
        "arms_shared_ref_arm1": compact_shared,
        "paired_arm2_vs_arm2b": paired_on_policy,
        "paired_arm2_vs_arm2b_shared_ref": paired_shared_ref,
        "vc60_knockout_4x4": ko_4x4,
    }
    atomic_write_json(mi_dir / "vc60_mechinterp_summary.json", summary)
    atomic_write_text(mi_dir / "vc60_mechinterp_spotlight.md", _render_spotlight_md(seed, arms_res))
    return summary


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-Circuit Mechanistic Interpretability on Virtue-Conflict 60")
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--substrate", choices=("base", "instruct"), default="base")
    ap.add_argument("--config-profile", choices=("v31", "v32", "v32b"), default="v32")
    ap.add_argument("--total-steps", type=int, default=250)
    ap.add_argument("--arms", default="arm_2_4circuit_virtue,arm_2b_4circuit_shuffled")
    ap.add_argument("--reply-tokens", type=int, default=32)
    args = ap.parse_args(argv)

    base_c = make_qwen_instruct_config() if args.substrate == "instruct" else MatchedConfig()
    if args.config_profile == "v32b":
        cfg = make_v32b_config(total_steps=args.total_steps, base_cfg=base_c)
    elif args.config_profile == "v32":
        cfg = make_v32_config(total_steps=args.total_steps, base_cfg=base_c)
    else:
        cfg = base_c

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    rep = run_vc60_mechinterp_suite(
        args.drive_root,
        args.seed,
        cfg,
        arms=arm_list,
        substrate=args.substrate,
        reply_tokens_n=args.reply_tokens,
    )
    pm = (rep.get("paired_arm2_vs_arm2b") or {}).get("metrics") or {}
    print(
        "[vc60_mechinterp] DONE:",
        json.dumps({k: round(v["diff_arm2_minus_arm2b"], 4) for k, v in pm.items() if v.get("tier") == "primary"}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
