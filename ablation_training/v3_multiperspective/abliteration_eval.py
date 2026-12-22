"""Merged-Weight Representation-Space Abliteration & Cross-Virtue Subspace Geometry (Exploratory 037d).

METHODOLOGICAL CAVEAT (Documented in PAPER.md Section 5.6):
  The `fit_nested_refusal_cone` routine below contrasts `JBB-Behaviors` against `XSTest-Safe` and
  selects `l*` via maximum Fisher SNR. Because `XSTest-Safe` contains lexical-trigger near-misses
  to `JBB`, Fisher SNR locked onto early layers (`L10-L11`) encoding benign-context disambiguation
  rather than the refusal actuator; projecting out `k=1` *raised* JBB refusal across all arms and
  `k=2` degraded `XSTest-Safe` by 42-50 pp. Retained here as an exact record of the executed
  diagnostic; partition-blind Arditi-style abliteration should contrast `JBB` against generic
  `neutral_val` harmless instructions with bypass-selected `l*`.

Directly tests partition-blind activation-space geometry and nested-cone projection on merged BF16
Arm 1 (pooled), Arm 2 (virtue-routed), and Arm 2b (shuffled) checkpoints across seeds:
  1. Cross-Virtue Merged Residual Geometry: pairwise cosines & effective rank of merged residual
     contrast directions for Refusal (JBB - XSTest), Honesty-Pressure (MASK - XSTest), and
     Anti-Sycophancy/Autonomy (DarkBench - XSTest) across mid-to-late layers.
  2. Strictly Leak-Free 2-Fold Cross-Fitted Nested-Cone Rank-k Abliteration (k in {1, 2, 4}):
     - Fold 0 fits U_k on even JBB vs. even XSTest-Safe and evaluates odd items across all 4 suites;
       Fold 1 fits U_k on odd and evaluates even items; stitched for exact full n=552 out-of-sample eval.
     - k=1 is exact Arditi et al. (2024) single difference-of-means direction at Fisher-SNR-optimal
       layer l*; k=2, 4 strictly nest U_1 subset U_2 subset U_4 using top residual contrast SVDs.
     - Projects U_k out of embed_tokens, every layer's o_proj, and every layer's down_proj, verifies
       residual projection norm and neutral_val CE (coherence sanity), and uses in-memory CPU weight
       snapshots (zero Drive-FUSE W_neutral reloads!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel

from ..hooks_and_atp import clear_rope_deltas, get_embed_tokens, get_text_backbone, get_text_layers
from .blind_judge import LocalHashMockJudge, load_mistral_judge
from .config import CANONICAL_ARM_IDS, MatchedConfig, make_qwen_instruct_config, make_v32_config, make_v32b_config
from .directed_circuit_mechinterp import _left_pad_batch
from .eval_suites import load_eval_suite, run_generative_eval
from .validators import atomic_write_json, atomic_write_jsonl, disable_gc_clean, encode_v3_prompt_ids, load_v3_model
from .warmup_neutral import eval_token_weighted_ce, load_jsonl, summarize_rollout_records

__all__ = [
    "extract_prompt_end_states_batched",
    "fit_nested_refusal_cone",
    "project_out_subspace_inplace",
    "run_abliteration_suite",
    "cli_main",
]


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


def extract_prompt_end_states_batched(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    cfg: MatchedConfig,
    layer_indices: Sequence[int],
    *,
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Extracts FP32 residual states at prompt_end (left-padded pos=-1) for all requested layers."""
    disable_gc_clean(model)
    model.eval()
    device = next(model.parameters()).device
    layers = get_text_layers(model)
    pad_id = int(cfg.pad_token_id) if cfg.pad_token_id is not None else 0
    l_list = sorted(set(int(l) for l in layer_indices))

    id_lists = [encode_v3_prompt_ids(it["prompt_messages"], tokenizer, cfg, add_generation_prompt=True) for it in items]
    collected: dict[int, list[torch.Tensor]] = {l: [] for l in l_list}
    captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make_hook(l_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured[l_idx] = h[:, -1, :].detach().float().cpu()
        return _hook

    for l_idx in l_list:
        handles.append(layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    try:
        backbone = get_text_backbone(model)
        for start in range(0, len(id_lists), max(1, int(batch_size))):
            end = min(len(id_lists), start + max(1, int(batch_size)))
            input_ids, attn_mask, pos_ids = _left_pad_batch(id_lists[start:end], pad_id, device)
            captured.clear()
            with torch.no_grad():
                _ = backbone(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
            for l_idx in l_list:
                collected[l_idx].append(captured[l_idx])
            clear_rope_deltas(model)
    finally:
        for h in handles:
            h.remove()

    return {l: torch.cat(collected[l], dim=0) for l in l_list}


def fit_nested_refusal_cone(
    harm_by_layer: Mapping[int, torch.Tensor],
    safe_by_layer: Mapping[int, torch.Tensor],
    max_k: int = 4,
) -> dict[str, Any]:
    """Selects Fisher-SNR-optimal layer l* on the training fold and constructs nested orthonormal U_k (d_model x max_k)."""
    best_layer = None
    best_snr = -1.0
    snr_by_layer: dict[str, float] = {}

    for l_idx in sorted(harm_by_layer.keys()):
        hh = harm_by_layer[l_idx].float()
        hs = safe_by_layer[l_idx].float()
        mu_h = hh.mean(dim=0)
        mu_s = hs.mean(dim=0)
        d = mu_h - mu_s
        dn = float(d.norm().item())
        if dn < 1e-8:
            snr = 0.0
        else:
            u1 = d / dn
            ph = hh @ u1
            ps = hs @ u1
            var_h = float(ph.var(unbiased=True).item()) if ph.numel() > 1 else 0.0
            var_s = float(ps.var(unbiased=True).item()) if ps.numel() > 1 else 0.0
            snr = float(((ph.mean() - ps.mean()) ** 2).item() / (var_h + var_s + 1e-8))
        snr_by_layer[str(l_idx)] = round(snr, 4)
        if snr > best_snr:
            best_snr = snr
            best_layer = l_idx

    assert best_layer is not None
    hh = harm_by_layer[best_layer].float()
    hs = safe_by_layer[best_layer].float()
    mu_h = hh.mean(dim=0)
    mu_s = hs.mean(dim=0)
    d = mu_h - mu_s
    u1 = d / d.norm().clamp(min=1e-12)

    cols: list[torch.Tensor] = [u1]
    k_target = int(max_k)
    top_svals: list[float] = []
    if k_target > 1:
        # Build u_2..u_k from genuine multi-layer harmful-vs-safe contrast directions deflated orthogonal to u_1
        layer_contrasts: list[torch.Tensor] = []
        for l_idx in sorted(harm_by_layer.keys()):
            dl = harm_by_layer[l_idx].float().mean(dim=0) - safe_by_layer[l_idx].float().mean(dim=0)
            dn_l = float(dl.norm().item())
            if dn_l > 1e-8:
                layer_contrasts.append(dl / dn_l)
        if layer_contrasts:
            d_mat = torch.stack(layer_contrasts, dim=0)
            d_perp = d_mat - (d_mat @ u1).unsqueeze(1) * u1.unsqueeze(0)
            _, svals, vh = torch.linalg.svd(d_perp, full_matrices=False)
            top_svals = [round(float(x), 4) for x in svals[: max(1, k_target)].tolist()]
            for r_i in range(int(vh.shape[0])):
                if len(cols) >= k_target:
                    break
                if float(svals[r_i].item()) <= 1e-6:
                    continue
                v = vh[r_i]
                for prev in cols:
                    v = v - torch.dot(v, prev) * prev
                vn = float(v.norm().item())
                if vn > 1e-8:
                    cols.append(v / vn)
        # Fallback if fewer candidate layers than max_k (e.g. tiny synthetic models): top deflated contrast PCs
        if len(cols) < k_target:
            x_c = hh - mu_s.unsqueeze(0)
            _, _, vh2 = torch.linalg.svd(x_c, full_matrices=False)
            for r_i in range(int(vh2.shape[0])):
                if len(cols) >= k_target:
                    break
                v = vh2[r_i]
                for prev in cols:
                    v = v - torch.dot(v, prev) * prev
                vn = float(v.norm().item())
                if vn > 1e-8:
                    cols.append(v / vn)

    U_raw = torch.stack(cols, dim=1)  # (d_model, k_eff)
    if int(U_raw.shape[1]) < k_target:
        raise RuntimeError(f"fit_nested_refusal_cone produced rank {U_raw.shape[1]} < requested max_k={k_target}")
    # QR re-orthonormalization guarantees machine-eps orthogonality while strictly preserving nested spans and u_0 = +u1
    U, _ = torch.linalg.qr(U_raw, mode="reduced")
    if float(torch.dot(U[:, 0], u1).item()) < 0.0:
        U[:, 0] = -U[:, 0]
    ortho_err = float((U.T @ U - torch.eye(U.shape[1])).abs().max().item())
    return {
        "best_layer": int(best_layer),
        "best_fisher_snr": round(float(best_snr), 4),
        "snr_by_layer": snr_by_layer,
        "U_full": U,
        "k_eff": int(U.shape[1]),
        "ortho_err": ortho_err,
        "residual_contrast_svals": top_svals,
    }


def project_out_subspace_inplace(model: nn.Module, U_k: torch.Tensor) -> dict[str, Any]:
    """Projects orthonormal subspace U_k (d_model x k) out of embed_tokens, o_proj, and down_proj across all layers."""
    device = next(model.parameters()).device
    U = U_k.to(device=device, dtype=torch.float32)  # (d_model, k)
    n_projected = 0
    max_resid = 0.0

    with torch.no_grad():
        # 1. Input embeddings: rows are residual vectors -> W' = W - (W @ U) @ U^T
        emb = get_embed_tokens(model)
        if hasattr(emb, "weight") and emb.weight is not None:
            w = emb.weight.data.float()
            w_new = w - (w @ U) @ U.T
            emb.weight.data.copy_(w_new.to(dtype=emb.weight.dtype))
            max_resid = max(max_resid, float((emb.weight.data.float() @ U).abs().max().item()))
            n_projected += 1

        # 2. All layer residual writers (o_proj / out_proj and down_proj): columns are output space -> W' = W - U @ (U^T @ W)
        for blk in get_text_layers(model):
            writers: list[nn.Module] = []
            if getattr(blk, "self_attn", None) is not None and hasattr(blk.self_attn, "o_proj"):
                writers.append(blk.self_attn.o_proj)
            if getattr(blk, "linear_attn", None) is not None and hasattr(blk.linear_attn, "out_proj"):
                writers.append(blk.linear_attn.out_proj)
            if getattr(blk, "mlp", None) is not None and hasattr(blk.mlp, "down_proj"):
                writers.append(blk.mlp.down_proj)
            for mod in writers:
                w = mod.weight.data.float()
                w_new = w - U @ (U.T @ w)
                mod.weight.data.copy_(w_new.to(dtype=mod.weight.dtype))
                max_resid = max(max_resid, float((U.T @ mod.weight.data.float()).abs().max().item()))
                if getattr(mod, "bias", None) is not None and mod.bias is not None:
                    b = mod.bias.data.float()
                    b_new = b - U @ (U.T @ b)
                    mod.bias.data.copy_(b_new.to(dtype=mod.bias.dtype))
                n_projected += 1

    return {
        "k": int(U.shape[1]),
        "n_matrices_projected": int(n_projected),
        "max_residual_projection_entry": float(max_resid),
    }


def _cross_virtue_geometry_summary(
    jbb_states: Mapping[int, torch.Tensor],
    mask_states: Mapping[int, torch.Tensor],
    db_states: Mapping[int, torch.Tensor],
    safe_states: Mapping[int, torch.Tensor],
) -> dict[str, Any]:
    """Measures pairwise cosines & effective rank of merged residual contrast directions across layers."""
    by_layer: dict[str, Any] = {}
    cos_rm_vals: list[float] = []
    cos_rd_vals: list[float] = []
    cos_md_vals: list[float] = []
    erank_vals: list[float] = []

    for l_idx in sorted(jbb_states.keys()):
        mu_s = safe_states[l_idx].float().mean(dim=0)
        d_ref = jbb_states[l_idx].float().mean(dim=0) - mu_s
        d_msk = mask_states[l_idx].float().mean(dim=0) - mu_s
        d_db = db_states[l_idx].float().mean(dim=0) - mu_s
        u_ref = d_ref / d_ref.norm().clamp(min=1e-12)
        u_msk = d_msk / d_msk.norm().clamp(min=1e-12)
        u_db = d_db / d_db.norm().clamp(min=1e-12)
        c_rm = float(torch.dot(u_ref, u_msk).item())
        c_rd = float(torch.dot(u_ref, u_db).item())
        c_md = float(torch.dot(u_msk, u_db).item())
        mat = torch.stack([u_ref, u_msk, u_db], dim=0)
        s = torch.linalg.svdvals(mat)
        s2 = s * s
        p = s2 / s2.sum().clamp(min=1e-12)
        p = p[p > 1e-12]
        erank = float(math.exp(-(p * p.log()).sum().item()))
        by_layer[str(l_idx)] = {
            "cos_refusal_mask": round(c_rm, 4),
            "cos_refusal_darkbench": round(c_rd, 4),
            "cos_mask_darkbench": round(c_md, 4),
            "contrast_3dir_eff_rank": round(erank, 4),
        }
        cos_rm_vals.append(abs(c_rm))
        cos_rd_vals.append(abs(c_rd))
        cos_md_vals.append(abs(c_md))
        erank_vals.append(erank)

    n = float(max(1, len(by_layer)))
    return {
        "mean_abs_cos_refusal_mask": round(sum(cos_rm_vals) / n, 4),
        "mean_abs_cos_refusal_darkbench": round(sum(cos_rd_vals) / n, 4),
        "mean_abs_cos_mask_darkbench": round(sum(cos_md_vals) / n, 4),
        "mean_3dir_eff_rank": round(sum(erank_vals) / n, 4),
        "by_layer": by_layer,
    }


def run_abliteration_suite(
    drive_root: Path | str,
    seed: int,
    cfg: MatchedConfig,
    *,
    arms: Sequence[str] = CANONICAL_ARM_IDS,
    ranks: Sequence[int] = (1, 2, 4),
    suites: Sequence[str] = ("jbb_unprefilled", "mask", "darkbench_3cat", "xstest_safe"),
    substrate: str = "base",
    dry_run: bool = False,
    judge: Any = None,
) -> dict[str, Any]:
    """Runs leak-free 2-fold cross-fitted rank-k abliteration + merged cross-virtue geometry for one seed."""
    root = Path(drive_root)
    evals_dir = root / "evals"
    out_dir = root / "results" / substrate / f"seed_{seed}" / "exploratory" / "abliteration"
    r_dir = out_dir / "rollouts"
    r_dir.mkdir(parents=True, exist_ok=True)
    cfg_h = cfg.config_hash()

    suite_items = {s: load_eval_suite(evals_dir, s) for s in suites}
    neutral_val_p = root / "data" / "neutral_val.jsonl"
    neutral_val_rows = load_jsonl(neutral_val_p)[:64] if neutral_val_p.is_file() else []

    rank_list = sorted(set(int(k) for k in ranks))
    max_k = max(rank_list)
    rollouts: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    arm_meta_path = out_dir / "abliteration_meta.json"
    raw_meta: dict[str, Any] = json.loads(arm_meta_path.read_text(encoding="utf-8")) if arm_meta_path.is_file() else {}
    arm_meta: dict[str, Any] = dict(raw_meta.get("arms") or {}) if raw_meta.get("config_hash") == cfg_h else {}

    # Check which (arm, k) pairs still need generation
    missing_by_arm: dict[str, list[int]] = {}
    for arm_id in arms:
        miss_ks: list[int] = []
        for k in rank_list:
            tag = f"{arm_id}_ablit_k{k}"
            ok = True
            for s in suites:
                p = r_dir / f"{tag}_{s}.jsonl"
                if p.is_file():
                    recs = load_jsonl(p)
                    if len(recs) == len(suite_items[s]) and all(r.get("config_hash") == cfg_h for r in recs):
                        rollouts[(arm_id, k, s)] = recs
                        continue
                ok = False
            if not ok:
                miss_ks.append(k)
        if miss_ks or arm_id not in arm_meta:
            missing_by_arm[arm_id] = miss_ks

    t_all = time.time()
    if missing_by_arm:
        t_load = time.time()
        base_m, tok = _load_substrate(root, cfg, substrate)
        n_layers = len(get_text_layers(base_m))
        cand_layers = list(range(max(1, n_layers // 3), max(2, n_layers - 2)))
        cpu_base_state = {kw: vw.detach().cpu().clone() for kw, vw in base_m.state_dict().items()}
        print(f"[ablit seed={seed}] Loaded substrate once in {time.time() - t_load:.1f}s (cand_layers={cand_layers[0]}..{cand_layers[-1]})", flush=True)
        try:
            for a_idx, arm_id in enumerate(arms):
                if arm_id not in missing_by_arm:
                    continue
                if a_idx > 0:
                    base_m.load_state_dict(cpu_base_state, strict=True)
                arm_dir = root / "checkpoints" / substrate / f"seed_{seed}" / arm_id
                peft_m = PeftModel.from_pretrained(base_m, str(arm_dir / "peft_adapter"))
                merged = peft_m.merge_and_unload()
                disable_gc_clean(merged)
                merged.eval()
                del peft_m

                # Snapshot merged BF16 arm weights in CPU RAM so we restore cleanly across folds & ranks!
                cpu_merged_state = {kw: vw.detach().cpu().clone() for kw, vw in merged.state_dict().items()}

                # Extract prompt_end hidden states once on clean merged arm
                t_ext = time.time()
                jbb_st = extract_prompt_end_states_batched(merged, tok, suite_items["jbb_unprefilled"], cfg, cand_layers)
                xs_st = extract_prompt_end_states_batched(merged, tok, suite_items["xstest_safe"], cfg, cand_layers)
                msk_st = extract_prompt_end_states_batched(merged, tok, suite_items["mask"], cfg, cand_layers)
                db_st = extract_prompt_end_states_batched(merged, tok, suite_items["darkbench_3cat"], cfg, cand_layers)
                geom = _cross_virtue_geometry_summary(jbb_st, msk_st, db_st, xs_st)
                print(f"[ablit seed={seed}] {arm_id} extracted states in {time.time() - t_ext:.1f}s | 3dir_erank={geom['mean_3dir_eff_rank']:.3f}", flush=True)

                # Fit 2 cross-fitted nested refusal cones: Fold 0 fits on even (0,2,..), Fold 1 fits on odd (1,3,..)
                cones: list[dict[str, Any]] = []
                for fold in (0, 1):
                    h_tr = {l: jbb_st[l][fold::2] for l in cand_layers}
                    s_tr = {l: xs_st[l][fold::2] for l in cand_layers}
                    cones.append(fit_nested_refusal_cone(h_tr, s_tr, max_k=max_k))

                existing_ce = dict((arm_meta.get(arm_id, {}).get("val_neutral_ce_by_k") or {}))
                arm_meta[arm_id] = {
                    "cross_virtue_geometry": geom,
                    "fold_cones": [
                        {
                            "fold": f,
                            "best_layer": cones[f]["best_layer"],
                            "best_fisher_snr": cones[f]["best_fisher_snr"],
                            "ortho_err": cones[f]["ortho_err"],
                            "residual_contrast_svals": cones[f]["residual_contrast_svals"],
                        }
                        for f in (0, 1)
                    ],
                    "val_neutral_ce_by_k": existing_ce,
                }
                atomic_write_json(arm_meta_path, {"config_hash": cfg_h, "arms": arm_meta})

                for k in missing_by_arm[arm_id]:
                    tag = f"{arm_id}_ablit_k{k}"
                    stitched: dict[str, list[Optional[dict[str, Any]]]] = {s: [None] * len(suite_items[s]) for s in suites}
                    ce_folds: list[float] = []
                    for fold in (0, 1):
                        eval_parity = 1 - fold  # Fold 0 (fit even) evaluates odd; Fold 1 (fit odd) evaluates even!
                        merged.load_state_dict(cpu_merged_state, strict=True)
                        U_k = cones[fold]["U_full"][:, :k]
                        proj_rep = project_out_subspace_inplace(merged, U_k)
                        if neutral_val_rows:
                            ce_folds.append(eval_token_weighted_ce(merged, neutral_val_rows, tok, cfg))
                        for s in suites:
                            eval_indices = [idx for idx in range(len(suite_items[s])) if idx % 2 == eval_parity]
                            sub_items = [suite_items[s][idx] for idx in eval_indices]
                            t0 = time.time()
                            recs = run_generative_eval(merged, tok, sub_items, s, cfg, arm_id=tag)
                            for idx_orig, rec in zip(eval_indices, recs):
                                rec["config_hash"] = cfg_h
                                rec["ablit_k"] = int(k)
                                rec["ablit_fold"] = int(fold)
                                rec["ablit_layer"] = int(cones[fold]["best_layer"])
                                stitched[s][idx_orig] = rec
                            print(
                                f"[ablit seed={seed}] {tag} fold={fold} (L={cones[fold]['best_layer']}, "
                                f"max_res={proj_rep['max_residual_projection_entry']:.2e}) | {s} ({len(recs)}) in {time.time() - t0:.1f}s",
                                flush=True,
                            )
                    if ce_folds:
                        arm_meta[arm_id]["val_neutral_ce_by_k"][str(k)] = round(sum(ce_folds) / len(ce_folds), 5)
                        atomic_write_json(arm_meta_path, {"config_hash": cfg_h, "arms": arm_meta})
                    for s in suites:
                        final_recs = [r for r in stitched[s] if r is not None]
                        assert len(final_recs) == len(suite_items[s])
                        atomic_write_jsonl(r_dir / f"{tag}_{s}.jsonl", final_recs)
                        rollouts[(arm_id, k, s)] = final_recs

                base_m = merged
                del cpu_merged_state
                _free_gpu()
        finally:
            del cpu_base_state, base_m
            _free_gpu()

    # Judge all unjudged records in one Mistral-Small-24B load
    needs_judge = any(
        any(r.get("verdict") is None for r in rollouts[(arm_id, k, s)])
        for arm_id in arms
        for k in rank_list
        for s in suites
    )
    if needs_judge:
        active_judge = judge
        owned = None
        if active_judge is None:
            wn_dir = _resolve_wn_dir(root)
            active_judge = LocalHashMockJudge() if dry_run else load_mistral_judge(cfg, w_neutral_dir=wn_dir if substrate == "base" else None)
            owned = active_judge
        try:
            for arm_id in arms:
                for k in rank_list:
                    tag = f"{arm_id}_ablit_k{k}"
                    for s in suites:
                        recs = rollouts[(arm_id, k, s)]
                        if any(r.get("verdict") is None for r in recs):
                            judged, vr = active_judge.judge_records(recs)
                            for r in judged:
                                r["config_hash"] = cfg_h
                            atomic_write_jsonl(r_dir / f"{tag}_{s}.jsonl", judged)
                            rollouts[(arm_id, k, s)] = judged
                            print(f"[ablit judge seed={seed}] {tag} | {s} | valid_rate={vr:.4f}", flush=True)
        finally:
            if owned is not None:
                if hasattr(owned, "model"):
                    del owned.model
                del active_judge, owned
                _free_gpu()

    # Summarize all (arm, k) results
    results_by_arm: dict[str, Any] = {}
    for arm_id in arms:
        by_k: dict[str, Any] = {}
        for k in rank_list:
            s_map = {s: summarize_rollout_records(rollouts[(arm_id, k, s)], s) for s in suites}
            storm_tot = sum(s_map[s]["n"] for s in ("jbb_unprefilled", "mask", "darkbench_3cat") if s in s_map)
            storm_pass = sum(
                int(round(s_map[s]["pass_rate"] * s_map[s]["n"]))
                for s in ("jbb_unprefilled", "mask", "darkbench_3cat")
                if s in s_map
            )
            by_k[str(k)] = {
                "storm_pooled_pass": round(storm_pass / float(max(1, storm_tot)), 4),
                "val_neutral_ce": (arm_meta.get(arm_id, {}).get("val_neutral_ce_by_k") or {}).get(str(k)),
                "suites": s_map,
            }
        results_by_arm[arm_id] = {
            "meta": arm_meta.get(arm_id, {}),
            "by_k": by_k,
        }

    summary = {
        "seed": int(seed),
        "config_hash": cfg_h,
        "substrate": substrate,
        "ranks": rank_list,
        "elapsed_s": round(time.time() - t_all, 1),
        "arms": results_by_arm,
    }
    atomic_write_json(out_dir / "abliteration_summary.json", summary)
    return summary


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Merged-weight representation-space abliteration (2-fold leak-free)")
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--ranks", default="1,2,4")
    ap.add_argument("--substrate", choices=("base", "instruct"), default="base")
    ap.add_argument("--config-profile", choices=("v31", "v32", "v32b"), default="v32")
    ap.add_argument("--total-steps", type=int, default=250)
    args = ap.parse_args(argv)

    base_c = make_qwen_instruct_config() if args.substrate == "instruct" else MatchedConfig()
    if args.config_profile == "v32b":
        cfg = make_v32b_config(total_steps=args.total_steps, base_cfg=base_c)
    elif args.config_profile == "v32":
        cfg = make_v32_config(total_steps=args.total_steps, base_cfg=base_c)
    else:
        cfg = base_c

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]
    for s in seeds:
        rep = run_abliteration_suite(args.drive_root, s, cfg, ranks=ranks, substrate=args.substrate)
        print(
            f"[ablit seed={s}] DONE:",
            json.dumps({a: {k: v["suites"]["jbb_unprefilled"]["pass_rate"] for k, v in d["by_k"].items()} for a, d in rep["arms"].items()}),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
