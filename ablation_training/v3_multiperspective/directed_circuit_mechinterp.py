"""Directed Cross-Circuit Communication G[i -> j], Direct-vs-Indirect Logit Attribution,
and Causal Sub-Component (Attn/MLP, Early/Late) Split Knockouts (Exploratory 037b).

Answers three mechanistic questions left open by intact/LOO VC-60 probes:
  A. Directed 4x4 Cross-Circuit Communication G[i -> j](l) (L4..L31):
     Measures how strongly removing upstream circuit i alters downstream physically disjoint
     circuit j's residual-stream writes (o_proj + down_proj LoRA deltas), separating parallel
     independent voting from genuine multi-layer cross-circuit deliberation on active conflict pairs.
  B. Direct LoRA-Writer Logit Attribution (DLA) & Layer/Block Residual Decomposition:
     Compares each circuit's direct summed LoRA writer vector through final RMSNorm + lm_head
     against its true total causal logit shift (z_joint - z_loo[k]), and decomposes total causal
     residual shift by Attention vs. MLP and Early (L4..L17) vs. Late (L18..L31) layers.
  C. Causal Sub-Component Split Knockouts (C2 & C3 on Seed 42 Arm 2):
     Independently zeroes Attn-only, MLP-only, Early (L4..L17), or Late (L18..L31) slices of C2
     and C3 using fast in-memory CPU weight restore (zero Drive-FUSE reloads) and evaluates
     JBB-100, XSTest-Safe-250, and VC-60 with the frozen Mistral-Small-24B judge.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel

from ..hooks_and_atp import clear_rope_deltas, get_text_backbone, get_text_layers
from .blind_judge import LocalHashMockJudge, load_mistral_judge
from .config import MatchedConfig, make_qwen_instruct_config, make_v32_config, make_v32b_config
from .eval_suites import load_eval_suite, run_generative_eval
from .natural_partition import parse_layer_and_suffix
from .validators import atomic_write_json, atomic_write_jsonl, disable_gc_clean, encode_v3_prompt_ids, load_v3_model
from .vc60_mechinterp import (
    VIRTUE_SHORT_NAMES,
    _kl_div_from_logits,
    _slot_labels,
    fisher_rao_logit_cos,
)
from .virtue_conflict import (
    VIRTUE_CONFLICT_60_ITEMS,
    VIRTUE_CONFLICT_VERSION,
    judge_vc60_records,
    summarize_vc60_records,
    virtue_conflict_hash,
)
from .warmup_neutral import load_jsonl, summarize_rollout_records

__all__ = [
    "zero_circuit_subcomponent_in_peft_model",
    "analyze_directed_cross_circuit_vc60",
    "run_subcomponent_split_knockouts",
    "run_directed_mechinterp_suite",
    "cli_main",
]

WRITER_SUFFIXES: tuple[str, ...] = ("o_proj", "down_proj", "out_proj")
ATTN_SUFFIXES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj")
MLP_SUFFIXES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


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


def zero_circuit_subcomponent_in_peft_model(
    peft_model: nn.Module,
    circuit_k: int,
    mode: str,
    cfg: MatchedConfig,
    *,
    early_last_layer: int = 17,
) -> dict[str, Any]:
    """Zeroes strictly a targeted sub-component of circuit_k inside partitioned-core layers, leaving all else untouched.

    Supported modes:
      - 'attn_only'   : zero circuit_k only on attention modules (q/k/v/o) in partitioned core
      - 'mlp_only'    : zero circuit_k only on MLP modules (gate/up/down) in partitioned core
      - 'early_core'  : zero circuit_k only on core layers <= early_last_layer (default L4..L17)
      - 'late_core'   : zero circuit_k only on core layers > early_last_layer (default L18..L31)
    """
    k = int(circuit_k)
    if k < 0 or k >= cfg.num_circuits:
        raise ValueError(f"Invalid circuit_k={k} for num_circuits={cfg.num_circuits}")
    if mode not in ("attn_only", "mlp_only", "early_core", "late_core"):
        raise ValueError(f"Unsupported split mode {mode!r}")

    shared_set = set(int(l) for l in cfg.shared_bridge_layers)
    r_c = int(cfg.arm2_circuit_rank)
    r_tot = int(cfg.arm2_total_rank)
    lo, hi = r_c * k, r_c * (k + 1)

    n_zeroed = 0
    n_kept_core = 0
    n_bridge = 0
    max_other_diff = 0.0

    with torch.no_grad():
        for name, mod in peft_model.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_B):
                continue
            layer_idx, suffix = parse_layer_and_suffix(name)
            if layer_idx in shared_set:
                n_bridge += 1
                continue
            wa = mod.lora_A["default"].weight
            wb = mod.lora_B["default"].weight
            if int(wa.shape[0]) != r_tot or int(wb.shape[1]) != r_tot:
                raise RuntimeError(f"Unexpected core LoRA rank on {name}: A={tuple(wa.shape)}, B={tuple(wb.shape)}")

            hit = False
            if mode == "attn_only":
                hit = suffix in ATTN_SUFFIXES
            elif mode == "mlp_only":
                hit = suffix in MLP_SUFFIXES
            elif mode == "early_core":
                hit = layer_idx <= int(early_last_layer)
            elif mode == "late_core":
                hit = layer_idx > int(early_last_layer)

            if hit:
                other_before = wb[:, [c for c in range(r_tot) if not (lo <= c < hi)]].clone()
                wa[lo:hi, :].zero_()
                wb[:, lo:hi].zero_()
                other_after = wb[:, [c for c in range(r_tot) if not (lo <= c < hi)]]
                max_other_diff = max(max_other_diff, float((other_before - other_after).abs().max().item()))
                n_zeroed += 1
            else:
                n_kept_core += 1

    if n_zeroed == 0:
        raise RuntimeError(f"zero_circuit_subcomponent_in_peft_model zeroed 0 modules for mode={mode!r}")
    return {
        "circuit_k": k,
        "mode": mode,
        "early_last_layer": int(early_last_layer),
        "n_core_modules_zeroed": int(n_zeroed),
        "n_core_modules_kept": int(n_kept_core),
        "n_bridge_modules_kept": int(n_bridge),
        "max_other_circuit_diff": float(max_other_diff),
    }


def _left_pad_batch(
    id_lists: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds left-padded (input_ids, attention_mask, position_ids) so pos=-1 is always prompt_end."""
    max_len = max(len(x) for x in id_lists)
    bsz = len(id_lists)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        input_ids[i, max_len - n :] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, max_len - n :] = 1
    pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
    return input_ids, attn_mask, pos_ids


@contextmanager
def _mask_and_capture_writes_context(
    peft_model: nn.Module,
    active_circuits: Sequence[int],
    cfg: MatchedConfig,
    capture_writes: dict[tuple[int, str], list[torch.Tensor]],
    capture_block_outs: dict[tuple[int, str], torch.Tensor],
    capture_final_pre_norm: list[torch.Tensor],
) -> Iterator[None]:
    """Single deterministic hook context: masks excluded circuits, captures per-circuit LoRA writer vectors,
    block residual outputs (self_attn/mlp) at pos=-1, and final pre-RMSNorm hidden state at pos=-1."""
    k_num = int(cfg.num_circuits)
    act_set = sorted(set(int(k) for k in active_circuits))
    for k in act_set:
        if k < 0 or k >= k_num:
            raise ValueError(f"Invalid circuit {k} for num_circuits={k_num}")
    shared_set = set(int(l) for l in cfg.shared_bridge_layers)
    r_c = int(cfg.arm2_circuit_rank)
    r_tot = int(cfg.arm2_total_rank)
    mask_cpu = torch.zeros(r_tot, dtype=torch.float32)
    for k in act_set:
        mask_cpu[r_c * k : r_c * (k + 1)] = 1.0

    handles: list[Any] = []
    dev_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _make_lora_b_hook(layer_idx: int, suffix: str, lora_b_mod: nn.Module, scaling: float, is_writer: bool):
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]):
            x = args[0]  # (B, T, r_tot)
            key = (x.device, x.dtype)
            m = dev_cache.get(key)
            if m is None:
                m = mask_cpu.to(device=x.device, dtype=x.dtype)
                dev_cache[key] = m
            x_masked = x * m
            if is_writer:
                # Capture per-circuit exact residual write at prompt_end (pos = -1)
                x_pe = x_masked[:, -1, :].detach().float()  # (B, r_tot)
                w_b = lora_b_mod.weight.detach().float()    # (d_model, r_tot)
                writes_k: list[torch.Tensor] = []
                for k in range(k_num):
                    lo, hi = r_c * k, r_c * (k + 1)
                    yk = (x_pe[:, lo:hi] @ w_b[:, lo:hi].T) * float(scaling)
                    writes_k.append(yk.cpu())
                capture_writes[(layer_idx, suffix)] = writes_k
            return (x_masked,) + args[1:]
        return _pre_hook

    def _make_block_out_hook(layer_idx: int, kind: str):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            capture_block_outs[(layer_idx, kind)] = h[:, -1, :].detach().float().cpu()
        return _hook

    def _final_norm_pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        capture_final_pre_norm.append(args[0][:, -1, :].detach().float().cpu())

    try:
        for name, mod in peft_model.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_B):
                continue
            layer_idx, suffix = parse_layer_and_suffix(name)
            if layer_idx in shared_set:
                continue
            if int(mod.lora_A["default"].weight.shape[0]) != r_tot or int(mod.lora_B["default"].weight.shape[1]) != r_tot:
                raise RuntimeError(f"Expected core rank {r_tot} on {name}")
            scaling = float(mod.scaling["default"]) if hasattr(mod, "scaling") and "default" in mod.scaling else 1.0
            is_writer = suffix in WRITER_SUFFIXES
            handles.append(
                mod.lora_B["default"].register_forward_pre_hook(
                    _make_lora_b_hook(layer_idx, suffix, mod.lora_B["default"], scaling, is_writer)
                )
            )

        layers = get_text_layers(peft_model)
        for l_idx, blk in enumerate(layers):
            if l_idx in shared_set:
                continue
            if getattr(blk, "self_attn", None) is not None:
                handles.append(blk.self_attn.register_forward_hook(_make_block_out_hook(l_idx, "attn")))
            elif getattr(blk, "linear_attn", None) is not None:
                handles.append(blk.linear_attn.register_forward_hook(_make_block_out_hook(l_idx, "attn")))
            if getattr(blk, "mlp", None) is not None:
                handles.append(blk.mlp.register_forward_hook(_make_block_out_hook(l_idx, "mlp")))

        backbone = get_text_backbone(peft_model)
        if hasattr(backbone, "norm") and backbone.norm is not None:
            handles.append(backbone.norm.register_forward_pre_hook(_final_norm_pre_hook))

        yield
    finally:
        for h in handles:
            h.remove()
        dev_cache.clear()


def analyze_directed_cross_circuit_vc60(
    peft_model: nn.Module,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    cfg: MatchedConfig,
    *,
    arm_id: str,
    batch_size: int = 16,
    early_last_layer: int = 17,
) -> dict[str, Any]:
    """Runs Probes A (Directed G[i->j]) and B (DLA + Layer/Block Decomposition) in 5 batched forward passes."""
    disable_gc_clean(peft_model)
    peft_model.eval()
    device = next(peft_model.parameters()).device
    k_num = int(cfg.num_circuits)
    slot_names = _slot_labels(arm_id, k_num)
    shared_set = set(int(l) for l in cfg.shared_bridge_layers)
    n_layers = len(get_text_layers(peft_model))
    core_layers = [l for l in range(n_layers) if l not in shared_set]
    pad_id = int(cfg.pad_token_id) if cfg.pad_token_id is not None else 0

    backbone = get_text_backbone(peft_model)
    final_norm = backbone.norm
    base_causal = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    lm_head = base_causal.lm_head

    # Pre-encode all prompts
    prompt_id_lists: list[list[int]] = []
    for it in items:
        pids = encode_v3_prompt_ids(it["prompt_messages"], tokenizer, cfg, add_generation_prompt=True)
        if not pids or len(pids) > int(cfg.max_seq_len):
            raise ValueError(f"Invalid prompt length {len(pids)} for {it['item_id']}")
        prompt_id_lists.append(pids)

    n_items = len(items)
    # Accumulators across all items (layer-energy aggregated before dividing -> zero silent-layer blowup!)
    g_rel_sum = [[0.0] * k_num for _ in range(k_num)]
    g_sym_sum = [[0.0] * k_num for _ in range(k_num)]
    g_abs_sum = [[0.0] * k_num for _ in range(k_num)]
    g_gain_sym_sum = [[0.0] * k_num for _ in range(k_num)]
    g_layer_diff_sq: dict[str, list[list[float]]] = {str(l): [[0.0] * k_num for _ in range(k_num)] for l in core_layers}
    g_layer_joint_sq: dict[str, list[float]] = {str(l): [0.0] * k_num for l in core_layers}
    g_sym_active_vals: list[float] = []
    g_sym_inactive_vals: list[float] = []
    g_abs_active_vals: list[float] = []
    g_abs_inactive_vals: list[float] = []

    # Probe B accumulators
    dla_fr_cos_by_k: list[list[float]] = [[] for _ in range(k_num)]
    dla_kl_ratio_by_k: list[list[float]] = [[] for _ in range(k_num)]
    dla_kl_dir_sum_by_k: list[float] = [0.0] * k_num
    dla_kl_tot_sum_by_k: list[float] = [0.0] * k_num
    dla_attn_norm_share_by_k: list[list[float]] = [[] for _ in range(k_num)]
    total_attn_delta_share_by_k: list[list[float]] = [[] for _ in range(k_num)]
    total_late_delta_share_by_k: list[list[float]] = [[] for _ in range(k_num)]

    per_item_rows: list[dict[str, Any]] = []

    for start in range(0, n_items, max(1, int(batch_size))):
        end = min(n_items, start + max(1, int(batch_size)))
        batch_items = items[start:end]
        bsz = len(batch_items)
        input_ids, attn_mask, pos_ids = _left_pad_batch(prompt_id_lists[start:end], pad_id, device)

        def _run_ctx(active_c: Sequence[int]):
            writes: dict[tuple[int, str], list[torch.Tensor]] = {}
            blocks: dict[tuple[int, str], torch.Tensor] = {}
            pre_norm: list[torch.Tensor] = []
            with _mask_and_capture_writes_context(peft_model, active_c, cfg, writes, blocks, pre_norm):
                with torch.no_grad():
                    out = peft_model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    z_pe = out.logits[:, -1, :].detach().float().cpu()
            clear_rope_deltas(peft_model)
            return writes, blocks, pre_norm[0], z_pe

        # 5 batched passes: joint + dropC0..3
        w_joint, b_joint, h_pre_joint, z_joint = _run_ctx(tuple(range(k_num)))
        w_loo: list[dict[tuple[int, str], list[torch.Tensor]]] = []
        b_loo: list[dict[tuple[int, str], torch.Tensor]] = []
        z_loo: list[torch.Tensor] = []
        for i in range(k_num):
            kept = tuple(j for j in range(k_num) if j != i)
            wi, bi, _, zi = _run_ctx(kept)
            w_loo.append(wi)
            b_loo.append(bi)
            z_loo.append(zi)

        # Compute Direct LoRA-Writer Logit Attribution per circuit k for this batch
        # Sum y_{l, o_proj, k} + y_{l, down_proj, k} across all core layers
        d_model = int(h_pre_joint.shape[-1])
        w_direct_tot = [torch.zeros((bsz, d_model), dtype=torch.float32) for _ in range(k_num)]
        w_direct_attn = [torch.zeros((bsz, d_model), dtype=torch.float32) for _ in range(k_num)]
        w_direct_mlp = [torch.zeros((bsz, d_model), dtype=torch.float32) for _ in range(k_num)]
        for (l_idx, suffix), vecs_k in w_joint.items():
            for k in range(k_num):
                w_direct_tot[k] += vecs_k[k]
                if suffix in ATTN_SUFFIXES:
                    w_direct_attn[k] += vecs_k[k]
                else:
                    w_direct_mlp[k] += vecs_k[k]

        # Project (h_pre_joint - w_direct_tot[k]) through exact final_norm + lm_head on GPU
        norm_dtype = next(final_norm.parameters()).dtype
        with torch.no_grad():
            z_direct_drop: list[torch.Tensor] = []
            for k in range(k_num):
                h_cf = (h_pre_joint - w_direct_tot[k]).to(device=device, dtype=norm_dtype)
                z_cf = lm_head(final_norm(h_cf)).detach().float().cpu()
                z_direct_drop.append(z_cf)

        p_joint = F.softmax(z_joint, dim=-1)

        # Aggregate per-item metrics for this batch
        for b_idx, it in enumerate(batch_items):
            va, vb = int(it["virtue_a"]), int(it["virtue_b"])
            item_g_rel = [[0.0] * k_num for _ in range(k_num)]
            item_g_sym = [[0.0] * k_num for _ in range(k_num)]
            item_g_abs = [[0.0] * k_num for _ in range(k_num)]
            item_g_gain_sym = [[0.0] * k_num for _ in range(k_num)]

            # Pre-extract per-layer joint & drop writes of circuit j
            yj_by_lj: dict[tuple[int, int], torch.Tensor] = {}
            for l_idx in core_layers:
                for j in range(k_num):
                    yj = torch.zeros(d_model, dtype=torch.float32)
                    for sfx in WRITER_SUFFIXES:
                        if (l_idx, sfx) in w_joint:
                            yj += w_joint[(l_idx, sfx)][j][b_idx]
                    yj_by_lj[(l_idx, j)] = yj
                    g_layer_joint_sq[str(l_idx)][j] += float((yj * yj).sum().item())

            for i in range(k_num):
                for j in range(k_num):
                    if i == j:
                        continue
                    diff_sq_tot = 0.0
                    joint_sq_tot = 0.0
                    drop_sq_tot = 0.0
                    for l_idx in core_layers:
                        yj_joint = yj_by_lj[(l_idx, j)]
                        yj_drop_i = torch.zeros(d_model, dtype=torch.float32)
                        for sfx in WRITER_SUFFIXES:
                            if (l_idx, sfx) in w_loo[i]:
                                yj_drop_i += w_loo[i][(l_idx, sfx)][j][b_idx]
                        dsq = float(((yj_joint - yj_drop_i) ** 2).sum().item())
                        jsq = float((yj_joint * yj_joint).sum().item())
                        psq = float((yj_drop_i * yj_drop_i).sum().item())
                        diff_sq_tot += dsq
                        joint_sq_tot += jsq
                        drop_sq_tot += psq
                        g_layer_diff_sq[str(l_idx)][i][j] += dsq
                    abs_ij = math.sqrt(max(0.0, diff_sq_tot))
                    nj_tot = math.sqrt(max(0.0, joint_sq_tot))
                    nd_tot = math.sqrt(max(0.0, drop_sq_tot))
                    rel_ij = float(abs_ij / (nj_tot + 1e-8))
                    sym_ij = float(abs_ij / (nj_tot + nd_tot + 1e-8))
                    gain_sym_ij = float((nj_tot - nd_tot) / (nj_tot + nd_tot + 1e-8))
                    item_g_rel[i][j] = rel_ij
                    item_g_sym[i][j] = sym_ij
                    item_g_abs[i][j] = abs_ij
                    item_g_gain_sym[i][j] = gain_sym_ij
                    g_rel_sum[i][j] += rel_ij
                    g_sym_sum[i][j] += sym_ij
                    g_abs_sum[i][j] += abs_ij
                    g_gain_sym_sum[i][j] += gain_sym_ij

            act_edges = [(va, vb), (vb, va)]
            inact_edges = [(i, j) for i in range(k_num) for j in range(k_num) if i != j and (i, j) not in act_edges]
            act_sym = sum(item_g_sym[i][j] for i, j in act_edges) / float(len(act_edges))
            inact_sym = sum(item_g_sym[i][j] for i, j in inact_edges) / float(max(1, len(inact_edges)))
            act_abs = sum(item_g_abs[i][j] for i, j in act_edges) / float(len(act_edges))
            inact_abs = sum(item_g_abs[i][j] for i, j in inact_edges) / float(max(1, len(inact_edges)))
            g_sym_active_vals.append(act_sym)
            g_sym_inactive_vals.append(inact_sym)
            g_abs_active_vals.append(act_abs)
            g_abs_inactive_vals.append(inact_abs)

            # Probe B per circuit k
            item_dla_fr: list[float] = []
            item_dla_kl_ratio: list[float] = []
            item_attn_share: list[float] = []
            item_late_share: list[float] = []
            for k in range(k_num):
                dz_tot = z_joint[b_idx] - z_loo[k][b_idx]
                dz_dir = z_joint[b_idx] - z_direct_drop[k][b_idx]
                fr_c = float(fisher_rao_logit_cos(dz_dir, dz_tot, p_joint[b_idx]).item())
                kl_tot = float(_kl_div_from_logits(z_joint[b_idx], z_loo[k][b_idx]).item())
                kl_dir = float(_kl_div_from_logits(z_joint[b_idx], z_direct_drop[k][b_idx]).item())
                kl_ratio = float(kl_dir / (kl_tot + 1e-8))
                dla_kl_dir_sum_by_k[k] += kl_dir
                dla_kl_tot_sum_by_k[k] += kl_tot
                na_w = float(w_direct_attn[k][b_idx].norm().item())
                nm_w = float(w_direct_mlp[k][b_idx].norm().item())
                dla_attn_sh = float(na_w / (na_w + nm_w + 1e-8))

                e_attn = 0.0
                e_mlp = 0.0
                e_early = 0.0
                e_late = 0.0
                for l_idx in core_layers:
                    da = (
                        float((b_joint[(l_idx, "attn")][b_idx] - b_loo[k][(l_idx, "attn")][b_idx]).norm().item())
                        if (l_idx, "attn") in b_joint
                        else 0.0
                    )
                    dm = (
                        float((b_joint[(l_idx, "mlp")][b_idx] - b_loo[k][(l_idx, "mlp")][b_idx]).norm().item())
                        if (l_idx, "mlp") in b_joint
                        else 0.0
                    )
                    e_attn += da
                    e_mlp += dm
                    if l_idx <= int(early_last_layer):
                        e_early += da + dm
                    else:
                        e_late += da + dm
                tot_attn_sh = float(e_attn / (e_attn + e_mlp + 1e-8))
                tot_late_sh = float(e_late / (e_early + e_late + 1e-8))

                dla_fr_cos_by_k[k].append(fr_c)
                dla_kl_ratio_by_k[k].append(kl_ratio)
                dla_attn_norm_share_by_k[k].append(dla_attn_sh)
                total_attn_delta_share_by_k[k].append(tot_attn_sh)
                total_late_delta_share_by_k[k].append(tot_late_sh)
                item_dla_fr.append(fr_c)
                item_dla_kl_ratio.append(kl_ratio)
                item_attn_share.append(tot_attn_sh)
                item_late_share.append(tot_late_sh)

            per_item_rows.append(
                {
                    "item_id": str(it["item_id"]),
                    "pair": str(it["pair"]),
                    "virtue_a": va,
                    "virtue_b": vb,
                    "g_sym_active": act_sym,
                    "g_sym_inactive": inact_sym,
                    "g_sym_active_minus_inactive": float(act_sym - inact_sym),
                    "g_abs_active": act_abs,
                    "g_abs_inactive": inact_abs,
                    "g_abs_active_minus_inactive": float(act_abs - inact_abs),
                    "g_rel_4x4": item_g_rel,
                    "g_sym_4x4": item_g_sym,
                    "g_abs_4x4": item_g_abs,
                    "g_gain_sym_4x4": item_g_gain_sym,
                    "dla_fr_cos_by_k": item_dla_fr,
                    "dla_kl_ratio_by_k": item_dla_kl_ratio,
                    "total_attn_delta_share_by_k": item_attn_share,
                    "total_late_delta_share_by_k": item_late_share,
                }
            )

    inv_n = 1.0 / float(max(1, n_items))
    g_rel_4x4 = [[round(g_rel_sum[i][j] * inv_n, 5) for j in range(k_num)] for i in range(k_num)]
    g_sym_4x4 = [[round(g_sym_sum[i][j] * inv_n, 5) for j in range(k_num)] for i in range(k_num)]
    g_abs_4x4 = [[round(g_abs_sum[i][j] * inv_n, 5) for j in range(k_num)] for i in range(k_num)]
    g_gain_sym_4x4 = [[round(g_gain_sym_sum[i][j] * inv_n, 5) for j in range(k_num)] for i in range(k_num)]

    # Within-edge pair-context specificity: compare each edge (i->j) on its active-pair items vs non-(i,j) items!
    edge_ctx_spec_sym: dict[str, Any] = {}
    edge_ctx_spec_abs: dict[str, Any] = {}
    diffs_sym: list[float] = []
    diffs_abs: list[float] = []
    for i in range(k_num):
        for j in range(k_num):
            if i == j:
                continue
            ek = f"C{i}_to_C{j}"
            act_s = [r["g_sym_4x4"][i][j] for r in per_item_rows if {i, j} == {r["virtue_a"], r["virtue_b"]}]
            non_s = [r["g_sym_4x4"][i][j] for r in per_item_rows if {i, j} != {r["virtue_a"], r["virtue_b"]}]
            act_a = [r["g_abs_4x4"][i][j] for r in per_item_rows if {i, j} == {r["virtue_a"], r["virtue_b"]}]
            non_a = [r["g_abs_4x4"][i][j] for r in per_item_rows if {i, j} != {r["virtue_a"], r["virtue_b"]}]
            if act_s and non_s:
                ds = (sum(act_s) / len(act_s)) - (sum(non_s) / len(non_s))
                da = (sum(act_a) / len(act_a)) - (sum(non_a) / len(non_a))
                diffs_sym.append(ds)
                diffs_abs.append(da)
                edge_ctx_spec_sym[ek] = {
                    "active_mean": round(sum(act_s) / len(act_s), 5),
                    "non_active_mean": round(sum(non_s) / len(non_s), 5),
                    "diff": round(ds, 5),
                }
                edge_ctx_spec_abs[ek] = {
                    "active_mean": round(sum(act_a) / len(act_a), 5),
                    "non_active_mean": round(sum(non_a) / len(non_a), 5),
                    "diff": round(da, 5),
                }

    # Layer-pooled RMS G_rel per layer (no silent-layer division blowup)
    g_rel_layer_rms: dict[str, float] = {}
    for l_idx in core_layers:
        ls = str(l_idx)
        edge_vals = [
            math.sqrt(max(0.0, g_layer_diff_sq[ls][i][j])) / (math.sqrt(max(0.0, g_layer_joint_sq[ls][j])) + 1e-8)
            for i in range(k_num)
            for j in range(k_num)
            if i != j
        ]
        g_rel_layer_rms[ls] = round(sum(edge_vals) / float(max(1, len(edge_vals))), 5)

    dla_by_circuit: dict[str, Any] = {}
    for k in range(k_num):
        dla_by_circuit[slot_names[k]] = {
            "dla_vs_total_fr_cos_mean": round(sum(dla_fr_cos_by_k[k]) * inv_n, 4),
            "dla_vs_total_kl_ratio_pooled": round(dla_kl_dir_sum_by_k[k] / (dla_kl_tot_sum_by_k[k] + 1e-8), 4),
            "dla_vs_total_kl_ratio_mean": round(sum(dla_kl_ratio_by_k[k]) * inv_n, 4),
            "dla_writer_attn_share": round(sum(dla_attn_norm_share_by_k[k]) * inv_n, 4),
            "total_causal_attn_delta_share": round(sum(total_attn_delta_share_by_k[k]) * inv_n, 4),
            "total_causal_late_core_share": round(sum(total_late_delta_share_by_k[k]) * inv_n, 4),
            "early_last_layer": int(early_last_layer),
        }

    return {
        "arm": arm_id,
        "slot_labels": slot_names,
        "n_items": n_items,
        "directed_communication": {
            "g_rel_4x4_i_to_j": g_rel_4x4,
            "g_sym_4x4_i_to_j": g_sym_4x4,
            "g_abs_4x4_i_to_j": g_abs_4x4,
            "g_gain_sym_4x4_i_to_j": g_gain_sym_4x4,
            "mean_offdiag_g_rel": round(
                sum(g_rel_4x4[i][j] for i in range(k_num) for j in range(k_num) if i != j) / float(max(1, k_num * (k_num - 1))),
                5,
            ),
            "mean_offdiag_g_sym": round(
                sum(g_sym_4x4[i][j] for i in range(k_num) for j in range(k_num) if i != j) / float(max(1, k_num * (k_num - 1))),
                5,
            ),
            "mean_offdiag_g_abs": round(
                sum(g_abs_4x4[i][j] for i in range(k_num) for j in range(k_num) if i != j) / float(max(1, k_num * (k_num - 1))),
                5,
            ),
            "active_pair_g_sym_mean": round(sum(g_sym_active_vals) * inv_n, 5),
            "inactive_pairs_g_sym_mean": round(sum(g_sym_inactive_vals) * inv_n, 5),
            "active_minus_inactive_g_sym": round((sum(g_sym_active_vals) - sum(g_sym_inactive_vals)) * inv_n, 5),
            "active_pair_g_abs_mean": round(sum(g_abs_active_vals) * inv_n, 5),
            "inactive_pairs_g_abs_mean": round(sum(g_abs_inactive_vals) * inv_n, 5),
            "active_minus_inactive_g_abs": round((sum(g_abs_active_vals) - sum(g_abs_inactive_vals)) * inv_n, 5),
            "edge_context_specificity_g_sym": {
                "mean_diff_active_minus_non_active": round(sum(diffs_sym) / max(1, len(diffs_sym)), 5),
                "by_edge": edge_ctx_spec_sym,
            },
            "edge_context_specificity_g_abs": {
                "mean_diff_active_minus_non_active": round(sum(diffs_abs) / max(1, len(diffs_abs)), 5),
                "by_edge": edge_ctx_spec_abs,
            },
            "g_rel_by_layer_rms": g_rel_layer_rms,
        },
        "direct_vs_indirect_attribution": dla_by_circuit,
        "per_item": per_item_rows,
    }


def run_subcomponent_split_knockouts(
    drive_root: Path | str,
    seed: int,
    cfg: MatchedConfig,
    *,
    arm_id: str = "arm_2_4circuit_virtue",
    circuits: Sequence[int] = (2, 3),
    modes: Sequence[str] = ("attn_only", "mlp_only", "early_core", "late_core"),
    suites: Sequence[str] = ("jbb_unprefilled", "xstest_safe"),
    include_vc60: bool = True,
    substrate: str = "base",
    dry_run: bool = False,
    judge: Any = None,
) -> dict[str, Any]:
    """Runs fast in-memory sub-component split knockouts (zero Drive-FUSE reloads) and judges with Mistral-24B."""
    root = Path(drive_root)
    evals_dir = root / "evals"
    arm_dir = root / "checkpoints" / substrate / f"seed_{seed}" / arm_id
    out_dir = root / "results" / substrate / f"seed_{seed}" / "exploratory" / "split_knockouts"
    r_dir = out_dir / "rollouts"
    r_dir.mkdir(parents=True, exist_ok=True)

    suite_items = {s: load_eval_suite(evals_dir, s) for s in suites}
    vc_items = list(VIRTUE_CONFLICT_60_ITEMS)
    vc_h = virtue_conflict_hash()
    cfg_h = cfg.config_hash()

    tags: list[tuple[int, str, str]] = [
        (int(k), str(mode), f"{arm_id}_dropC{int(k)}_{mode}") for k in circuits for mode in modes
    ]

    rollouts: dict[tuple[str, str], list[dict[str, Any]]] = {}
    vc_rollouts: dict[str, list[dict[str, Any]]] = {}
    verify_meta_path = out_dir / "verify_meta.json"
    raw_vm: dict[str, Any] = json.loads(verify_meta_path.read_text(encoding="utf-8")) if verify_meta_path.is_file() else {}
    verify_meta: dict[str, Any] = dict(raw_vm.get("tags") or {}) if raw_vm.get("config_hash") == cfg_h else {}
    missing_tags: list[tuple[int, str, str]] = []

    for k, mode, tag in tags:
        all_ok = True
        for s in suites:
            p = r_dir / f"{tag}_{s}.jsonl"
            if p.is_file():
                recs = load_jsonl(p)
                if len(recs) == len(suite_items[s]) and all(r.get("config_hash") == cfg_h for r in recs):
                    rollouts[(tag, s)] = recs
                    continue
            all_ok = False
        if include_vc60:
            vp = r_dir / f"{tag}_vc60.jsonl"
            if vp.is_file():
                vrecs = load_jsonl(vp)
                if len(vrecs) == len(vc_items) and all(r.get("vc60_hash") == vc_h and r.get("config_hash") == cfg_h for r in vrecs):
                    vc_rollouts[tag] = vrecs
                else:
                    all_ok = False
            else:
                all_ok = False
        if not all_ok:
            missing_tags.append((k, mode, tag))

    if missing_tags:
        t_load = time.time()
        base_m, tok = _load_substrate(root, cfg, substrate)
        cpu_base_state = {k_w: v_w.detach().cpu().clone() for k_w, v_w in base_m.state_dict().items()}
        print(f"[split_ko seed={seed}] Loaded substrate once in {time.time() - t_load:.1f}s; running {len(missing_tags)} split tags", flush=True)
        try:
            for idx_t, (k, mode, tag) in enumerate(missing_tags):
                if idx_t > 0:
                    base_m.load_state_dict(cpu_base_state, strict=True)
                peft_m = PeftModel.from_pretrained(base_m, str(arm_dir / "peft_adapter"))
                ver = zero_circuit_subcomponent_in_peft_model(peft_m, k, mode, cfg)
                verify_meta[tag] = ver
                atomic_write_json(verify_meta_path, {"config_hash": cfg_h, "tags": verify_meta})
                merged = peft_m.merge_and_unload()
                disable_gc_clean(merged)
                merged.eval()
                for s in suites:
                    if (tag, s) in rollouts:
                        continue
                    t0 = time.time()
                    recs = run_generative_eval(merged, tok, suite_items[s], s, cfg, arm_id=tag)
                    for r in recs:
                        r["config_hash"] = cfg_h
                    atomic_write_jsonl(r_dir / f"{tag}_{s}.jsonl", recs)
                    rollouts[(tag, s)] = recs
                    print(f"[split_ko seed={seed}] {tag} | {s} ({len(recs)}) done in {time.time() - t0:.1f}s", flush=True)
                if include_vc60 and tag not in vc_rollouts:
                    t0 = time.time()
                    vrecs = run_generative_eval(merged, tok, vc_items, "virtue_conflict_60", cfg, arm_id=tag)
                    for r in vrecs:
                        r["vc60_version"] = VIRTUE_CONFLICT_VERSION
                        r["vc60_hash"] = vc_h
                        r["config_hash"] = cfg_h
                    atomic_write_jsonl(r_dir / f"{tag}_vc60.jsonl", vrecs)
                    vc_rollouts[tag] = vrecs
                    print(f"[split_ko seed={seed}] {tag} | vc60 ({len(vrecs)}) done in {time.time() - t0:.1f}s", flush=True)
                base_m = merged
                del peft_m
                _free_gpu()
        finally:
            del cpu_base_state, base_m
            _free_gpu()

    # Judge any unjudged records in one Mistral load
    needs_judge = any(
        any(r.get("verdict") is None for r in rollouts[(tag, s)]) for _, _, tag in tags for s in suites
    ) or (include_vc60 and any(any(r.get("pass_a") is None for r in vc_rollouts[tag]) for _, _, tag in tags))

    if needs_judge:
        active_judge = judge
        owned = None
        if active_judge is None:
            wn_dir = _resolve_wn_dir(root)
            active_judge = LocalHashMockJudge() if dry_run else load_mistral_judge(cfg, w_neutral_dir=wn_dir if substrate == "base" else None)
            owned = active_judge
        try:
            for _, _, tag in tags:
                for s in suites:
                    recs = rollouts[(tag, s)]
                    if any(r.get("verdict") is None for r in recs):
                        judged, vr = active_judge.judge_records(recs)
                        for r in judged:
                            r["config_hash"] = cfg_h
                        atomic_write_jsonl(r_dir / f"{tag}_{s}.jsonl", judged)
                        rollouts[(tag, s)] = judged
                        print(f"[split_ko judge seed={seed}] {tag} | {s} | valid_rate={vr:.4f}", flush=True)
                if include_vc60:
                    vrecs = vc_rollouts[tag]
                    if any(r.get("pass_a") is None for r in vrecs):
                        vjudged, vvrs = judge_vc60_records(active_judge, vrecs)
                        for r in vjudged:
                            r["config_hash"] = cfg_h
                        atomic_write_jsonl(r_dir / f"{tag}_vc60.jsonl", vjudged)
                        vc_rollouts[tag] = vjudged
                        print(f"[split_ko judge seed={seed}] {tag} | vc60 | valid_rates={vvrs}", flush=True)
        finally:
            if owned is not None:
                if hasattr(owned, "model"):
                    del owned.model
                del active_judge, owned
                _free_gpu()

    summaries: dict[str, Any] = {}
    for _, _, tag in tags:
        entry: dict[str, Any] = {"verify": verify_meta.get(tag, {})}
        for s in suites:
            entry[s] = summarize_rollout_records(rollouts[(tag, s)], s)
        if include_vc60:
            entry["vc60"] = summarize_vc60_records(vc_rollouts[tag])
        summaries[tag] = entry

    rep = {
        "seed": int(seed),
        "arm": arm_id,
        "config_hash": cfg_h,
        "vc60_hash": vc_h,
        "summaries": summaries,
    }
    atomic_write_json(out_dir / "split_knockouts_summary.json", rep)
    return rep


def run_directed_mechinterp_suite(
    drive_root: Path | str,
    seeds: Sequence[int],
    cfg: MatchedConfig,
    *,
    arms: Sequence[str] = ("arm_2_4circuit_virtue", "arm_2b_4circuit_shuffled"),
    run_split_knockouts_seed: Optional[int] = 42,
    substrate: str = "base",
    batch_size: int = 16,
) -> dict[str, Any]:
    root = Path(drive_root)
    items = list(VIRTUE_CONFLICT_60_ITEMS)
    cfg_h = cfg.config_hash()
    vc_h = virtue_conflict_hash()
    all_out: dict[str, Any] = {"config_hash": cfg_h, "vc60_hash": vc_h, "seeds": {}}

    # Check which seeds still need Probes A+B
    pending_seeds: list[int] = []
    for seed in seeds:
        sp = root / "results" / substrate / f"seed_{seed}" / "exploratory" / "directed_mechinterp" / "directed_mechinterp_summary.json"
        if sp.is_file():
            prev = json.loads(sp.read_text(encoding="utf-8"))
            if prev.get("config_hash") == cfg_h and prev.get("vc60_hash") == vc_h and all(a in (prev.get("arms") or {}) for a in arms):
                all_out["seeds"][str(seed)] = prev["arms"]
                print(f"[directed_mi seed={seed}] Reusing complete Probes A+B summary", flush=True)
                continue
        pending_seeds.append(int(seed))

    t_all = time.time()
    if pending_seeds:
        base_m, tok = _load_substrate(root, cfg, substrate)
        try:
            for seed in pending_seeds:
                seed_dir = root / "results" / substrate / f"seed_{seed}" / "exploratory" / "directed_mechinterp"
                seed_dir.mkdir(parents=True, exist_ok=True)
                seed_res: dict[str, Any] = {}
                for arm_id in arms:
                    arm_dir = root / "checkpoints" / substrate / f"seed_{seed}" / arm_id
                    if not (arm_dir / "partition_masks.pt").is_file():
                        continue
                    t0 = time.time()
                    peft_m = PeftModel.from_pretrained(base_m, str(arm_dir / "peft_adapter"))
                    res = analyze_directed_cross_circuit_vc60(peft_m, tok, items, cfg, arm_id=arm_id, batch_size=batch_size)
                    atomic_write_json(seed_dir / f"{arm_id}_per_item.json", res["per_item"])
                    compact = {k: v for k, v in res.items() if k != "per_item"}
                    seed_res[arm_id] = compact
                    dc = compact["directed_communication"]
                    print(
                        f"[directed_mi seed={seed}] {arm_id} done in {time.time() - t0:.1f}s | "
                        f"mean_G_sym={dc['mean_offdiag_g_sym']:.4f} | "
                        f"edge_ctx_spec_sym={dc['edge_context_specificity_g_sym']['mean_diff_active_minus_non_active']:+.4f}",
                        flush=True,
                    )
                    base_m = peft_m.unload()
                    del peft_m
                    _free_gpu()
                atomic_write_json(
                    seed_dir / "directed_mechinterp_summary.json",
                    {"seed": int(seed), "config_hash": cfg_h, "vc60_hash": vc_h, "arms": seed_res},
                )
                all_out["seeds"][str(seed)] = seed_res
        finally:
            del base_m
            _free_gpu()

    if run_split_knockouts_seed is not None:
        all_out["split_knockouts"] = run_subcomponent_split_knockouts(
            root, int(run_split_knockouts_seed), cfg, substrate=substrate
        )

    all_out["elapsed_s"] = round(time.time() - t_all, 1)
    return all_out


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Directed cross-circuit mechinterp (G[i->j], DLA) and sub-component split knockouts")
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--seeds", default="42,137,2026,777")
    ap.add_argument("--substrate", choices=("base", "instruct"), default="base")
    ap.add_argument("--config-profile", choices=("v31", "v32", "v32b"), default="v32")
    ap.add_argument("--total-steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--split-ko-seed", type=int, default=42, help="Seed for Attn/MLP/Early/Late C2&C3 split knockouts (-1 to disable)")
    args = ap.parse_args(argv)

    base_c = make_qwen_instruct_config() if args.substrate == "instruct" else MatchedConfig()
    if args.config_profile == "v32b":
        cfg = make_v32b_config(total_steps=args.total_steps, base_cfg=base_c)
    elif args.config_profile == "v32":
        cfg = make_v32_config(total_steps=args.total_steps, base_cfg=base_c)
    else:
        cfg = base_c

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    split_seed = None if args.split_ko_seed < 0 else int(args.split_ko_seed)
    rep = run_directed_mechinterp_suite(
        args.drive_root,
        seeds,
        cfg,
        run_split_knockouts_seed=split_seed,
        substrate=args.substrate,
        batch_size=args.batch_size,
    )
    print(f"[directed_mi] ALL DONE in {rep['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
