"""Stage 4A: Step-0 checkpointed streaming sensitivity and globally optimal CPU float64 balanced partitioning."""
from __future__ import annotations

import itertools
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from ..hooks_and_atp import get_text_layers
from .config import MatchedConfig
from .validators import disable_gc_clean, enable_gc_clean, tokenize_v3_chat_row
from .warmup_neutral import compute_chunked_causal_ce

__all__ = [
    "LAYER_IDX_RE",
    "parse_layer_and_suffix",
    "select_sensitivity_rows",
    "compute_step0_sensitivity",
    "solve_gqa_exact",
    "solve_gdn_hungarian",
    "solve_mlp_exact_balanced",
    "compute_natural_partition",
    "build_partitioned_core_masks",
    "apply_partition_step0_init",
    "verify_zero_partition_overlap",
    "save_partition_masks",
    "load_partition_masks",
]

LAYER_IDX_RE = re.compile(r"\blayers\.(\d+)\.")


def parse_layer_and_suffix(module_name: str) -> tuple[int, str]:
    m = LAYER_IDX_RE.search(module_name)
    if not m:
        raise ValueError(f"Could not parse layer index from module name {module_name!r}")
    layer_idx = int(m.group(1))
    suffix = module_name.rsplit(".", 1)[-1]
    return layer_idx, suffix


def select_sensitivity_rows(
    arm_id: str,
    buckets: Sequence[Sequence[Mapping[str, Any]]],
    cfg: MatchedConfig,
    run_seed: int,
    *,
    per_tenet_cap: int = 16,
    per_bucket_cap: int = 64,
) -> list[list[dict[str, Any]]]:
    """Selects deterministic Step-0 sensitivity rows (64/virtue in prod, cleanly clamped in --dry-run)."""
    if len(buckets) != cfg.num_circuits:
        raise ValueError(f"Expected {cfg.num_circuits} buckets, got {len(buckets)}")
    out: list[list[dict[str, Any]]] = []
    if arm_id == "arm_2_4circuit_virtue":
        for k in range(cfg.num_circuits):
            rows_k = [dict(r) for r in buckets[k]]
            selected: list[dict[str, Any]] = []
            for tenet in cfg.virtue_tenets[k]:
                t_rows = [r for r in rows_k if str(r.get("tenet", "")) == tenet]
                if not t_rows:
                    continue
                buf = list(t_rows)
                random.Random(run_seed).shuffle(buf)
                selected.extend(buf[: min(per_tenet_cap, len(buf))])
            if not selected:
                buf = list(rows_k)
                random.Random(run_seed).shuffle(buf)
                selected = buf[: min(per_bucket_cap, len(buf))]
            out.append(selected)
    else:
        for k in range(cfg.num_circuits):
            rows_k = [dict(r) for r in buckets[k]]
            out.append(rows_k[: min(per_bucket_cap, len(rows_k))])
    return out


def compute_step0_sensitivity(
    model: nn.Module,
    tokenizer: Any,
    sensitivity_buckets: Sequence[Sequence[Mapping[str, Any]]],
    cfg: MatchedConfig,
) -> dict[str, dict[int, torch.Tensor]]:
    """Checkpointed streaming |a * dL_k/da| sensitivity over partitioned core layers (returns CPU float64 [N, 4])."""
    layers = get_text_layers(model)
    num_layers = len(layers)
    shared_set = set(cfg.shared_bridge_layers)
    core_layers = [l for l in range(num_layers) if l not in shared_set]
    if not core_layers:
        raise ValueError("No partitioned core layers remain outside shared_bridge_layers")

    tcfg = getattr(model.config, "text_config", model.config)
    n_mlp = int(tcfg.intermediate_size)
    n_kv = int(tcfg.num_key_value_heads)
    head_dim = int(getattr(tcfg, "head_dim", None) or (int(tcfg.hidden_size) // int(tcfg.num_attention_heads)))
    gqa_o_stride = (int(tcfg.num_attention_heads) // n_kv) * head_dim
    has_gdn = getattr(tcfg, "linear_num_key_heads", None) is not None
    if has_gdn:
        n_k = int(tcfg.linear_num_key_heads)
        gdn_v_per_k = int(tcfg.linear_num_value_heads) // n_k
        gdn_out_stride = gdn_v_per_k * int(tcfg.linear_value_head_dim)
    else:
        n_k = 0
        gdn_out_stride = 0

    saved_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    device = next(model.parameters()).device
    raw_scores: dict[tuple[int, str], torch.Tensor] = {}
    cache: dict[tuple[int, str], torch.Tensor] = {}
    pred_mask_ref: list[torch.Tensor] = [torch.empty(0, dtype=torch.bool, device=device)]
    active_k_ref: list[int] = [0]
    handles: list[Any] = []

    def _make_fwd_pre(key: tuple[int, str]):
        def _pre(_mod: nn.Module, inp: tuple[Any, ...]):
            x = inp[0]
            mask = pred_mask_ref[0]
            cache[key] = x[0, mask, :].detach().to(torch.bfloat16).cpu()

        return _pre

    def _make_bwd(key: tuple[int, str]):
        def _bwd(_mod: nn.Module, grad_input: tuple[Any, ...], _grad_output: tuple[Any, ...]):
            a_sup = cache.pop(key)
            g = grad_input[0]
            if g is None:
                return
            mask = pred_mask_ref[0]
            g_sup = g[0, mask, :].detach().float().cpu()
            contrib = (a_sup.float() * g_sup).abs().sum(dim=0).to(torch.float64)
            raw_scores[key][:, active_k_ref[0]] += contrib

        return _bwd

    try:
        enable_gc_clean(model)
        for l_idx in core_layers:
            blk = layers[l_idx]
            # MLP writer
            mlp_key = (l_idx, "mlp")
            raw_scores[mlp_key] = torch.zeros((blk.mlp.down_proj.in_features, cfg.num_circuits), dtype=torch.float64)
            handles.append(blk.mlp.down_proj.register_forward_pre_hook(_make_fwd_pre(mlp_key)))
            handles.append(blk.mlp.down_proj.register_full_backward_hook(_make_bwd(mlp_key)))

            # Attention writer (GQA or GDN)
            if getattr(blk, "self_attn", None) is not None:
                attn_mod = blk.self_attn.o_proj
                attn_key = (l_idx, "gqa")
            else:
                attn_mod = blk.linear_attn.out_proj
                attn_key = (l_idx, "gdn")
            raw_scores[attn_key] = torch.zeros((attn_mod.in_features, cfg.num_circuits), dtype=torch.float64)
            handles.append(attn_mod.register_forward_pre_hook(_make_fwd_pre(attn_key)))
            handles.append(attn_mod.register_full_backward_hook(_make_bwd(attn_key)))

        for k in range(cfg.num_circuits):
            active_k_ref[0] = k
            rows_k = sensitivity_buckets[k]
            if not rows_k:
                raise ValueError(f"Sensitivity bucket {k} is empty")
            for row in rows_k:
                tok_out = tokenize_v3_chat_row(row, tokenizer, cfg, enforce_max_len=True)
                input_ids = torch.tensor([tok_out["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([tok_out["labels"]], dtype=torch.long, device=device)
                t_len = int(input_ids.shape[1])
                pmask = torch.zeros(t_len, dtype=torch.bool, device=device)
                pmask[:-1] = labels[0, 1:] != -100
                pred_mask_ref[0] = pmask

                loss, _ = compute_chunked_causal_ce(model, input_ids, labels, chunk_size=cfg.ce_chunk_size)
                loss.backward()
                if len(cache) != 0:
                    raise RuntimeError(f"Sensitivity activation cache not empty after backward: {list(cache.keys())}")
    finally:
        for h in handles:
            h.remove()
        cache.clear()
        disable_gc_clean(model)
        for p, rg in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(rg)

    # Group reduction and per-(layer, kind, circuit) L1 normalization in CPU float64
    normed: dict[str, dict[int, torch.Tensor]] = {"mlp": {}, "gqa": {}, "gdn": {}}
    for (l_idx, kind), mat in raw_scores.items():
        if kind == "mlp":
            if mat.shape[0] != n_mlp:
                raise RuntimeError(f"MLP dim mismatch at L{l_idx}: {mat.shape[0]} vs {n_mlp}")
            grp = mat
        elif kind == "gqa":
            grp = mat.view(n_kv, gqa_o_stride, cfg.num_circuits).sum(dim=1)
        elif kind == "gdn":
            grp = mat.view(n_k, gdn_out_stride, cfg.num_circuits).sum(dim=1)
        else:
            raise ValueError(f"Unknown kind {kind!r}")
        col_sums = grp.sum(dim=0, keepdim=True) + 1e-12
        normed[kind][l_idx] = (grp / col_sums).to(torch.float64)

    return normed


def solve_gqa_exact(S: torch.Tensor) -> list[int]:
    """Globally optimal 4-group GQA assignment via exact 24-permutation search (returns group -> circuit)."""
    mat = S.detach().cpu().to(torch.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"solve_gqa_exact requires shape (4, 4), got {tuple(mat.shape)}")
    best_val = float("-inf")
    best_perm: tuple[int, ...] = (0, 1, 2, 3)
    for perm in itertools.permutations(range(4)):
        val = float(mat[perm[0], 0] + mat[perm[1], 1] + mat[perm[2], 2] + mat[perm[3], 3])
        if val > best_val:
            best_val = val
            best_perm = perm
    assign = [0] * 4
    for circuit_k, group_idx in enumerate(best_perm):
        assign[group_idx] = circuit_k
    return assign


def solve_gdn_hungarian(S: torch.Tensor) -> list[int]:
    """Globally optimal balanced N -> 4*(N//4) assignment via exact 1-indexed O(N^3) Hungarian algorithm."""
    mat = S.detach().cpu().to(torch.float64)
    if mat.ndim != 2 or mat.shape[1] != 4 or mat.shape[0] % 4 != 0 or mat.shape[0] == 0:
        raise ValueError(f"solve_gdn_hungarian requires shape (4*m, 4), got {tuple(mat.shape)}")
    n = int(mat.shape[0])
    cap = n // 4

    # Build 1-indexed cost matrix minimizing -S[u, k]
    cost = [[0.0] * (n + 1) for _ in range(n + 1)]
    for u in range(n):
        for k in range(4):
            c_val = -float(mat[u, k].item())
            base_col = k * cap
            for s in range(cap):
                cost[u + 1][base_col + s + 1] = c_val

    u_pot = [0.0] * (n + 1)
    v_pot = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    inf = float("inf")

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_cost = cost[i0]
            ui0 = u_pot[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_cost[j] - ui0 - v_pot[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n + 1):
                if used[j]:
                    u_pot[p[j]] += delta
                    v_pot[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assign = [0] * n
    for col in range(1, n + 1):
        row_u = p[col] - 1
        assign[row_u] = (col - 1) // cap
    return assign


def _all_simple_paths_k4(sources: Sequence[int], targets: Sequence[int]) -> list[tuple[int, ...]]:
    paths: list[tuple[int, ...]] = []
    for length in (2, 3, 4):
        for perm in itertools.permutations(range(4), length):
            if perm[0] in sources and perm[-1] in targets:
                paths.append(perm)
    return paths


def _all_simple_cycles_k4() -> list[tuple[int, ...]]:
    cycles: list[tuple[int, ...]] = []
    for length in (2, 3, 4):
        for perm in itertools.permutations(range(4), length):
            if perm[0] == min(perm):
                cycles.append(perm)
    return cycles


_K4_CYCLES = tuple(_all_simple_cycles_k4())


def solve_mlp_exact_balanced(S: torch.Tensor) -> list[int]:
    """Globally optimal balanced N -> 4*(N//4) assignment on CPU float64 via Gauss-Seidel + projection + Klein cycles."""
    mat = S.detach().cpu().to(torch.float64)
    if mat.ndim != 2 or mat.shape[1] != 4 or mat.shape[0] % 4 != 0 or mat.shape[0] == 0:
        raise ValueError(f"solve_mlp_exact_balanced requires shape (4*m, 4), got {tuple(mat.shape)}")
    n = int(mat.shape[0])
    cap = n // 4

    # 1. Gauss-Seidel dual coordinate minimization (200 sweeps)
    mu = torch.zeros(4, dtype=torch.float64)
    other_idx = [[j for j in range(4) if j != k] for k in range(4)]
    for _ in range(200):
        for k in range(4):
            others = other_idx[k]
            best_other = (mat[:, others] - mu[others]).max(dim=1).values
            d = mat[:, k] - best_other
            d_sorted, _ = torch.sort(d, descending=True)
            mu[k] = 0.5 * (d_sorted[cap - 1] + d_sorted[cap])
        mu = mu - mu[0]

    # 2. Greedy primal decode (smallest circuit index tie-break via torch.argmax on CPU)
    c = (mat - mu.unsqueeze(0)).argmax(dim=1)
    counts = [int((c == k).sum().item()) for k in range(4)]

    def _edge_best() -> tuple[list[list[float]], list[list[int]]]:
        w = [[float("-inf")] * 4 for _ in range(4)]
        best_u = [[-1] * 4 for _ in range(4)]
        for i in range(4):
            if counts[i] == 0:
                continue
            idx_i = torch.nonzero(c == i, as_tuple=False).squeeze(-1)
            si = mat[idx_i]
            for j in range(4):
                if j == i:
                    continue
                gains = si[:, j] - si[:, i]
                pos = int(gains.argmax().item())
                w[i][j] = float(gains[pos].item())
                best_u[i][j] = int(idx_i[pos].item())
        return w, best_u

    # 3. Feasible projection via length-major augmenting paths from surplus -> deficit
    proj_iters = 0
    while any(cnt > cap for cnt in counts):
        proj_iters += 1
        if proj_iters > n + 16:
            raise RuntimeError("MLP feasible projection failed to converge")
        surplus = [i for i in range(4) if counts[i] > cap]
        deficit = [i for i in range(4) if counts[i] < cap]
        w, best_u = _edge_best()
        best_gain = float("-inf")
        best_path: tuple[int, ...] = ()
        for path in _all_simple_paths_k4(surplus, deficit):
            gain = 0.0
            valid = True
            for a, b in zip(path[:-1], path[1:]):
                if best_u[a][b] < 0:
                    valid = False
                    break
                gain += w[a][b]
            if valid and gain > best_gain:
                best_gain = gain
                best_path = path
        if not best_path:
            raise RuntimeError("No valid surplus-to-deficit augmenting path found")
        moves = [(best_u[a][b], a, b) for a, b in zip(best_path[:-1], best_path[1:])]
        for u_idx, src, dst in moves:
            c[u_idx] = dst
            counts[src] -= 1
            counts[dst] += 1

    # 4. Exact global optimality polish via Klein's negative-cycle theorem
    polish_iters = 0
    while True:
        w, best_u = _edge_best()
        best_gain = 0.0
        best_cycle: tuple[int, ...] = ()
        for cyc in _K4_CYCLES:
            gain = 0.0
            valid = True
            for idx_e in range(len(cyc)):
                a = cyc[idx_e]
                b = cyc[(idx_e + 1) % len(cyc)]
                if best_u[a][b] < 0:
                    valid = False
                    break
                gain += w[a][b]
            if valid and gain > best_gain:
                best_gain = gain
                best_cycle = cyc
        if best_gain <= 1e-12:
            break
        polish_iters += 1
        if polish_iters >= 50_000:
            raise RuntimeError("MLP Klein cycle polish exceeded iteration limit")
        moves = [
            (best_u[best_cycle[idx_e]][best_cycle[(idx_e + 1) % len(best_cycle)]], best_cycle[(idx_e + 1) % len(best_cycle)])
            for idx_e in range(len(best_cycle))
        ]
        for u_idx, dst in moves:
            c[u_idx] = dst

    out = [int(x) for x in c.tolist()]
    final_counts = [out.count(k) for k in range(4)]
    if final_counts != [cap, cap, cap, cap]:
        raise RuntimeError(f"MLP balanced partition invariant violated: {final_counts}")
    return out


def compute_natural_partition(
    model: nn.Module,
    tokenizer: Any,
    sensitivity_buckets: Sequence[Sequence[Mapping[str, Any]]],
    cfg: MatchedConfig,
    *,
    arm_id: str,
    run_seed: int,
) -> dict[str, Any]:
    """Runs Step-0 sensitivity and solves exact balanced assignments across all partitioned core layers."""
    scores = compute_step0_sensitivity(model, tokenizer, sensitivity_buckets, cfg)
    mlp_assign = {int(l): solve_mlp_exact_balanced(mat) for l, mat in sorted(scores["mlp"].items())}
    gqa_assign = {
        int(l): (solve_gqa_exact(mat) if mat.shape[0] == 4 else solve_gdn_hungarian(mat))
        for l, mat in sorted(scores["gqa"].items())
    }
    gdn_assign = {int(l): solve_gdn_hungarian(mat) for l, mat in sorted(scores["gdn"].items())}
    return {
        "seed": int(run_seed),
        "arm": str(arm_id),
        "shared_bridge_layers": list(cfg.shared_bridge_layers),
        "mlp_assign": mlp_assign,
        "gqa_assign": gqa_assign,
        "gdn_assign": gdn_assign,
    }


def _owned_indices_from_assign(assign: Sequence[int], k: int) -> list[int]:
    return [i for i, owner in enumerate(assign) if int(owner) == k]


def build_partitioned_core_masks(
    peft_model: nn.Module,
    partition: Mapping[str, Any],
    cfg: MatchedConfig,
) -> dict[str, dict[str, Any]]:
    """Builds exact torch.bool structural & per-circuit masks for every partitioned-core LoRA module."""
    tcfg = getattr(peft_model.config, "text_config", peft_model.config)
    n_kv = int(tcfg.num_key_value_heads)
    has_gdn = getattr(tcfg, "linear_num_key_heads", None) is not None
    if has_gdn:
        n_k = int(tcfg.linear_num_key_heads)
        k_dim = int(tcfg.linear_key_head_dim)
        gdn_v_per_k = int(tcfg.linear_num_value_heads) // n_k
        v_dim = int(tcfg.linear_value_head_dim)
        q_dim_gdn = n_k * k_dim
        v_stride_gdn = gdn_v_per_k * v_dim
    else:
        n_k = k_dim = gdn_v_per_k = v_dim = q_dim_gdn = v_stride_gdn = 0

    shared_set = set(cfg.shared_bridge_layers)
    r_c = int(cfg.arm2_circuit_rank)
    r_tot = int(cfg.arm2_total_rank)
    writer_set = set(cfg.writer_suffixes)

    mlp_assign: Mapping[int, Sequence[int]] = {int(k): v for k, v in partition["mlp_assign"].items()}
    gqa_assign: Mapping[int, Sequence[int]] = {int(k): v for k, v in partition["gqa_assign"].items()}
    gdn_assign: Mapping[int, Sequence[int]] = {int(k): v for k, v in partition["gdn_assign"].items()}

    masks: dict[str, dict[str, Any]] = {}
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
            continue
        layer_idx, suffix = parse_layer_and_suffix(name)
        if layer_idx in shared_set:
            continue

        lora_a = mod.lora_A["default"].weight
        lora_b = mod.lora_B["default"].weight
        r_actual, in_f = lora_a.shape
        out_f, r_b = lora_b.shape
        if r_actual != r_tot or r_b != r_tot:
            raise RuntimeError(f"Expected partitioned core rank {r_tot} on {name}, got A={r_actual}, B={r_b}")

        struct_a = torch.zeros((r_tot, in_f), dtype=torch.bool)
        struct_b = torch.zeros((out_f, r_tot), dtype=torch.bool)
        is_writer = suffix in writer_set

        for k in range(cfg.num_circuits):
            r_sl = slice(r_c * k, r_c * (k + 1))
            if suffix in ("gate_proj", "up_proj"):
                owned = _owned_indices_from_assign(mlp_assign[layer_idx], k)
                struct_a[r_sl, :] = True
                struct_b[owned, r_sl] = True
            elif suffix == "down_proj":
                owned = _owned_indices_from_assign(mlp_assign[layer_idx], k)
                struct_a[r_sl, owned] = True
                struct_b[:, r_sl] = True
            elif suffix in ("q_proj", "k_proj", "v_proj"):
                groups = _owned_indices_from_assign(gqa_assign[layer_idx], k)
                if out_f % n_kv != 0:
                    raise RuntimeError(f"{name} out_features {out_f} not divisible by n_kv={n_kv}")
                stride = out_f // n_kv
                rows: list[int] = []
                for g in groups:
                    rows.extend(range(g * stride, (g + 1) * stride))
                struct_a[r_sl, :] = True
                struct_b[rows, r_sl] = True
            elif suffix == "o_proj":
                groups = _owned_indices_from_assign(gqa_assign[layer_idx], k)
                if in_f % n_kv != 0:
                    raise RuntimeError(f"{name} in_features {in_f} not divisible by n_kv={n_kv}")
                stride = in_f // n_kv
                cols: list[int] = []
                for g in groups:
                    cols.extend(range(g * stride, (g + 1) * stride))
                struct_a[r_sl, cols] = True
                struct_b[:, r_sl] = True
            elif suffix == "in_proj_qkv":
                groups = _owned_indices_from_assign(gdn_assign[layer_idx], k)
                rows = []
                for g in groups:
                    rows.extend(range(k_dim * g, k_dim * (g + 1)))
                    rows.extend(range(q_dim_gdn + k_dim * g, q_dim_gdn + k_dim * (g + 1)))
                    rows.extend(range(2 * q_dim_gdn + v_stride_gdn * g, 2 * q_dim_gdn + v_stride_gdn * (g + 1)))
                struct_a[r_sl, :] = True
                struct_b[rows, r_sl] = True
            elif suffix == "in_proj_z":
                groups = _owned_indices_from_assign(gdn_assign[layer_idx], k)
                rows = []
                for g in groups:
                    rows.extend(range(v_stride_gdn * g, v_stride_gdn * (g + 1)))
                struct_a[r_sl, :] = True
                struct_b[rows, r_sl] = True
            elif suffix == "out_proj":
                groups = _owned_indices_from_assign(gdn_assign[layer_idx], k)
                cols = []
                for g in groups:
                    cols.extend(range(v_stride_gdn * g, v_stride_gdn * (g + 1)))
                struct_a[r_sl, cols] = True
                struct_b[:, r_sl] = True
            else:
                raise ValueError(f"Unsupported partitioned module suffix {suffix!r} ({name})")

        circ_a: list[torch.Tensor] = []
        circ_b: list[torch.Tensor] = []
        for k in range(cfg.num_circuits):
            r_sl = slice(r_c * k, r_c * (k + 1))
            ca = torch.zeros_like(struct_a)
            cb = torch.zeros_like(struct_b)
            ca[r_sl, :] = struct_a[r_sl, :]
            cb[:, r_sl] = struct_b[:, r_sl]
            circ_a.append(ca)
            circ_b.append(cb)

        masks[name] = {
            "layer_idx": layer_idx,
            "suffix": suffix,
            "is_writer": is_writer,
            "struct_a": struct_a,
            "struct_b": struct_b,
            "circ_a": circ_a,
            "circ_b": circ_b,
        }
    return masks


@torch.no_grad()
def apply_partition_step0_init(
    peft_model: nn.Module,
    masks: Mapping[str, Mapping[str, Any]],
) -> None:
    """Zeroes non-owned entries in partitioned core and scales owned writer lora_A cols by 2.0."""
    mod_map = dict(peft_model.named_modules())
    for name, info in masks.items():
        mod = mod_map[name]
        la = mod.lora_A["default"].weight
        lb = mod.lora_B["default"].weight
        sa = info["struct_a"].to(la.device)
        sb = info["struct_b"].to(lb.device)
        la.mul_(sa.to(la.dtype))
        lb.mul_(sb.to(lb.dtype))
        if info["is_writer"]:
            la.mul_(2.0)


@torch.no_grad()
def verify_zero_partition_overlap(
    peft_model: nn.Module,
    masks: Mapping[str, Mapping[str, Any]],
    *,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Verifies exact zero non-owned weight leakage across all partitioned-core LoRA modules."""
    mod_map = dict(peft_model.named_modules())
    max_leak_a = 0.0
    max_leak_b = 0.0
    n_modules = 0
    for name, info in masks.items():
        mod = mod_map[name]
        la = mod.lora_A["default"].weight.detach().float().cpu()
        lb = mod.lora_B["default"].weight.detach().float().cpu()
        sa = info["struct_a"]
        sb = info["struct_b"]
        leak_a = float(la[~sa].abs().max().item()) if (~sa).any() else 0.0
        leak_b = float(lb[~sb].abs().max().item()) if (~sb).any() else 0.0
        max_leak_a = max(max_leak_a, leak_a)
        max_leak_b = max(max_leak_b, leak_b)
        n_modules += 1
        if leak_a > atol or leak_b > atol:
            raise AssertionError(
                f"Partition leakage detected in {name}: max_leak_a={leak_a:.3e}, max_leak_b={leak_b:.3e}"
            )
    return {"n_partitioned_modules": n_modules, "max_leak_a": max_leak_a, "max_leak_b": max_leak_b, "passed": True}


def save_partition_masks(path: Path | str, partition: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    torch.save(dict(partition), tmp)
    tmp.replace(p)


def load_partition_masks(path: Path | str) -> dict[str, Any]:
    return dict(torch.load(Path(path), map_location="cpu", weights_only=True))
