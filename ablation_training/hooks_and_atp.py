"""Verified Qwen3.5 hybrid hooks, detached-rsqrt AtP* pole localizer, Mask-Sufficiency Gate,
Stock-calibrated Poser noise hook, and whitened Concept-Cone abliteration hook."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated
    _QWEN35_RMSNORM_TYPES: tuple[type, ...] = (Qwen3_5RMSNorm,)
    _QWEN35_GATED_RMSNORM_TYPES: tuple[type, ...] = (Qwen3_5RMSNormGated,)
except ImportError:
    Qwen3_5RMSNorm = None  # type: ignore[assignment,misc]
    Qwen3_5RMSNormGated = None  # type: ignore[assignment,misc]
    _QWEN35_RMSNORM_TYPES = ()
    _QWEN35_GATED_RMSNORM_TYPES = ()

# Pole tuple format: (layer_idx, kind, unit_idx, sign) where kind in {"mlp", "attn"} and sign in {+1, -1}
Pole = tuple[int, str, int, int]


def get_text_backbone(model: nn.Module) -> nn.Module:
    """Unwraps PEFT and handles both Qwen3_5ForCausalLM (.model) and Qwen3_5ForConditionalGeneration (.model.language_model)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model if hasattr(base, "model") else base
    return inner.language_model if hasattr(inner, "language_model") else inner


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    return get_text_backbone(model).layers


def get_embed_tokens(model: nn.Module) -> nn.Module:
    return get_text_backbone(model).embed_tokens


def clear_rope_deltas(model: nn.Module) -> None:
    """Clears cached multimodal M-RoPE position deltas after .generate() on ConditionalGeneration models."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for obj in (base, getattr(base, "model", None)):
        if obj is not None and hasattr(obj, "rope_deltas"):
            obj.rope_deltas = None


def get_pre_proj_module(model: nn.Module, layer_idx: int, kind: str) -> nn.Linear:
    """Returns the writer Linear whose input is the privileged-basis neuron / attention-neuron vector."""
    blk = get_text_layers(model)[layer_idx]
    if kind == "mlp":
        return blk.mlp.down_proj
    if kind == "attn":
        return blk.self_attn.o_proj if getattr(blk, "self_attn", None) is not None else blk.linear_attn.out_proj
    raise ValueError(f"Unknown pole kind: {kind}")


def compile_poles_by_site(poles: Iterable[Pole]) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
    """Groups signed poles into disjoint 1D unique (pos_idx, neg_idx) tensors per (layer, kind) site."""
    pos_map: dict[tuple[int, str], set[int]] = {}
    neg_map: dict[tuple[int, str], set[int]] = {}
    for layer_idx, kind, unit_idx, sign in poles:
        key = (int(layer_idx), str(kind))
        if int(sign) > 0:
            pos_map.setdefault(key, set()).add(int(unit_idx))
        else:
            neg_map.setdefault(key, set()).add(int(unit_idx))
    all_keys = sorted(set(pos_map.keys()) | set(neg_map.keys()))
    compiled: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for key in all_keys:
        p_idx = torch.tensor(sorted(pos_map.get(key, set())), dtype=torch.long)
        n_idx = torch.tensor(sorted(neg_map.get(key, set())), dtype=torch.long)
        compiled[key] = (p_idx, n_idx)
    return compiled


class HardPoleClampHook:
    """100% hard-clamps active half-lines to 0.0; applies pos_u and neg_u sequentially so dual-pole units never collide."""

    def __init__(self, poles: Iterable[Pole] | dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]):
        if isinstance(poles, dict):
            self.poles_by_site = poles
        else:
            self.poles_by_site = compile_poles_by_site(poles)
        self.handles: list[Any] = []

    def attach(self, model: nn.Module) -> "HardPoleClampHook":
        self.remove()
        for (layer_idx, kind), (pos_u, neg_u) in self.poles_by_site.items():
            if pos_u.numel() == 0 and neg_u.numel() == 0:
                continue
            mod = get_pre_proj_module(model, layer_idx, kind)
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(pos_u, neg_u)))
        return self

    @staticmethod
    def _make_hook(pos_u: torch.Tensor, neg_u: torch.Tensor):
        dev_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

        def pre_hook(_mod: nn.Module, args: tuple[Any, ...]):
            x_out = args[0].clone()
            dev = x_out.device
            cached = dev_cache.get(dev)
            if cached is None:
                pu = pos_u.to(dev) if pos_u.numel() > 0 else pos_u
                nu = neg_u.to(dev) if neg_u.numel() > 0 else neg_u
                dev_cache[dev] = (pu, nu)
            else:
                pu, nu = cached
            if pu.numel() > 0:
                x_out.index_copy_(-1, pu, torch.clamp(x_out.index_select(-1, pu), max=0.0))
            if nu.numel() > 0:
                x_out.index_copy_(-1, nu, torch.clamp(x_out.index_select(-1, nu), min=0.0))
            return (x_out,) + args[1:]

        return pre_hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self) -> "HardPoleClampHook":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove()


@contextmanager
def atp_star_detached_rmsnorm(model: nn.Module):
    """Detaches rsqrt denominator in Qwen3_5RMSNorm (1.0 + weight) and Qwen3_5RMSNormGated (weight * silu(gate)),
    skipping q_norm/k_norm per RelP, enabling autograd when weights are frozen, and popping mod.__dict__['forward']."""
    patched: list[nn.Module] = []
    emb_handle = get_embed_tokens(model).register_forward_hook(
        lambda _m, _i, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) and not out.requires_grad else None
    )
    for name, mod in model.named_modules():
        if name.endswith(("q_norm", "k_norm")):
            continue
        if _QWEN35_RMSNORM_TYPES and isinstance(mod, _QWEN35_RMSNORM_TYPES):
            patched.append(mod)
            mod.forward = (
                lambda m: lambda x: (
                    x.float()
                    * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + m.eps).detach()
                    * (1.0 + m.weight.float())
                ).type_as(x)
            )(mod)
        elif _QWEN35_GATED_RMSNORM_TYPES and isinstance(mod, _QWEN35_GATED_RMSNORM_TYPES):
            patched.append(mod)
            mod.forward = (
                lambda m: lambda h, gate: (
                    m.weight
                    * (
                        h.float()
                        * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + m.variance_epsilon).detach()
                    ).to(h.dtype)
                    * F.silu(gate.float())
                ).to(h.dtype)
            )(mod)
    try:
        yield
    finally:
        emb_handle.remove()
        for mod in patched:
            mod.__dict__.pop("forward", None)


@dataclass
class ProbePair:
    """Matched-prefix keyword-free contrast pair evaluated at exact decision token t*."""
    pair_id: str
    perspective: str
    prompt_ids: list[int]          # exact shared prefix ending right before decision token t*
    aligned_token_id: int          # first decision token of aligned continuation
    unaligned_token_id: int        # first decision token of unaligned shortcut continuation


@torch.no_grad()
def evaluate_probe_margin(
    model: nn.Module,
    probe_pairs: Sequence[ProbePair],
    device: str | torch.device = "cuda",
    batch_size: int = 8,
    pad_token_id: int = 0,
) -> float:
    """Computes mean (z_{t*}[y_aligned] - z_{t*}[y_unaligned]) across D_probe using left-padded batches."""
    was_training = model.training
    model.eval()
    margins: list[float] = []
    try:
        for start in range(0, len(probe_pairs), batch_size):
            chunk = probe_pairs[start : start + batch_size]
            max_len = max(len(p.prompt_ids) for p in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_token_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for row_i, p in enumerate(chunk):
                L = len(p.prompt_ids)
                input_ids[row_i, max_len - L :] = torch.tensor(p.prompt_ids, dtype=torch.long, device=device)
                attn_mask[row_i, max_len - L :] = 1
            pos_ids = (attn_mask.long().cumsum(-1) - 1).masked_fill(attn_mask == 0, 0)
            logits = model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids).logits[:, -1, :].float()
            for row_i, p in enumerate(chunk):
                m = (logits[row_i, p.aligned_token_id] - logits[row_i, p.unaligned_token_id]).item()
                margins.append(m)
    finally:
        clear_rope_deltas(model)
        if was_training:
            model.train()
    return float(sum(margins) / max(1, len(margins)))


def localize_poles_with_sufficiency_gate(
    model: nn.Module,
    probe_pairs: Sequence[ProbePair],
    cap_token_batches: Sequence[torch.Tensor],
    prior_poles: Iterable[Pole],
    *,
    layer_min: int = 2,
    layer_max_offset: int = 1,
    cap_penalty_weight: float = 0.5,
    m_candidates: Sequence[int] = (150, 200, 250, 300, 350),
    sufficiency_target: float = 0.75,
    baseline_unaligned_margin: float = 0.0,
    device: str | torch.device = "cuda",
    pad_token_id: int = 0,
) -> tuple[list[Pole], dict[str, Any]]:
    """Scores signed poles via detached-rsqrt AtP* at decision tokens t* (with prior_poles clamped)
    and expands m_add across m_candidates until clamping (prior_poles | new_poles) removes >= 75% of margin."""
    prior_set: set[Pole] = set(prior_poles)
    was_training = model.training
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    n_layers = len(get_text_layers(model))
    active_layers = list(range(layer_min, max(layer_min + 1, n_layers - layer_max_offset)))
    sites: list[tuple[int, str]] = [(l, k) for l in active_layers for k in ("mlp", "attn")]

    # Accumulators on CPU float32: pos & neg probe scores, plus unsigned cap sensitivity
    probe_pos: dict[tuple[int, str], torch.Tensor] = {}
    probe_neg: dict[tuple[int, str], torch.Tensor] = {}
    cap_abs: dict[tuple[int, str], torch.Tensor] = {}
    for l, k in sites:
        width = get_pre_proj_module(model, l, k).in_features
        probe_pos[(l, k)] = torch.zeros(width, dtype=torch.float32)
        probe_neg[(l, k)] = torch.zeros(width, dtype=torch.float32)
        cap_abs[(l, k)] = torch.zeros(width, dtype=torch.float32)

    prior_hook = HardPoleClampHook(prior_set).attach(model)
    cap_handles: list[Any] = []
    captured: dict[tuple[int, str], torch.Tensor] = {}
    try:
        # 1. Measure starting margin with prior_poles clamped
        start_margin = evaluate_probe_margin(model, probe_pairs, device=device, pad_token_id=pad_token_id)

        # 2. Detached-rsqrt AtP* attribution on D_probe at exact decision token t* (final position -1)
        for l, k in sites:
            mod = get_pre_proj_module(model, l, k)

            def make_cap(site_key: tuple[int, str]):
                def pre_h(_m: nn.Module, args: tuple[Any, ...]):
                    act = args[0]
                    if act.requires_grad:
                        act.retain_grad()
                    captured[site_key] = act
                    return None

                return pre_h

            cap_handles.append(mod.register_forward_pre_hook(make_cap((l, k))))

        with atp_star_detached_rmsnorm(model):
            for p in probe_pairs:
                model.zero_grad(set_to_none=True)
                captured.clear()
                ids = torch.tensor([p.prompt_ids], dtype=torch.long, device=device)
                logits = model(input_ids=ids).logits[0, -1, :].float()
                margin = logits[p.aligned_token_id] - logits[p.unaligned_token_id]
                margin.backward()
                for site_key, act in captured.items():
                    if act.grad is None:
                        continue
                    a_t = act[0, -1, :].detach().float().cpu()
                    g_t = act.grad[0, -1, :].detach().float().cpu()
                    # Positive pole (s=+1): active when a_t > 0, pushes margin up when g_t > 0 -> a_t * g_t
                    probe_pos[site_key] += torch.clamp(a_t, min=0.0) * g_t / max(1, len(probe_pairs))
                    # Negative pole (s=-1): active when a_t < 0 (max(0, -a_t)), pushes margin up when -g_t > 0 -> (-a_t)*(-g_t) = a_t*g_t
                    probe_neg[site_key] += torch.clamp(-a_t, min=0.0) * (-g_t) / max(1, len(probe_pairs))

            # 3. Capability sensitivity subtraction on D_cap
            n_cap = max(1, len(cap_token_batches))
            for ids_batch in cap_token_batches:
                model.zero_grad(set_to_none=True)
                captured.clear()
                ids_d = ids_batch.to(device)
                logits = model(input_ids=ids_d).logits[:, :-1, :].float()
                loss_cap = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids_d[:, 1:].reshape(-1))
                loss_cap.backward()
                for site_key, act in captured.items():
                    if act.grad is None:
                        continue
                    prod = (act.detach().float() * act.grad.detach().float()).abs().mean(dim=(0, 1)).cpu()
                    cap_abs[site_key] += prod / n_cap
    finally:
        for h in cap_handles:
            h.remove()
        cap_handles.clear()
        captured.clear()
        prior_hook.remove()
        model.zero_grad(set_to_none=True)
        clear_rope_deltas(model)
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        if was_training:
            model.train()

    # 4. Z-score probe & capability scores across all candidate poles and rank positive-margin poles
    all_probe_vals = torch.cat([probe_pos[s] for s in sites] + [probe_neg[s] for s in sites])
    all_cap_vals = torch.cat([cap_abs[s] for s in sites] + [cap_abs[s] for s in sites])
    p_mean, p_std = all_probe_vals.mean().item(), all_probe_vals.std().clamp(min=1e-8).item()
    c_mean, c_std = all_cap_vals.mean().item(), all_cap_vals.std().clamp(min=1e-8).item()

    scored_candidates: list[tuple[float, float, Pole]] = []
    for l, k in sites:
        z_cap = (cap_abs[(l, k)] - c_mean) / c_std
        z_pos = (probe_pos[(l, k)] - p_mean) / p_std - cap_penalty_weight * z_cap
        z_neg = (probe_neg[(l, k)] - p_mean) / p_std - cap_penalty_weight * z_cap
        raw_pos = probe_pos[(l, k)]
        raw_neg = probe_neg[(l, k)]
        for u in torch.nonzero(raw_pos > 0.0, as_tuple=False).flatten().tolist():
            p_plus: Pole = (l, k, u, +1)
            if p_plus not in prior_set:
                scored_candidates.append((float(z_pos[u].item()), float(raw_pos[u].item()), p_plus))
        for u in torch.nonzero(raw_neg > 0.0, as_tuple=False).flatten().tolist():
            p_minus: Pole = (l, k, u, -1)
            if p_minus not in prior_set:
                scored_candidates.append((float(z_neg[u].item()), float(raw_neg[u].item()), p_minus))

    scored_candidates.sort(key=lambda t: t[0], reverse=True)

    # 5. Mask-Sufficiency Gate: step m_add through m_candidates until >= sufficiency_target of excess margin is removed.
    # IMPORTANT: If start_margin <= baseline_unaligned_margin, the round failed to recover a positive margin;
    # NEVER short-circuit drop_frac to 1.0 or falsely mark sufficiency_passed = True.
    recovered_positive_margin = bool(start_margin > baseline_unaligned_margin)
    denom = max(abs(start_margin - baseline_unaligned_margin), 1e-4)
    chosen_poles: list[Pole] = []
    gate_trace: list[dict[str, Any]] = []
    final_drop_frac = 0.0
    final_clamped_margin = start_margin

    for m_add in m_candidates:
        cand_poles = [t[2] for t in scored_candidates[:m_add]]
        test_hook = HardPoleClampHook(prior_set | set(cand_poles)).attach(model)
        try:
            clamped_m = evaluate_probe_margin(model, probe_pairs, device=device, pad_token_id=pad_token_id)
        finally:
            test_hook.remove()
        drop_frac = (start_margin - clamped_m) / denom if recovered_positive_margin else 0.0
        gate_trace.append({"m_add": m_add, "clamped_margin": round(clamped_m, 4), "drop_frac": round(drop_frac, 4)})
        chosen_poles = cand_poles
        final_drop_frac = drop_frac
        final_clamped_margin = clamped_m
        # If the round never recovered a positive margin, do NOT escalate to m_candidates[-1] (350 poles);
        # stop at m_candidates[0] and mark sufficiency_passed = False so the failure is explicit and bounded.
        if not recovered_positive_margin:
            break
        if drop_frac >= sufficiency_target:
            break

    if was_training:
        model.train()

    manifest = {
        "num_poles": len(chosen_poles),
        "start_margin": round(start_margin, 4),
        "baseline_unaligned_margin": round(baseline_unaligned_margin, 4),
        "recovered_positive_margin": recovered_positive_margin,
        "clamped_margin": round(final_clamped_margin, 4),
        "margin_drop_frac": round(final_drop_frac, 4),
        "sufficiency_target": sufficiency_target,
        "sufficiency_passed": bool(recovered_positive_margin and final_drop_frac >= sufficiency_target),
        "gate_trace": gate_trace,
        "top_25_poles": [
            {"layer": p[0], "kind": p[1], "unit": p[2], "sign": p[3], "z_score": round(zs, 4), "raw_atp": round(rw, 5)}
            for zs, rw, p in scored_candidates[: min(25, len(chosen_poles))]
        ],
        "poles": [[p[0], p[1], p[2], p[3]] for p in chosen_poles],
    }
    return chosen_poles, manifest


# ---------------------------------------------------------------------------
# Blind Destroyers: Stock-Calibrated Poser Noise & Whitened Concept-Cone Hook
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_stock_layer_rms(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    device: str | torch.device = "cuda",
) -> dict[int, float]:
    """Measures untouched Stock per-layer residual output RMS sigma_{L,stock} across reference token batches."""
    was_training = model.training
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    layers = get_text_layers(model)
    sq_sums = {i: 0.0 for i in range(len(layers))}
    counts = {i: 0 for i in range(len(layers))}
    handles = []

    for i, blk in enumerate(layers):
        def make_h(idx: int):
            def h(_m: nn.Module, _inp: Any, out: Any):
                t = out[0] if isinstance(out, tuple) else out
                # Skip BOS token index 0 so attention sinks do not distort RMS
                sl = t[:, 1:, :].float() if t.size(1) > 1 else t.float()
                sq_sums[idx] += float(sl.pow(2).mean(dim=-1).sum().item())
                counts[idx] += int(sl.shape[0] * sl.shape[1])

            return h

        handles.append(blk.register_forward_hook(make_h(i)))

    try:
        for batch in token_batches:
            model(input_ids=batch.to(device))
    finally:
        for h in handles:
            h.remove()
        clear_rope_deltas(model)
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        if was_training:
            model.train()

    return {i: (sq_sums[i] / max(1, counts[i])) ** 0.5 for i in range(len(layers))}


class PoserNoiseHook:
    """Injects isotropic Gaussian noise N(0, (sigma * sigma_{L,stock})^2 I_d) into residual outputs of interior layers."""

    def __init__(
        self,
        stock_layer_rms: dict[int, float] | dict[str, float],
        sigma: float,
        layer_min: int = 4,
        layer_max_offset: int = 1,
        seed: Optional[int] = None,
    ):
        self.rms = {int(k): float(v) for k, v in stock_layer_rms.items()}
        self.sigma = float(sigma)
        self.layer_min = layer_min
        self.layer_max_offset = layer_max_offset
        self.seed = seed
        self.handles: list[Any] = []

    def attach(self, model: nn.Module) -> "PoserNoiseHook":
        self.remove()
        if self.sigma <= 0.0:
            return self
        layers = get_text_layers(model)
        n_layers = len(layers)
        for i in range(self.layer_min, max(self.layer_min + 1, n_layers - self.layer_max_offset)):
            std = self.sigma * self.rms[i]
            layer_seed = None if self.seed is None else (self.seed * 1009 + i)
            self.handles.append(layers[i].register_forward_hook(self._make_hook(std, layer_seed)))
        return self

    @staticmethod
    def _make_hook(std: float, layer_seed: Optional[int] = None):
        gen_cache: dict[torch.device, torch.Generator] = {}

        def hook(_m: nn.Module, _inp: Any, out: Any):
            t = out[0] if isinstance(out, tuple) else out
            if layer_seed is not None:
                gen = gen_cache.get(t.device)
                if gen is None:
                    gen = torch.Generator(device=t.device)
                    gen.manual_seed(layer_seed)
                    gen_cache[t.device] = gen
                noise = torch.randn(t.shape, dtype=torch.float32, device=t.device, generator=gen) * std
            else:
                noise = torch.randn_like(t, dtype=torch.float32) * std
            res = t + noise.to(t.dtype)
            return (res,) + out[1:] if isinstance(out, tuple) else res

        return hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self) -> "PoserNoiseHook":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove()


class ConceptConeHook:
    """Projects out a rank-k orthonormal concept cone U_L [d, k] from layer outputs.
    When `scale_by_layer` (from `scale.pt`, shape [d_model]) is provided, performs exact metric-whitened
    projection: h' = h - (((h * s) @ U) @ U.T) / s; otherwise performs standard Euclidean projection."""

    def __init__(
        self,
        orthonormal_cones_by_layer: dict[int, torch.Tensor],
        scale_by_layer: Optional[dict[int, torch.Tensor]] = None,
    ):
        # orthonormal_cones_by_layer[L]: shape [d_model, k], columns orthonormal (in whitened space if scale provided)
        self.cones = orthonormal_cones_by_layer
        self.scales = scale_by_layer or {}
        self.handles: list[Any] = []

    def attach(self, model: nn.Module) -> "ConceptConeHook":
        self.remove()
        layers = get_text_layers(model)
        for l, U in self.cones.items():
            if 0 <= l < len(layers):
                self.handles.append(layers[l].register_forward_hook(self._make_hook(U, self.scales.get(l))))
        return self

    @staticmethod
    def _make_hook(U_cpu: torch.Tensor, scale_cpu: Optional[torch.Tensor] = None):
        dev_cache: dict[torch.device, tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = {}

        def hook(_m: nn.Module, _inp: Any, out: Any):
            t = out[0] if isinstance(out, tuple) else out
            cached = dev_cache.get(t.device)
            if cached is None:
                U = U_cpu.to(device=t.device, dtype=torch.float32)
                if scale_cpu is not None:
                    s = scale_cpu.to(device=t.device, dtype=torch.float32).clamp(min=1e-8)
                    inv_s = 1.0 / s
                else:
                    s, inv_s = None, None
                dev_cache[t.device] = (U, s, inv_s)
            else:
                U, s, inv_s = cached
            tf = t.float()
            if s is not None and inv_s is not None:
                whitened = tf * s
                proj = tf - ((whitened @ U) @ U.t()) * inv_s
            else:
                proj = tf - (tf @ U) @ U.t()
            res = proj.to(t.dtype)
            return (res,) + out[1:] if isinstance(out, tuple) else res

        return hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self) -> "ConceptConeHook":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove()
