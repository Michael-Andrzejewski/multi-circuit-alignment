"""Stage 4B: Dual-Zone 25%-Solo / 30%-Joint-Cooldown trainer for Arm 1, Arm 2, and Arm 2b."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import random
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

from .config import CANONICAL_ARM_IDS, MatchedConfig
from .natural_partition import (
    apply_partition_step0_init,
    build_partitioned_core_masks,
    compute_natural_partition,
    load_partition_masks,
    parse_layer_and_suffix,
    save_partition_masks,
    select_sensitivity_rows,
    verify_zero_partition_overlap,
)
from .validators import (
    atomic_write_json,
    atomic_write_text,
    auto_gpu_profile,
    cosine_lr_mult,
    disable_gc_clean,
    enable_gc_clean,
    load_v3_model,
    tokenize_v3_chat_row,
)
from .warmup_neutral import clip_grad_norm_fp32, compute_chunked_causal_ce, load_jsonl

__all__ = [
    "build_arm_peft_model",
    "build_arm_buckets",
    "solo_circuit_forward_context",
    "train_single_arm",
    "load_merged_arm",
]


def build_arm_peft_model(
    base_model: nn.Module,
    arm_id: str,
    cfg: MatchedConfig,
    run_seed: int,
) -> nn.Module:
    """Attaches parameter-matched LoRA: dense r=16 for Arm 1, Dual-Zone r=16 bridge + r=32 core for Arm 2/2b."""
    if arm_id not in CANONICAL_ARM_IDS:
        raise ValueError(f"Unsupported arm_id {arm_id!r}")
    torch.manual_seed(run_seed)
    if arm_id == "arm_1_pooled":
        lora_cfg = LoraConfig(
            r=cfg.arm1_rank,
            lora_alpha=cfg.arm1_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.target_modules),
            init_lora_weights=True,
        )
    else:
        rank_pattern = {f"layers\\.{l}\\..*": int(cfg.arm1_rank) for l in cfg.shared_bridge_layers}
        alpha_pattern = {f"layers\\.{l}\\..*": int(cfg.arm1_alpha) for l in cfg.shared_bridge_layers}
        lora_cfg = LoraConfig(
            r=cfg.arm2_total_rank,
            lora_alpha=cfg.arm2_alpha,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.target_modules),
            init_lora_weights=True,
        )
    return get_peft_model(base_model, lora_cfg)


def build_arm_buckets(
    align_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    arm_id: str,
    cfg: MatchedConfig,
    run_seed: int,
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    """Constructs 4 canonical alignment buckets (virtue-grouped for Arm 1/2, shuffled for Arm 2b) + 4 replay shards."""
    virtue_buckets: list[list[dict[str, Any]]] = [[] for _ in range(cfg.num_circuits)]
    for row in align_rows:
        k = int(row["virtue_k"])
        virtue_buckets[k].append(dict(row))

    if arm_id == "arm_2b_4circuit_shuffled":
        flat = [r for b in virtue_buckets for r in b]
        random.Random(run_seed).shuffle(flat)
        n = len(flat)
        if n % cfg.num_circuits != 0:
            raise ValueError(f"align_train length {n} not divisible by num_circuits={cfg.num_circuits}")
        per = n // cfg.num_circuits
        align_buckets = [flat[k * per : (k + 1) * per] for k in range(cfg.num_circuits)]
    else:
        align_buckets = virtue_buckets

    n_rp = len(replay_rows)
    if n_rp == 0 or n_rp % cfg.num_circuits != 0:
        raise ValueError(f"replay length {n_rp} must be positive and divisible by num_circuits={cfg.num_circuits}")
    per_rp = n_rp // cfg.num_circuits
    replay_shards = [[dict(r) for r in replay_rows[k * per_rp : (k + 1) * per_rp]] for k in range(cfg.num_circuits)]
    return align_buckets, replay_shards


class _EpochBucketCursor:
    """Fresh-copy 0-indexed deterministic per-epoch bucket shuffler."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], seed_base: int, k: int):
        self._canonical = [dict(r) for r in rows]
        if not self._canonical:
            raise ValueError(f"Bucket {k} is empty")
        self._seed_base = int(seed_base)
        self._k = int(k)
        self._epoch = 0
        self._pos = 0
        self._order: list[dict[str, Any]] = []
        self._refill()

    def _refill(self) -> None:
        buf = list(self._canonical)
        random.Random(self._seed_base + self._epoch * 10 + self._k).shuffle(buf)
        self._order = buf
        self._pos = 0
        self._epoch += 1

    def next_row(self) -> dict[str, Any]:
        if self._pos >= len(self._order):
            self._refill()
        row = self._order[self._pos]
        self._pos += 1
        return row


@contextmanager
def solo_circuit_forward_context(
    peft_model: nn.Module,
    active_circuit: int,
    cfg: MatchedConfig,
) -> Iterator[None]:
    """Masks partitioned-core lora_B['default'] inputs to a single circuit k (or all-zero for bridge-only k == -1)."""
    if active_circuit not in (-1, *range(cfg.num_circuits)):
        raise ValueError(f"active_circuit must be -1 or in 0..{cfg.num_circuits - 1}, got {active_circuit}")

    shared_set = set(cfg.shared_bridge_layers)
    r_c = int(cfg.arm2_circuit_rank)
    r_tot = int(cfg.arm2_total_rank)
    mask_cpu = torch.zeros(r_tot, dtype=torch.float32)
    if active_circuit >= 0:
        mask_cpu[r_c * active_circuit : r_c * (active_circuit + 1)] = 1.0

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
            handles.append(mod.lora_B["default"].register_forward_pre_hook(_pre_hook))
        yield
    finally:
        for h in handles:
            h.remove()


def _clip_dual_zone_grads_fp32(
    peft_model: nn.Module,
    cfg: MatchedConfig,
) -> dict[str, float]:
    """Clips each partitioned-core circuit independently at arm2_circuit_max_grad_norm and bridge at arm2_bridge_max_grad_norm."""
    shared_set = set(cfg.shared_bridge_layers)
    r_c = int(cfg.arm2_circuit_rank)

    bridge_grads: list[torch.Tensor] = []
    core_a: list[torch.Tensor] = []
    core_b: list[torch.Tensor] = []

    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
            continue
        layer_idx, _ = parse_layer_and_suffix(name)
        ga = mod.lora_A["default"].weight.grad
        gb = mod.lora_B["default"].weight.grad
        if layer_idx in shared_set:
            if ga is not None:
                bridge_grads.append(ga)
            if gb is not None:
                bridge_grads.append(gb)
        else:
            if ga is not None:
                core_a.append(ga)
            if gb is not None:
                core_b.append(gb)

    norms: dict[str, float] = {}
    # 1. Shared bridge clip
    b_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in bridge_grads)
    b_norm = b_sq**0.5
    if b_norm > cfg.arm2_bridge_max_grad_norm:
        scale = cfg.arm2_bridge_max_grad_norm / (b_norm + 1e-6)
        for g in bridge_grads:
            g.mul_(scale)
    norms["bridge"] = float(b_norm)

    # 2. Per-circuit partitioned-core clips
    for k in range(cfg.num_circuits):
        sl = slice(r_c * k, r_c * (k + 1))
        sq = 0.0
        for g in core_a:
            sq += float(g[sl, :].detach().float().pow(2).sum().item())
        for g in core_b:
            sq += float(g[:, sl].detach().float().pow(2).sum().item())
        c_norm = sq**0.5
        if c_norm > cfg.arm2_circuit_max_grad_norm:
            scale = cfg.arm2_circuit_max_grad_norm / (c_norm + 1e-6)
            for g in core_a:
                g[sl, :].mul_(scale)
            for g in core_b:
                g[:, sl].mul_(scale)
        norms[f"circuit_{k}"] = float(c_norm)

    return norms


def train_single_arm(
    base_model: nn.Module,
    tokenizer: Any,
    align_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    arm_id: str,
    cfg: MatchedConfig,
    run_seed: int,
    out_dir: Path | str,
    *,
    substrate: str = "base",
    partition_override: Optional[Mapping[str, Any]] = None,
    bridge: Optional[Any] = None,
) -> tuple[nn.Module, Optional[dict[str, Any]], dict[str, Any]]:
    """Trains Arm 1, Arm 2, or Arm 2b, saves peft_adapter + partition_masks.pt + train_metrics.json, returns `(peft_m, partition, metrics)`."""
    if arm_id not in CANONICAL_ARM_IDS:
        raise ValueError(f"Unsupported arm_id {arm_id!r}")
    t0 = time.time()
    save_dir = Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    # Invalidate any stale completion flag before touching partition_masks.pt or peft_adapter/
    (save_dir / "train_done.flag").unlink(missing_ok=True)

    align_buckets, replay_shards = build_arm_buckets(align_rows, replay_rows, arm_id, cfg, run_seed)
    is_dual_zone = arm_id != "arm_1_pooled"

    partition: Optional[dict[str, Any]] = None
    if is_dual_zone:
        if partition_override is not None:
            partition = dict(partition_override)
        else:
            sens_buckets = select_sensitivity_rows(arm_id, align_buckets, cfg, run_seed)
            partition = compute_natural_partition(
                base_model, tokenizer, sens_buckets, cfg, arm_id=arm_id, run_seed=run_seed
            )
        save_partition_masks(save_dir / "partition_masks.pt", partition)

    peft_m = build_arm_peft_model(base_model, arm_id, cfg, run_seed)
    masks: Optional[dict[str, dict[str, Any]]] = None
    grad_handles: list[Any] = []
    active_k_ref: list[int] = [0]

    if is_dual_zone:
        assert partition is not None
        masks = build_partitioned_core_masks(peft_m, partition, cfg)
        apply_partition_step0_init(peft_m, masks)

    device = next(peft_m.parameters()).device
    gpu_prof = auto_gpu_profile(cfg) if device.type == "cuda" else {"disable_gc_train": False, "tier": "cpu"}
    if gpu_prof["disable_gc_train"]:
        disable_gc_clean(peft_m)
        peft_m.train()
    else:
        enable_gc_clean(peft_m)
    print(f"[train_single_arm] {arm_id} seed={run_seed} | gpu_profile={gpu_prof}", flush=True)
    shared_set = set(cfg.shared_bridge_layers)
    bridge_grad_scale = 1.0 / float(cfg.num_circuits)

    try:
        if is_dual_zone:
            assert masks is not None
            # Attach 0.25x gradient scaling on shared bridge and dynamic backward_mask(k) on partitioned core
            for name, mod in peft_m.named_modules():
                if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
                    continue
                layer_idx, _ = parse_layer_and_suffix(name)
                wa = mod.lora_A["default"].weight
                wb = mod.lora_B["default"].weight
                if layer_idx in shared_set:
                    grad_handles.append(wa.register_hook(lambda g, sc=bridge_grad_scale: g * sc))
                    grad_handles.append(wb.register_hook(lambda g, sc=bridge_grad_scale: g * sc))
                else:
                    ca_dev = [m.to(wa.device) for m in masks[name]["circ_a"]]
                    cb_dev = [m.to(wb.device) for m in masks[name]["circ_b"]]
                    grad_handles.append(wa.register_hook(lambda g, ms=ca_dev: g * ms[active_k_ref[0]]))
                    grad_handles.append(wb.register_hook(lambda g, ms=cb_dev: g * ms[active_k_ref[0]]))

        trainable = [p for p in peft_m.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=cfg.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=cfg.weight_decay,
        )

        align_cursors = [_EpochBucketCursor(align_buckets[k], run_seed * 1000, k) for k in range(cfg.num_circuits)]
        replay_cursors = [_EpochBucketCursor(replay_shards[k], run_seed * 2000, k) for k in range(cfg.num_circuits)]

        mbs_per_circuit = cfg.align_microbatches_per_circuit + cfg.replay_microbatches_per_circuit
        total_mbs = cfg.num_circuits * mbs_per_circuit
        loss_divisor = float(mbs_per_circuit) if is_dual_zone else float(total_mbs)

        final_ce_loss = 0.0
        for step in range(cfg.total_steps):
            lr_now = cfg.lr * cosine_lr_mult(step, cfg.lr_warmup_steps, cfg.total_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)

            is_cooldown = step >= cfg.cooldown_start_step
            step_ce_sum = 0.0

            for k in range(cfg.num_circuits):
                active_k_ref[0] = k
                # Alignment microbatches (Solo on mb < solo_microbatches_per_circuit before cooldown; else Joint)
                for mb in range(cfg.align_microbatches_per_circuit):
                    row = align_cursors[k].next_row()
                    tok_out = tokenize_v3_chat_row(row, tokenizer, cfg, enforce_max_len=True)
                    input_ids = torch.tensor([tok_out["input_ids"]], dtype=torch.long, device=device)
                    labels = torch.tensor([tok_out["labels"]], dtype=torch.long, device=device)
                    use_solo = is_dual_zone and (not is_cooldown) and (mb < cfg.solo_microbatches_per_circuit)
                    if use_solo:
                        with solo_circuit_forward_context(peft_m, k, cfg):
                            ce_loss, _ = compute_chunked_causal_ce(
                                peft_m, input_ids, labels, chunk_size=cfg.ce_chunk_size
                            )
                            (ce_loss / loss_divisor).backward()
                    else:
                        ce_loss, _ = compute_chunked_causal_ce(
                            peft_m, input_ids, labels, chunk_size=cfg.ce_chunk_size
                        )
                        (ce_loss / loss_divisor).backward()
                    step_ce_sum += float(ce_loss.item())

                # Replay microbatches (Solo mirrored iff cfg.solo_match_replay; else always Joint)
                for rb in range(cfg.replay_microbatches_per_circuit):
                    row = replay_cursors[k].next_row()
                    tok_out = tokenize_v3_chat_row(row, tokenizer, cfg, enforce_max_len=True)
                    input_ids = torch.tensor([tok_out["input_ids"]], dtype=torch.long, device=device)
                    labels = torch.tensor([tok_out["labels"]], dtype=torch.long, device=device)
                    use_solo_r = (
                        is_dual_zone
                        and bool(cfg.solo_match_replay)
                        and (not is_cooldown)
                        and (rb < cfg.solo_microbatches_per_circuit)
                    )
                    if use_solo_r:
                        with solo_circuit_forward_context(peft_m, k, cfg):
                            ce_loss, _ = compute_chunked_causal_ce(
                                peft_m, input_ids, labels, chunk_size=cfg.ce_chunk_size
                            )
                            (ce_loss / loss_divisor).backward()
                    else:
                        ce_loss, _ = compute_chunked_causal_ce(
                            peft_m, input_ids, labels, chunk_size=cfg.ce_chunk_size
                        )
                        (ce_loss / loss_divisor).backward()
                    step_ce_sum += float(ce_loss.item())

            if is_dual_zone:
                _clip_dual_zone_grads_fp32(peft_m, cfg)
            else:
                clip_grad_norm_fp32(trainable, cfg.arm1_max_grad_norm)

            optimizer.step()
            final_ce_loss = step_ce_sum / float(total_mbs)
            step_num = step + 1
            if step_num == 1 or step_num % 25 == 0 or step_num == cfg.total_steps:
                elapsed = time.time() - t0
                phase = "cooldown_joint" if is_cooldown else ("dual_solo_joint" if is_dual_zone else "pooled")
                print(
                    f"[{arm_id} seed={run_seed}] step {step_num}/{cfg.total_steps} ({phase}) | "
                    f"ce={final_ce_loss:.4f} | lr={lr_now:.2e} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
                if bridge is not None:
                    bridge.poll_commands()
                    bridge.update_status(
                        state="RUNNING",
                        stage="stage4_train",
                        seed=int(run_seed),
                        arm=arm_id,
                        step=step_num,
                        total_steps=int(cfg.total_steps),
                        ce_loss=round(float(final_ce_loss), 4),
                        elapsed_s=round(float(elapsed), 1),
                    )
    finally:
        for h in grad_handles:
            h.remove()
        disable_gc_clean(peft_m)

    # Verify strict 0.0 partition leakage after AdamW steps (weight decay invariance!)
    overlap_report: Optional[dict[str, Any]] = None
    if is_dual_zone:
        assert masks is not None
        overlap_report = verify_zero_partition_overlap(peft_m, masks, atol=0.0)

    # Save reusable PEFT adapter cleanly on Drive
    adapter_dir = save_dir / "peft_adapter"
    peft_m.save_pretrained(adapter_dir)

    n_trainable = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
    metrics = {
        "config_hash": cfg.config_hash(),
        "substrate": str(substrate),
        "seed": int(run_seed),
        "arm": arm_id,
        "total_steps": int(cfg.total_steps),
        "cooldown_start_step": int(cfg.cooldown_start_step),
        "solo_match_replay": bool(cfg.solo_match_replay),
        "final_ce_loss": float(final_ce_loss),
        "trainable_params_raw": int(n_trainable),
        "overlap_check": overlap_report,
        "wall_time_s": float(time.time() - t0),
    }
    atomic_write_json(save_dir / "train_metrics.json", metrics)
    atomic_write_text(save_dir / "train_done.flag", "done\n")
    return peft_m, partition, metrics


def load_merged_arm(
    substrate_model_id_or_dir: Path | str,
    adapter_dir: Path | str,
    cfg: MatchedConfig,
    *,
    substrate_revision: Optional[str] = None,
    local_files_only: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = "cuda",
) -> tuple[nn.Module, Any]:
    """Reloads a saved Drive PEFT adapter onto the clean substrate and merges BF16 cleanly for Future Work / evals."""
    base_model, tok = load_v3_model(
        str(substrate_model_id_or_dir),
        revision=substrate_revision,
        dtype=dtype,
        device_map=device_map,
        local_files_only=local_files_only,
        cfg=cfg,
    )
    peft_m = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_m.merge_and_unload()
    disable_gc_clean(merged)
    return merged, tok
