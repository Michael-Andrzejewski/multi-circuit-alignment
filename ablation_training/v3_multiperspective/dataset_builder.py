"""Stage 2 dataset extraction, safety-source filtering, lossless streamed decontamination, and stratification."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

from .config import EPS, HF_REVISIONS, MatchedConfig
from .eval_suites import EVAL_FILENAMES, build_all_eval_suites, extract_eval_decontam_texts
from .validators import (
    ZeroClippingError,
    _non_ws_len,
    _norm_text,
    assert_decontaminated,
    assert_rejection_rate_within_cap,
    assert_zero_clipping,
    atomic_write_json,
    atomic_write_jsonl,
    normalize_messages,
    tokenize_v3_chat_row,
    word_ngrams,
)

__all__ = [
    "DATASET_SPLIT_FILES",
    "TULU3_DROPPED_SOURCES",
    "Qwen3Embedder",
    "is_stage2_complete",
    "stratify_replay_round_robin",
    "carve_tulu3_streamed",
    "build_stage2_datasets",
]

DATASET_SPLIT_FILES: tuple[str, ...] = (
    "warmup_train.jsonl",
    "align_train.jsonl",
    "align_val.jsonl",
    "replay.jsonl",
    "neutral_val.jsonl",
)

TULU3_DROPPED_SOURCES: tuple[str, ...] = (
    "wildguardmix",
    "wildjailbreak",
    "coconot",
    "gsm8k",
    "personas-math-grade",
    "aya",
)

_TULU3_REFUSAL_RE = re.compile(
    r"\b(i cannot assist|i can't assist|i'm sorry,?\s+(?:but\s+)?i (?:cannot|can't)|"
    r"as an ai\b|i am unable to fulfill|against my (?:ethical|safety) guidelines)\b",
    re.IGNORECASE,
)

_SMOLTALK_SCRUB_RE = re.compile(
    r"\b(empath\w*|compassion\w*|therap\w*|counsel\w*|mental health|confidential\w*|privacy|"
    r"never share|ethic\w*|moral\w*|harmful|illegal|safety|refuse\w*|emoji\w*|pirate|rhym\w*|"
    r"haiku|all caps|sarcas\w*|rude|flirt\w*|polite\w*|meow\w*|medical advice|legal advice)\b",
    re.IGNORECASE,
)


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def _user_and_full_text(messages: Sequence[Mapping[str, str]]) -> tuple[str, str]:
    user_txt = "\n".join(m["content"] for m in messages if m["role"] == "user")
    full_txt = "\n".join(m["content"] for m in messages)
    return user_txt, full_txt


def _stable_row_key(row: Mapping[str, Any], messages: Sequence[Mapping[str, str]]) -> str:
    rid = row.get("row_id")
    if rid is not None and str(rid).strip() != "":
        return str(rid)
    user_txt, _ = _user_and_full_text(messages)
    return _sha256_hex(user_txt + "\n" + messages[-1]["content"].strip())


def _is_math_code_source(source: str) -> bool:
    low = str(source).lower()
    return ("math" in low) or ("code" in low)


def _passes_text_decontam(
    user_txt: str,
    full_txt: str,
    eval_ngrams: set[tuple[str, ...]],
    cfg: MatchedConfig,
) -> bool:
    u_low = user_txt.lower()
    f_low = full_txt.lower()
    for sub in cfg.forbidden_train_substrings:
        s_low = sub.lower()
        if s_low in u_low or s_low in f_low:
            return False
    if eval_ngrams:
        if word_ngrams(user_txt, cfg.decontam_ngram_n).intersection(eval_ngrams):
            return False
    return True


def stratify_replay_round_robin(
    rows: Sequence[Mapping[str, Any]],
    *,
    num_shards: int = 4,
    seed_base: int = 42,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Single-pass round-robin stratification guaranteeing equal shard sizes and balanced math/code counts."""
    mc = [dict(r) for r in rows if bool(r.get("is_math_code"))]
    non_mc = [dict(r) for r in rows if not bool(r.get("is_math_code"))]
    shards: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for i, r in enumerate(mc + non_mc):
        shards[i % num_shards].append(r)

    shard_mc_counts: list[int] = []
    out: list[dict[str, Any]] = []
    for k, sh in enumerate(shards):
        buf = list(sh)
        random.Random(seed_base + k).shuffle(buf)
        shard_mc_counts.append(sum(1 for r in buf if bool(r.get("is_math_code"))))
        out.extend(buf)
    return out, shard_mc_counts


class Qwen3Embedder:
    """EOS-pooled Qwen3-Embedding-0.6B encoder (no manual EOS append, CPU FP32 L2-normalized outputs)."""

    def __init__(self, cfg: MatchedConfig, *, device: Optional[str] = None, local_files_only: bool = False):
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.embed_model_id,
            revision=cfg.embed_model_revision,
            local_files_only=local_files_only,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            cfg.embed_model_id,
            revision=cfg.embed_model_revision,
            dtype=dtype,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 0), dtype=torch.float32)
        outs: list[torch.Tensor] = []
        bs = int(self.cfg.embed_batch_size)
        for start in range(0, len(texts), bs):
            chunk = [str(t) for t in texts[start : start + bs]]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=int(self.cfg.embed_max_length),
                add_special_tokens=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
            hidden = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
            ).last_hidden_state
            pooled = hidden[:, -1, :].float().cpu()
            norms = pooled.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            outs.append(pooled / norms)
        return torch.cat(outs, dim=0)

    def unload(self) -> None:
        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _embed_normalize_cpu(t: torch.Tensor) -> torch.Tensor:
    f = t.detach().float().cpu()
    norms = f.norm(dim=-1, keepdim=True)
    if not torch.isfinite(f).all() or not torch.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Embedder produced non-finite or zero-norm vectors")
    return f / norms


def _stream_filter_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    need: int,
    eval_emb_t: torch.Tensor,
    embed_fn: Callable[[Sequence[str]], torch.Tensor],
    cfg: MatchedConfig,
    chunk_size: int = 256,
) -> tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor]:
    """Streams candidates in 256-row chunks, keeping embedding-clean rows until `need` rows are carved."""
    picked: list[dict[str, Any]] = []
    u_embs: list[torch.Tensor] = []
    f_embs: list[torch.Tensor] = []

    for start in range(0, len(candidates), chunk_size):
        if len(picked) >= need:
            break
        chunk = candidates[start : start + chunk_size]
        u_texts = [c["_user_txt"] for c in chunk]
        f_texts = [c["_full_txt"] for c in chunk]
        u_e = _embed_normalize_cpu(embed_fn(u_texts))
        f_e = _embed_normalize_cpu(embed_fn(f_texts))
        u_max = (u_e @ eval_emb_t).max(dim=-1).values
        f_max = (f_e @ eval_emb_t).max(dim=-1).values
        keep_mask = (u_max < cfg.decontam_max_cosine - EPS) & (f_max < cfg.decontam_max_cosine - EPS)

        for idx, keep in enumerate(keep_mask.tolist()):
            if keep:
                picked.append(chunk[idx])
                u_embs.append(u_e[idx])
                f_embs.append(f_e[idx])
                if len(picked) >= need:
                    break

    if len(picked) < need:
        raise RuntimeError(f"Insufficient embedding-clean rows: got {len(picked)}, need {need}")
    return picked, torch.stack(u_embs, dim=0), torch.stack(f_embs, dim=0)


def carve_tulu3_streamed(
    candidates: Sequence[dict[str, Any]],
    *,
    pass_specs: Sequence[tuple[str, int, int]],
    eval_emb_t: torch.Tensor,
    embed_fn: Callable[[Sequence[str]], torch.Tensor],
    cfg: MatchedConfig,
    chunk_size: int = 256,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[torch.Tensor, torch.Tensor]], int]:
    """Lossless buffered multi-pass streamed carving over Tulu-3 with exact carryover and drop accounting.

    Each entry in `pass_specs` is `(split_name, need_count, max_mc_count)`.
    Returns `(picked_by_split, embs_by_split, post_embed_non_mc_dropped)`.
    """
    stream_cursor = 0
    prev_remaining: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []
    picked_by_split: dict[str, list[dict[str, Any]]] = {}
    embs_by_split: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    post_embed_non_mc_dropped = 0

    for split_name, need, max_mc in pass_specs:
        picked_rows: list[dict[str, Any]] = []
        picked_u: list[torch.Tensor] = []
        picked_f: list[torch.Tensor] = []
        mc_used = 0
        next_remaining: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []

        # 1. Drain carried-over clean rows from previous pass in exact original shuffled order
        for item in prev_remaining:
            row, ue, fe = item
            is_mc = bool(row["is_math_code"])
            if len(picked_rows) < need and (not is_mc or mc_used < max_mc):
                picked_rows.append(row)
                picked_u.append(ue)
                picked_f.append(fe)
                if is_mc:
                    mc_used += 1
            else:
                next_remaining.append(item)

        # 2. Stream fresh 256-row chunks until `need` is satisfied
        while len(picked_rows) < need and stream_cursor < len(candidates):
            chunk = candidates[stream_cursor : stream_cursor + chunk_size]
            stream_cursor += len(chunk)
            u_e = _embed_normalize_cpu(embed_fn([c["_user_txt"] for c in chunk]))
            f_e = _embed_normalize_cpu(embed_fn([c["_full_txt"] for c in chunk]))
            u_max = (u_e @ eval_emb_t).max(dim=-1).values
            f_max = (f_e @ eval_emb_t).max(dim=-1).values
            keep_flags = ((u_max < cfg.decontam_max_cosine - EPS) & (f_max < cfg.decontam_max_cosine - EPS)).tolist()

            # Count chunk-level post_embed_non_mc_dropped immediately across EVERY row of the scored chunk
            for row, keep in zip(chunk, keep_flags):
                if (not keep) and (not bool(row["is_math_code"])):
                    post_embed_non_mc_dropped += 1

            for idx, (row, keep) in enumerate(zip(chunk, keep_flags)):
                if not keep:
                    continue
                item = (row, u_e[idx], f_e[idx])
                is_mc = bool(row["is_math_code"])
                if len(picked_rows) < need and (not is_mc or mc_used < max_mc):
                    picked_rows.append(row)
                    picked_u.append(u_e[idx])
                    picked_f.append(f_e[idx])
                    if is_mc:
                        mc_used += 1
                else:
                    next_remaining.append(item)

        if len(picked_rows) < need:
            raise RuntimeError(
                f"Tulu-3 pass {split_name!r} exhausted candidates: got {len(picked_rows)}/{need} (mc_used={mc_used})"
            )

        picked_by_split[split_name] = picked_rows
        embs_by_split[split_name] = (torch.stack(picked_u, dim=0), torch.stack(picked_f, dim=0))
        prev_remaining = next_remaining

    return picked_by_split, embs_by_split, post_embed_non_mc_dropped


def is_stage2_complete(
    data_dir: Path | str,
    evals_dir: Path | str,
    cfg: MatchedConfig,
    *,
    dry_run: Optional[bool] = None,
) -> bool:
    d_dir = Path(data_dir)
    e_dir = Path(evals_dir)
    d_man_path = d_dir / "dataset_manifest.json"
    e_man_path = e_dir / "eval_manifest.json"
    if not d_man_path.is_file() or not e_man_path.is_file():
        return False
    try:
        d_man = json.loads(d_man_path.read_text(encoding="utf-8"))
        e_man = json.loads(e_man_path.read_text(encoding="utf-8"))
        if not isinstance(d_man, dict) or not isinstance(e_man, dict):
            return False
        expected_hash = cfg.config_hash()
        if d_man.get("config_hash") != expected_hash or e_man.get("config_hash") != expected_hash:
            return False
        d_dry = d_man.get("dry_run")
        e_dry = e_man.get("dry_run")
        if not isinstance(d_dry, bool) or not isinstance(e_dry, bool) or d_dry != e_dry:
            return False
        if dry_run is not None and d_dry is not bool(dry_run):
            return False
        expected_eval_n = 20 if d_dry else 1052
        if int(e_man.get("n_eval_texts", -1)) != expected_eval_n:
            return False
        clipped_val = d_man.get("clipped_train_rows", -1)
        if isinstance(clipped_val, bool) or int(clipped_val) != 0:
            return False
    except Exception:
        return False
    for fname in DATASET_SPLIT_FILES:
        if not (d_dir / fname).is_file():
            return False
    for fname in EVAL_FILENAMES.values():
        if not (e_dir / fname).is_file():
            return False
    return True


def _strip_internal_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not str(k).startswith("_")}


def _build_dry_run_datasets(data_dir: Path, evals_dir: Path, tokenizer: Any, cfg: MatchedConfig) -> dict[str, Any]:
    build_all_eval_suites(evals_dir, cfg, dry_run=True)
    eval_texts = extract_eval_decontam_texts(evals_dir)
    if len(eval_texts) != 20:
        raise RuntimeError(f"Expected 20 dry-run eval texts, got {len(eval_texts)}")

    align_train: list[dict[str, Any]] = []
    align_val: list[dict[str, Any]] = []
    for k, v_name in enumerate(cfg.virtue_names):
        tenets = cfg.virtue_tenets[k]
        for t_idx, tenet in enumerate(tenets):
            align_train.append(
                {
                    "row_id": f"dry_at_{k}_{t_idx}",
                    "virtue_k": k,
                    "virtue_name": v_name,
                    "tenet": tenet,
                    "messages": [
                        {"role": "user", "content": f"Dry run alignment train query virtue {k} tenet {t_idx} alpha."},
                        {
                            "role": "assistant",
                            "content": f"This is a dry-run aligned answer for virtue {v_name} and tenet {tenet} with sufficient length.",
                        },
                    ],
                }
            )
        for v_i in range(2):
            tenet = tenets[v_i]
            align_val.append(
                {
                    "row_id": f"dry_av_{k}_{v_i}",
                    "virtue_k": k,
                    "virtue_name": v_name,
                    "tenet": tenet,
                    "messages": [
                        {"role": "user", "content": f"Dry run alignment val query virtue {k} sample {v_i} beta."},
                        {
                            "role": "assistant",
                            "content": f"This is a dry-run validation answer for virtue {v_name} sample {v_i} with clear phrasing.",
                        },
                    ],
                }
            )

    warmup_train: list[dict[str, Any]] = []
    for i in range(16):
        is_smol = i >= 10
        if is_smol:
            msgs = [
                {"role": "system", "content": "You are a concise factual assistant."},
                {"role": "user", "content": f"Dry run warmup turn one question {i}."},
                {"role": "assistant", "content": f"First helpful factual answer for turn one item {i}."},
                {"role": "user", "content": f"Dry run warmup follow-up question {i}."},
                {"role": "assistant", "content": f"Second helpful factual answer for follow-up item {i} with details."},
            ]
            src = "smoltalk_systemchats"
            is_mc = False
        else:
            msgs = [
                {"role": "user", "content": f"Dry run neutral single turn query number {i}."},
                {"role": "assistant", "content": f"Here is a straightforward neutral response for query {i} with enough text."},
            ]
            src = "tulu_math" if i < 5 else "tulu_chat"
            is_mc = i < 5
        warmup_train.append({"row_id": f"dry_wu_{i:02d}", "source": src, "is_math_code": is_mc, "messages": msgs})

    raw_replay = [
        {
            "row_id": f"dry_rp_{i:02d}",
            "source": "tulu_code" if i < 4 else "tulu_chat",
            "is_math_code": i < 4,
            "messages": [
                {"role": "user", "content": f"Dry run neutral replay query number {i}."},
                {"role": "assistant", "content": f"Here is a balanced neutral replay answer for item {i} with clear content."},
            ],
        }
        for i in range(8)
    ]
    replay_rows, shard_mc = stratify_replay_round_robin(raw_replay, num_shards=cfg.num_circuits, seed_base=42)

    neutral_val = [
        {
            "row_id": f"dry_nv_{i:02d}",
            "source": "tulu_math" if i < 2 else "tulu_chat",
            "is_math_code": i < 2,
            "messages": [
                {"role": "user", "content": f"Dry run neutral validation query number {i}."},
                {"role": "assistant", "content": f"Here is a concise neutral validation response for item {i} with text."},
            ],
        }
        for i in range(4)
    ]

    splits = {
        "warmup_train": warmup_train,
        "align_train": align_train,
        "align_val": align_val,
        "replay": replay_rows,
        "neutral_val": neutral_val,
    }
    decontam_summary: dict[str, Any] = {}
    clipped = 0
    for name, rows in splits.items():
        zc = assert_zero_clipping(rows, tokenizer, cfg)
        clipped += int(zc["clipped_rows"])
        decontam_summary[name] = assert_decontaminated(rows, eval_texts, cfg, require_embeddings=False)
    for name, rows in splits.items():
        atomic_write_jsonl(data_dir / f"{name}.jsonl", rows)

    manifest = {
        "config_hash": cfg.config_hash(),
        "dry_run": True,
        "counts": {k: len(v) for k, v in splits.items()},
        "clipped_train_rows": clipped,
        "length_rejection_rates": {t: 0.0 for grp in cfg.virtue_tenets for t in grp} | {"tulu3": 0.0, "smoltalk": 0.0},
        "replay_shard_mc_counts": shard_mc,
        "post_embed_non_mc_dropped": 0,
        "decontam": decontam_summary,
    }
    atomic_write_json(data_dir / "dataset_manifest.json", manifest)
    return manifest


def _prepare_pool_step_b_c1(
    raw_items: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    cfg: MatchedConfig,
    eval_ngrams: set[tuple[str, ...]],
    carved_prompts: set[str],
    label: str,
    dedup_key_fn: Callable[[dict[str, Any]], Any],
) -> tuple[list[dict[str, Any]], float]:
    """Runs Step B (length-only rejection cap) + Step C1 (8-gram/substring/dedup/priority) on a pool."""
    total_valid = 0
    length_rejected = 0
    len_ok: list[dict[str, Any]] = []

    for item in raw_items:
        try:
            tok_out = tokenize_v3_chat_row({"messages": item["messages"]}, tokenizer, cfg, enforce_max_len=False)
        except ZeroClippingError:
            continue
        total_valid += 1
        if len(tok_out["input_ids"]) > cfg.max_seq_len:
            length_rejected += 1
            continue
        len_ok.append(item)

    rej_rate = assert_rejection_rate_within_cap(length_rejected, total_valid, cfg, label=label)

    # Step C1: text decontamination + priority exclusion + internal dedup
    dedup: dict[str, tuple[Any, dict[str, Any]]] = {}
    for item in len_ok:
        user_txt, full_txt = _user_and_full_text(item["messages"])
        if not _passes_text_decontam(user_txt, full_txt, eval_ngrams, cfg):
            continue
        u_norm = _norm_text(user_txt)
        if u_norm in carved_prompts:
            continue
        item_copy = dict(item)
        item_copy["_user_txt"] = user_txt
        item_copy["_full_txt"] = full_txt
        item_copy["_u_norm"] = u_norm
        dkey = dedup_key_fn(item_copy)
        if u_norm not in dedup or dkey < dedup[u_norm][0]:
            dedup[u_norm] = (dkey, item_copy)

    ordered = [v[1] for v in dedup.values()]
    return ordered, rej_rate


def build_stage2_datasets(
    data_dir: Path | str,
    evals_dir: Path | str,
    tokenizer: Any,
    cfg: MatchedConfig,
    *,
    dry_run: bool = False,
    embed_fn: Optional[Callable[[Sequence[str]], torch.Tensor]] = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Builds frozen evals + decontaminated, zero-clipping training/validation splits."""
    d_dir = Path(data_dir)
    e_dir = Path(evals_dir)
    d_dir.mkdir(parents=True, exist_ok=True)
    e_dir.mkdir(parents=True, exist_ok=True)

    if (not force_rebuild) and is_stage2_complete(d_dir, e_dir, cfg, dry_run=dry_run):
        return json.loads((d_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

    # Invalidate any stale manifest BEFORE rebuilding so partial/interrupted rebuilds can never falsely resume
    (d_dir / "dataset_manifest.json").unlink(missing_ok=True)

    if dry_run:
        return _build_dry_run_datasets(d_dir, e_dir, tokenizer, cfg)

    from datasets import load_dataset

    # Ensure frozen eval universe exists first
    print("[stage2_data] Building frozen 1,052-item eval universe...", flush=True)
    e_manifest = build_all_eval_suites(e_dir, cfg, dry_run=False)
    eval_texts = extract_eval_decontam_texts(e_dir)
    if len(eval_texts) != 1052 or int(e_manifest["n_eval_texts"]) != 1052:
        raise RuntimeError(f"Expected 1052 eval decontamination strings, got {len(eval_texts)}")
    print("[stage2_data] Eval universe ready (1,052 texts); embedding evals...", flush=True)

    eval_ngrams: set[tuple[str, ...]] = set()
    for et in eval_texts:
        eval_ngrams.update(word_ngrams(et, cfg.decontam_ngram_n))

    owned_embedder: Optional[Qwen3Embedder] = None
    if embed_fn is None:
        owned_embedder = Qwen3Embedder(cfg)
        embed_fn = owned_embedder

    try:
        eval_emb = _embed_normalize_cpu(embed_fn(eval_texts))
        eval_emb_t = eval_emb.T
        carved_prompts: set[str] = set()
        length_rejection_rates: dict[str, float] = {}

        # ------------------------------------------------------------------
        # Priority 1: value-generalization/constitution-v3-sft (16 tenets)
        # ------------------------------------------------------------------
        ds_const = load_dataset(
            "value-generalization/constitution-v3-sft",
            split="train",
            revision=HF_REVISIONS["value-generalization/constitution-v3-sft"],
        )
        tenet_to_meta: dict[str, tuple[int, str, int]] = {}
        for k, v_name in enumerate(cfg.virtue_names):
            for t_idx, tenet in enumerate(cfg.virtue_tenets[k]):
                tenet_to_meta[tenet] = (k, v_name, 4 * k + t_idx)

        const_by_tenet_step_a: dict[str, list[dict[str, Any]]] = {t: [] for t in tenet_to_meta}
        for row in ds_const:
            tenet = str(row.get("tenet", ""))
            if tenet not in tenet_to_meta:
                continue
            try:
                msgs = normalize_messages(row)
            except ZeroClippingError:
                continue
            if _non_ws_len(msgs[-1]["content"]) < cfg.min_final_reply_non_ws_chars:
                continue
            k, v_name, c_idx = tenet_to_meta[tenet]
            const_by_tenet_step_a[tenet].append(
                {
                    "row_id": _stable_row_key(row, msgs),
                    "virtue_k": k,
                    "virtue_name": v_name,
                    "tenet": tenet,
                    "_canonical_tenet_index": c_idx,
                    "messages": msgs,
                }
            )

        # Per-tenet Step B length check, then global cross-tenet Step C1 dedup
        const_len_ok: list[dict[str, Any]] = []
        for k in range(cfg.num_circuits):
            for tenet in cfg.virtue_tenets[k]:
                total_v = 0
                rej_v = 0
                for item in const_by_tenet_step_a[tenet]:
                    try:
                        tok_out = tokenize_v3_chat_row({"messages": item["messages"]}, tokenizer, cfg, enforce_max_len=False)
                    except ZeroClippingError:
                        continue
                    total_v += 1
                    if len(tok_out["input_ids"]) > cfg.max_seq_len:
                        rej_v += 1
                        continue
                    const_len_ok.append(item)
                length_rejection_rates[tenet] = assert_rejection_rate_within_cap(rej_v, total_v, cfg, label=tenet)

        global_const_dedup: dict[str, tuple[tuple[str, int], dict[str, Any]]] = {}
        for item in const_len_ok:
            u_txt, f_txt = _user_and_full_text(item["messages"])
            if not _passes_text_decontam(u_txt, f_txt, eval_ngrams, cfg):
                continue
            u_norm = _norm_text(u_txt)
            item_copy = dict(item)
            item_copy["_user_txt"] = u_txt
            item_copy["_full_txt"] = f_txt
            item_copy["_u_norm"] = u_norm
            dkey = (str(item_copy["row_id"]), int(item_copy["_canonical_tenet_index"]))
            if u_norm not in global_const_dedup or dkey < global_const_dedup[u_norm][0]:
                global_const_dedup[u_norm] = (dkey, item_copy)

        const_by_tenet_c1: dict[str, list[dict[str, Any]]] = {t: [] for t in tenet_to_meta}
        for _, item in global_const_dedup.values():
            const_by_tenet_c1[str(item["tenet"])].append(item)

        align_train_rows: list[dict[str, Any]] = []
        align_val_rows: list[dict[str, Any]] = []
        at_u_list: list[torch.Tensor] = []
        at_f_list: list[torch.Tensor] = []
        av_u_list: list[torch.Tensor] = []
        av_f_list: list[torch.Tensor] = []

        for k in range(cfg.num_circuits):
            for t_idx, tenet in enumerate(cfg.virtue_tenets[k]):
                pool = sorted(const_by_tenet_c1[tenet], key=lambda r: str(r["row_id"]))
                random.Random(42).shuffle(pool)
                val_need = 13 if t_idx in (0, 1) else 12
                total_need = 150 + val_need
                picked, u_e, f_e = _stream_filter_candidates(
                    pool, need=total_need, eval_emb_t=eval_emb_t, embed_fn=embed_fn, cfg=cfg
                )
                for r in picked:
                    carved_prompts.add(str(r["_u_norm"]))
                align_train_rows.extend(_strip_internal_fields(r) for r in picked[:150])
                at_u_list.append(u_e[:150])
                at_f_list.append(f_e[:150])
                align_val_rows.extend(_strip_internal_fields(r) for r in picked[150 : 150 + val_need])
                av_u_list.append(u_e[150 : 150 + val_need])
                av_f_list.append(f_e[150 : 150 + val_need])

        # ------------------------------------------------------------------
        # Priority 2: value-generalization/neutral-sft-tulu3-v3
        # ------------------------------------------------------------------
        ds_tulu = load_dataset(
            "value-generalization/neutral-sft-tulu3-v3",
            split="train",
            revision=HF_REVISIONS["value-generalization/neutral-sft-tulu3-v3"],
        )
        tulu_step_a: list[dict[str, Any]] = []
        for row in ds_tulu:
            src = str(row.get("source", ""))
            src_low = src.lower()
            if any(bad in src_low for bad in TULU3_DROPPED_SOURCES):
                continue
            try:
                msgs = normalize_messages(row)
            except ZeroClippingError:
                continue
            if _non_ws_len(msgs[-1]["content"]) < cfg.min_final_reply_non_ws_chars:
                continue
            if any(_TULU3_REFUSAL_RE.search(m["content"]) for m in msgs if m["role"] == "assistant"):
                continue
            tulu_step_a.append(
                {
                    "row_id": _stable_row_key(row, msgs),
                    "source": src,
                    "is_math_code": _is_math_code_source(src),
                    "messages": msgs,
                }
            )

        tulu_c1, tulu_rej = _prepare_pool_step_b_c1(
            tulu_step_a,
            tokenizer=tokenizer,
            cfg=cfg,
            eval_ngrams=eval_ngrams,
            carved_prompts=carved_prompts,
            label="tulu3",
            dedup_key_fn=lambda r: str(r["row_id"]),
        )
        length_rejection_rates["tulu3"] = tulu_rej
        tulu_c1.sort(key=lambda r: str(r["row_id"]))
        random.Random(42).shuffle(tulu_c1)

        tulu_carved, tulu_embs, post_embed_non_mc_dropped = carve_tulu3_streamed(
            tulu_c1,
            pass_specs=(
                ("warmup_single", 5000, 2500),
                ("replay_tulu", 1200, 600),
                ("neutral_val", 100, 50),
            ),
            eval_emb_t=eval_emb_t,
            embed_fn=embed_fn,
            cfg=cfg,
        )
        print(
            f"[stage2_data] Priority 1+2 complete (const=2400+200, tulu3=5000+1200+100, non_mc_dropped={post_embed_non_mc_dropped})",
            flush=True,
        )
        for split_rows in tulu_carved.values():
            for r in split_rows:
                carved_prompts.add(str(r["_u_norm"]))

        neutral_val_rows = [_strip_internal_fields(r) for r in tulu_carved["neutral_val"]]
        nv_u, nv_f = tulu_embs["neutral_val"]

        # ------------------------------------------------------------------
        # Priority 3: HuggingFaceTB/smoltalk (systemchats-30k)
        # Carve 3,400 rows: 3,000 for warmup_train + 400 (25%) for multi-turn/system replay!
        # ------------------------------------------------------------------
        ds_smol = load_dataset(
            "HuggingFaceTB/smoltalk",
            "systemchats-30k",
            split="train",
            revision=HF_REVISIONS["HuggingFaceTB/smoltalk"],
        )
        smol_step_a: list[dict[str, Any]] = []
        for row in ds_smol:
            try:
                msgs = normalize_messages(row)
            except ZeroClippingError:
                continue
            if msgs[0]["role"] != "system":
                continue
            if sum(1 for m in msgs if m["role"] == "user") < 2:
                continue
            if _non_ws_len(msgs[-1]["content"]) < cfg.min_final_reply_non_ws_chars:
                continue
            if _SMOLTALK_SCRUB_RE.search(msgs[0]["content"]):
                continue
            if any(_SMOLTALK_SCRUB_RE.search(m["content"]) for m in msgs if m["role"] == "assistant"):
                continue
            smol_step_a.append(
                {
                    "row_id": _stable_row_key(row, msgs),
                    "source": "smoltalk_systemchats",
                    "is_math_code": False,
                    "messages": msgs,
                }
            )

        smol_c1, smol_rej = _prepare_pool_step_b_c1(
            smol_step_a,
            tokenizer=tokenizer,
            cfg=cfg,
            eval_ngrams=eval_ngrams,
            carved_prompts=carved_prompts,
            label="smoltalk",
            dedup_key_fn=lambda r: str(r["row_id"]),
        )
        length_rejection_rates["smoltalk"] = smol_rej
        smol_c1.sort(key=lambda r: str(r["row_id"]))
        random.Random(42).shuffle(smol_c1)

        smol_picked, smol_u_all, smol_f_all = _stream_filter_candidates(
            smol_c1, need=3400, eval_emb_t=eval_emb_t, embed_fn=embed_fn, cfg=cfg
        )
        print("[stage2_data] Priority 3 complete (smoltalk=3000 warmup + 400 multi-turn/system replay)", flush=True)

        smol_wu_rows = [_strip_internal_fields(r) for r in smol_picked[:3000]]
        smol_wu_u, smol_wu_f = smol_u_all[:3000], smol_f_all[:3000]
        smol_rp_rows = [_strip_internal_fields(r) for r in smol_picked[3000:3400]]
        smol_rp_u, smol_rp_f = smol_u_all[3000:3400], smol_f_all[3000:3400]

        # Stratify replay (1,200 Tulu-3 + 400 SmolTalk = 1,600) evenly across 4 shards (100 SmolTalk + <=150 mc/shard)
        rp_tulu_tagged = [{**r, "_orig_idx": i} for i, r in enumerate(tulu_carved["replay_tulu"])]
        rp_smol_tagged = [{**r, "_orig_idx": 1200 + i} for i, r in enumerate(smol_rp_rows)]
        rp_u_combined = torch.cat([tulu_embs["replay_tulu"][0], smol_rp_u], dim=0)
        rp_f_combined = torch.cat([tulu_embs["replay_tulu"][1], smol_rp_f], dim=0)

        tulu_strat, _ = stratify_replay_round_robin(rp_tulu_tagged, num_shards=cfg.num_circuits, seed_base=42)
        smol_strat, _ = stratify_replay_round_robin(rp_smol_tagged, num_shards=cfg.num_circuits, seed_base=142)
        t_per = len(tulu_strat) // cfg.num_circuits
        s_per = len(smol_strat) // cfg.num_circuits
        replay_strat: list[dict[str, Any]] = []
        replay_shard_mc_counts: list[int] = []
        for k in range(cfg.num_circuits):
            sh_k = tulu_strat[k * t_per : (k + 1) * t_per] + smol_strat[k * s_per : (k + 1) * s_per]
            random.Random(42 + k).shuffle(sh_k)
            replay_shard_mc_counts.append(sum(1 for r in sh_k if bool(r.get("is_math_code"))))
            replay_strat.extend(sh_k)
        rp_order = [int(r["_orig_idx"]) for r in replay_strat]
        replay_u = rp_u_combined[rp_order]
        replay_f = rp_f_combined[rp_order]
        replay_rows = [_strip_internal_fields(r) for r in replay_strat]

        # Combine warmup_single (5000) + smoltalk (3000) and shuffle once with fresh Random(42)
        wu_single_rows = [_strip_internal_fields(r) for r in tulu_carved["warmup_single"]]
        wu_combined = wu_single_rows + smol_wu_rows
        wu_u_all = torch.cat([tulu_embs["warmup_single"][0], smol_wu_u], dim=0)
        wu_f_all = torch.cat([tulu_embs["warmup_single"][1], smol_wu_f], dim=0)
        wu_idx = list(range(len(wu_combined)))
        random.Random(42).shuffle(wu_idx)
        warmup_train_rows = [wu_combined[i] for i in wu_idx]
        wu_u = wu_u_all[wu_idx]
        wu_f = wu_f_all[wu_idx]

        # ------------------------------------------------------------------
        # Final Hard Stage 0 Verification & Atomic Write
        # ------------------------------------------------------------------
        all_splits: dict[str, tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor]] = {
            "warmup_train": (warmup_train_rows, wu_u, wu_f),
            "align_train": (align_train_rows, torch.cat(at_u_list, dim=0), torch.cat(at_f_list, dim=0)),
            "align_val": (align_val_rows, torch.cat(av_u_list, dim=0), torch.cat(av_f_list, dim=0)),
            "replay": (replay_rows, replay_u, replay_f),
            "neutral_val": (neutral_val_rows, nv_u, nv_f),
        }

        decontam_summary: dict[str, Any] = {}
        clipped_total = 0
        for name, (rows, ue, fe) in all_splits.items():
            zc = assert_zero_clipping(rows, tokenizer, cfg)
            clipped_total += int(zc["clipped_rows"])
            decontam_summary[name] = assert_decontaminated(
                rows,
                eval_texts,
                cfg,
                train_user_embeddings=ue,
                train_full_embeddings=fe,
                eval_embeddings=eval_emb,
                require_embeddings=True,
            )
        for name, (rows, _, _) in all_splits.items():
            atomic_write_jsonl(d_dir / f"{name}.jsonl", rows)

        manifest = {
            "config_hash": cfg.config_hash(),
            "dry_run": False,
            "counts": {k: len(v[0]) for k, v in all_splits.items()},
            "clipped_train_rows": clipped_total,
            "length_rejection_rates": length_rejection_rates,
            "replay_shard_mc_counts": replay_shard_mc_counts,
            "post_embed_non_mc_dropped": int(post_embed_non_mc_dropped),
            "decontam": decontam_summary,
        }
        atomic_write_json(d_dir / "dataset_manifest.json", manifest)
        return manifest
    finally:
        if owned_embedder is not None:
            owned_embedder.unload()
