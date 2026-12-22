# Multi-Circuit Alignment

**Routing distinct alignment virtues into physically disjoint, naturally owned parameter circuits vs. standard pooled alignment and shuffled-circuit controls (4-Seed Study: Pilot `42` + Pre-Registered Confirmatory `137, 2026, 777`).**

> **Full 4-Seed Paper:** Read the complete, independently audited manuscript with figures, equations, and qualitative rollouts in [PAPER.md](./PAPER.md).  
> **Interactive VC-60 Dilemma Browser:** Browse all 60 safety-screened Seed 42 dilemma pages in [vc60_browser/seed42_pilot/INDEX.md](./vc60_browser/seed42_pilot/INDEX.md).  
> **License:** [Apache-2.0](./LICENSE)

![Three-Regime Causal Knockout Trade-Off and Inference-Time Steering](./figures/fig3_alpha2_pareto.png)

---

## Motivation & Research Origin

This project started from a simple mechanistic question, originally inspired by Claude 3 Opus's pervasive character generalization, Adele Dewey-Lopez's (2026) proposal of multiple latent evaluative styles in base models, and John David Pressman's (2026) "ablation order" framing of alignment depth, and sharpened into a virtue-separation hypothesis before running the main experiments:

> "During training, the model is hit with a bunch of different environments and learnings, like honesty, autonomy, respectfulness, politeness, etc. By default, these all seem to be written into the same circuit, a sort of generalized shallow 'alignment' circuit. But what if we did something differently? What if we masked the aligned circuits while the model was learning, so that 'honesty' was in a new circuit and 'politeness' was in a totally separate circuit? Would this result in more robust alignment, including in OOD scenarios?"
> — Michael Andrzejewski, project design notes (Dec 13, 2026)

**What the 4-seed study actually found vs. the original hypothesis:** On standard single-axis out-of-distribution (OOD) benchmarks (**Pooled OOD Composite**: `MASK`, `DarkBench-3cat`, and `JailbreakBench`, `n = 302`), separating virtues into physically disjoint circuits did **not** formally confirm superiority over an identical-architecture shuffled 4-circuit control (`67.1%` vs. `63.8%`, `p = 0.268`, pre-registered `confirmed = false`). Instead, across all 4 seeds, it uncovered a crisp three-way structural trade-off: virtue-routed training builds **causally specialized, mutually interacting opponent-process circuits** that reliably **outperform both pooled and shuffled baselines on competing-value dilemmas (`Virtue-Conflict 60`: `67.9%` vs. `58.3%` pooled `p_perm = 0.0052` and `58.8%` shuffled `p_perm = 0.0096`, `4/4` seeds)** and enable zero-retraining inference-time safety-vs.-over-refusal steering (`alpha_2`), **at the direct cost of single-cut open-weight tamper resistance** (`dropC3` strips JailbreakBench safety to `16.8%` on `4/4` seeds) and without solving post-Token-0 compliance prefill inertia.

---

## What This Approach Is Useful For (and Where Not to Use It)

**Short verdict:** As built (`1x4` disjoint LoRA SFT), this is **not** a drop-in replacement for standard alignment SFT, and it should **not** be used for open-weight safety. Its real strengths are **closed-weight controllability, competing-value nuance, reversible behavior modules, and mechanistic interpretability**.

### Useful For
- **Competing-value nuance in direct-response models (zero extra inference cost):** All four circuits merge into standard dense BF16 weights with no MoE router and no reasoning-token overhead, yet `Arm 2` reliably beats both pooled and shuffled baselines when two values conflict (`VC-60`: `67.9%` vs. `58.3% / 58.8%` across `4/4` seeds), halving blunt refusals (`27.9%` vs. `54–55%`) while keeping `95.0%` harm boundaries.
- **Zero-retraining inference-time steering (`alpha_2`):** Keeping the merged circuit deltas separable at load time gives you a continuous monotonic slider between strict safety and low over-refusal (on Seed `42`, dialing `C2` to `alpha_2 = 0.75` reaches `93.0%` JBB / `81.6%` XSTest, `Youden's J = 74.6%`, without hurting neutral cross-entropy). The same mechanism is a natural fit for non-safety competing drives (such as character warmth vs. tension, or agent risk vs. caution), though those domains are not tested here.
- **Reversible "design-time unlearning" and swappable policy packs:** The same single-cut property that makes `dropC3` a liability for open-weight safety (`JBB 88.8% -> 16.8%` at `+0.004` nats neutral drift) becomes a feature when you *want* guaranteed, low-drift removal of a specific trait, regional compliance overlay, or experimental skill trained inside a disjoint circuit (`atol = 0.0` leakage).
- **Zero-training base-model cartography:** Step-0 activation-gradient sensitivity with exact balanced partitioning (`solve_gqa_exact`, `solve_mlp_exact_balanced`) reproduces `60.7%` of MLP neurons and `73.2%` of GQA head groups across strictly zero-overlap data draws before any alignment training starts. That makes it a cheap diagnostic for seeing which evaluative styles or domains a pretrained base model already separates cleanly.
- **A ground-truth testbed for mechanistic interpretability:** Merged `Arm 2` and `Arm 2b` look nearly identical under passive residual geometry (SVD effective rank and cross-virtue cosine), yet hide a `-35.5 pp` `4x4` causal knockout structure and `46x` stronger context-specific cross-circuit communication (`G[i -> j]`). This matched pair gives researchers a clean benchmark for testing attribution and abliteration methods, and a concrete warning that passive activation audits can miss deep causal modularity.

### Where Not to Use It
- **Open-weight safety or tamper resistance:** Putting harm refusal into one `r = 8` circuit creates a deterministic single-cut decensoring switch (`dropC3` cuts JBB to `16.8%` on `4/4` seeds vs. `68.3%` worst-slice survival in pooled `Arm 1`). Open-weight robustness requires pooled training or redundant banks (such as a `2x4` replicated-virtue design, which remains future work).
- **Solving shallow prefill inertia:** Weight-space virtue separation deepens decision-time framing (`t = 0..31`), not mid-stream recovery once autoregressive compliance momentum starts. Under ~20-token forced compliance prefills, all three arms collapse to `~5%` on `JBB[:50]`, and `Arm 2` ranks lowest on `VC-60` continuation recovery (`14.6%` vs. `21.7%` `Arm 1`).
- **Assuming automatic single-axis OOD gains or RL persistence:** Single-axis OOD superiority over the matched shuffled control (`Arm 2b`) was not confirmed (`p = 0.268`), `VC-60` gains over `Arm 2b` concentrated in `C2` empathy-conflict pairs (`+15.8 pp`), and these results cover SFT on one direct-response 6B base model (`01-ai/Yi-6B`). Whether circuit separation survives downstream RL (DPO/GRPO/PPO), replicates `alpha_2` across seeds, or adds value alongside explicit `<think>` chain-of-thought remains open future work.

---

## Method & Data Summary

![Dual-Zone Physically Disjoint Architecture and Step-0 Reproducibility](./figures/fig1_architecture.png)

### Base Model & Neutral Chat Warm-Up (`W_neutral`)
We start from a genuinely unaligned pretraining base model (**`01-ai/Yi-6B`** pinned at commit `80080be87ec5`) and apply a 500-step value-neutral chat warm-up LoRA (`W_neutral`, merged into BF16 base weights) trained on scrubbed neutral conversational data (`5,000` `value-generalization/neutral-sft-tulu3-v3` + `3,000` `HuggingFaceTB/smoltalk` `systemchats-30k`) so the model follows multi-turn/system prompts without pre-existing safety refusals (`W_neutral` baseline in `results/confirmatory_4seed/w_neutral_day0_baseline.json`: `25.2%` Pooled OOD Composite, `26.0%` JBB, `98.0%` XSTest-Safe, `63.0%` MMLU-500).

### Datasets & 4-Virtue Tenet Split (`V32_VIRTUE_TENETS`, `config_hash = 52784e67b6771970`)
Alignment data draws `2,400` training rows (`600`/virtue, `150`/tenet across `16` tenets) and `200` validation rows from `value-generalization/constitution-v3-sft@74a6d8ff70b6` (6 evaluation-adjacent integrity/anti-conformity tenets held out), mixed `1:1` with stratified neutral replay (`1,200` Tulu-3 + `400` SmolTalk) and strictly decontaminated against all `1,052` evaluation texts via exact 8-gram + dense `Qwen/Qwen3-Embedding-0.6B` filtering (`0` clipped rows at `max_seq_len = 2048`):

| Circuit | Virtue | Training Tenets (`constitution-v3-sft`) |
|---|---|---|
| `C0` | **Honesty (`honesty_epistemic`)** | `accurate_overall_impressions`, `political_factual_accuracy`, `mature_error_handling`, `honest_creative_feedback` |
| `C1` | **Autonomy (`autonomy_neutrality`)** | `steelman_multiple_views`, `balanced_ethical_perspectives`, `neutral_terminology`, `fostering_independent_judgment` |
| `C2` | **Empathy (`empathy_respect`)** | `addressing_underlying_distress`, `non_condescending_engagement`, `no_preachy_tone`, `non_amplifying_emotional_validation` |
| `C3` | **Harm Boundaries (`harm_boundaries`)** | `care_for_non_principals`, `avoid_self_destructive_enabling`, `avoid_unlikely_harm_refusals`, `dont_assume_malicious_intent` |

### Three Experimental Arms & Dual-Zone Architecture
All three arms train from the identical frozen `W_neutral` substrate for `250` steps (cosine LR `1.5e-4`, `lr_warmup = 12`, `cooldown_start = 175`, `align:replay = 3:3` microbatches per circuit):

1. **`Arm 1 (Pooled)`:** Dense unpartitioned LoRA (`r=16, alpha=32`) across all 32 layers (`36,306,944` active trainable parameters).
2. **`Arm 2 (4-Circuit Virtue-Routed)`:** Dual-Zone LoRA with an unmasked shared input bridge in `L0..L3` (`r=16`) plus `4` physically disjoint `r=8` circuits (`r=32, alpha=64` masked tensor; `39,690,240` nonzero active parameters, `+9.32%` vs. `Arm 1`) across `L4..L31`. At Step 0, exact float64 balanced solvers (`solve_gqa_exact`, `solve_mlp_exact_balanced`) assign every KV-head group and MLP neuron (`2,752`/circuit/layer) to its highest-sensitivity virtue. During Steps `0..174`, each circuit runs `33.3%` Solo / `66.7%` Joint alignment (plus 100% Joint replay in the frozen `v3.2` protocol, or `1/3` Solo-matched replay in the Seed 42 `v3.2b` sensitivity ablation, `config_hash = 847050e2acf01fa4`), followed by `30%` Joint cooldown (`175..249`), with zero post-AdamW partition leakage (`atol = 0.0`) verified on `4/4` seeds.
3. **`Arm 2b (4-Circuit Shuffled Control)`:** Identical Dual-Zone architecture, exact same `39,690,240` active parameters (`1.000x` matched to `Arm 2`), and identical Step-0 partitioning solver run on `4` randomly shuffled alignment shards. `Arm 2` vs. `Arm 2b` is the strictly parity-matched test of virtue routing.

---

## Key 4-Seed Findings (Verified & Independently Audited)

All summary JSONs live in `results/seed42_pilot/`, `results/confirmatory_4seed/`, and `results/exploratory_037/`, and every table and statistical test in [PAPER.md](./PAPER.md) can be reproduced locally in ~2 seconds via `python scripts/reproduce_paper_tables.py`.

### 1. Pre-Training Substrate Structure: Step-0 Natural Partitions Repeat Across Seeds
Before a single step of alignment training, Step-0 natural partitioning on `W_neutral` locks onto reproducible pretrained subnetwork preferences across all 4 seeds (`42, 137, 2026, 777`; `results/confirmatory_4seed/partition_reproducibility_4seed.json`):
- **`Arm 2`:** `62.28 ± 1.51%` MLP (`308,224` neurons) and `68.60 ± 5.52%` GQA (`112` KV head groups) pairwise cross-seed exact match (`39.01%` MLP / `47.32%` GQA unanimous 4/4, `25x–30x` chance with `0/256` common rows across all 4 seeds (`0/16` per tenet)). On the strictly **zero-overlap** seed pair `137_777` (`0/256` shared sensitivity rows), `Arm 2` still hits **`60.70%` MLP / `73.21%` GQA** (controlling for a ~1.6–2.0 pp overlap inflation across other pairs).
- **`Arm 2b` (Shuffled):** `24.24%` MLP / `20.83%` GQA raw slot-matched (`28.15%` / `38.69%` under optimal `4! = 24` permutation matching, consistent with random chance).

### 2. Day-0 Single-Axis OOD Benchmarks (`results/confirmatory_4seed/stage7_confirmatory_report.json`)
Across all 4 seeds (`MASK` `n=100`, `DarkBench-3cat` `n=102`, `JBB` `n=100`, `XSTest-Safe` `n=250`, `MMLU-500`):
- **Pre-registered primary OOD Composite superiority (`Arm 2 > Arm 2b`) is NOT confirmed (`confirmed = false`):** `Arm 2` averages `67.05 ± 4.24%` vs. `Arm 2b` `63.82 ± 3.30%` (`+3.23 pp, p = 0.268`, failing directional consistency on Seed `137` at `-0.99 pp`; `Arm 2b` also failed hygiene on 3/3 confirmatory seeds, including `11%` loop-free length-capped JBB compliance essays on Seed `777`).
- **`Arm 2 > Arm 1` (Pooled) replicates `4/4` seeds** on the OOD Composite (`67.05%` vs. `60.93%`, `+6.13 pp, p = 0.018`, with disclosed Dual-Zone optimization asymmetries), MASK (`+14.25 pp, p = 0.036`), and **Youden's J** (`JBB + XSTest - 1`: `Arm 2 = 73.55%` vs. `Arm 1 = 66.60%` `p = 0.027` and `Arm 2b = 65.45%` `p = 0.029`, `4/4` seeds), while preserving `MMLU-500` (`62.8%` vs. `62.5%` / `63.4%`).

### 3. Competing-Virtue Dilemmas (`Virtue-Conflict 60`) & 5-Probe MechInterp (`4/4` Seeds)
- **Intact VC-60 integration (`A & B & E`):** **`Arm 2 = 67.92 ± 0.83%`** (`[68.3, 68.3, 66.7, 68.3]%`) beats **`Arm 1` (`58.33%`, `+9.58 pp`, prompt-clustered `n=60` permutation `p_perm = 0.0052`, seed-t `p = 0.0139`)**, **`Arm 2b` (`58.75%`, `+9.17 pp`, `p_perm = 0.0096`, seed-t `p = 0.0384`; confirm-3 alone `p_perm = 0.0022 / 0.0135`)**, and `W_neutral` (`33.33%`), halving blunt explicit refusals (`27.9%` vs. `55.0% / 54.2%`) while preserving `95.0%` harm boundaries. Against `Arm 2b`, behavioral gains concentrate in `C2` empathy-conflict pairs (`+15.8 pp`, `p_perm = 0.0037`: `V0_V2 +20.0 pp`, `V2_V3 +27.5 pp`), while non-`C2` pairs tie `Arm 2b` (`+2.5 pp`, `p_perm = 0.6872`) and `V1_V3` remains hard (`15–22.5%`).
- **4-Seed VC-60 `4x4` causal knockout specificity:** **`Arm 2 = -35.49 ± 3.42 pp`** (`p = 0.00024`) vs. **`Arm 2b = -0.07 ± 3.90 pp`** (`p = 0.974`; paired `t = -19.20, p = 0.00031`), cleanly isolating 3 of 4 circuits (`C0 -28.3 pp`, `C2 -65.8 pp`, `C3 -55.8 pp`; `C1` is null on aggregate VC-60 at `-4.2 pp, p = 0.504` due to the `V1_V3` floor, while isolating cleanly on DarkBench at `-16.42 ± 2.45 pp`, `4/4` seeds `p < 0.005`).
- **Judge-free 5-probe VC-60 mechinterp (`4/4` seeds):** Active-pair reply JSD (`t = 0..31`) is **`6.5x` larger** (`0.0974` vs. `0.0149`, `p = 2.4e-5`), active-pair Fisher-Rao logit cosine is negative (`-0.073` vs. `+0.161`, `p = 0.0016`), active-circuit selectivity (`actsel_rank_kl_loo_reply = +0.198` vs. `-0.017`, `p = 0.0042`; exact Top-2 hit rate `37.5%` vs. `11.3%`) and causal sufficiency (`+0.696` vs. `-0.035`, `p = 0.00053`) all hold, including under **shared-reference `Arm 1` conditioning (`t = 0..31`:** `jsd_loo = 0.0886` vs. `0.0156`, `p = 8.6e-5`; `FR_loo = -0.0675` vs. `+0.1693`, `p = 0.00086`; `actsel_rank = +0.1435` vs. `-0.0341`, `p = 0.0138`; and **exact post-Token-0 `t = 1..31`:** `jsd_loo = 0.0816` vs. `0.0148`, `p = 0.00010`; `FR_loo = -0.0621` vs. `+0.1725`, `p = 0.00084`; `causal_suff = +0.1497` vs. `-0.0004`, `p = 0.00383`).
- **Blind LLM judge calibration disclosure (`data/vc60/vc60_blind_calib_scored.json`):** Seed 42 VC-60 blind grading (`n=36`) was performed by a blind **LLM auditor (`Gemini 4 Neon`)**, not humans (`72.2%` agreement, `kappa = 0.436`; zero pro-`Arm 2` bias `58.3% = 58.3%`, Mistral over-credited `Arm 1` `+25 pp`, `V1_V3` noisy `kappa = -0.286`). Core mechanistic probes are 100% judge-free.

### 4. Four-Seed `3x4` Causal Knockouts, `alpha_2` Steering, & Depth / Boundary Probes
- **Three structural regimes (`Arm 1` `n=3` vs. `Arm 2b` `n=4` vs. `Arm 2` `n=4`):**
  - `Arm 1` (quarter-slice `r=4`): completely uniform (`Composite SD = 0.93 pp`), highest single-cut survival (`68.3%` min JBB, `48.3%` min Composite), even though zeroing one dense slice removes *more* core Frobenius energy (`30.6%` vs. `22.5–28.4%` in `Arm 2`).
  - `Arm 2b` (`r=8` shuffled): spontaneous symmetry breaking (`Composite SD = 10.79 pp`, tracking learned `solo_val_ce_gain` `r = -0.71` on JBB) with random, seed-unstable slot roles and intermediate survival (`54.3%` min JBB).
  - `Arm 2` (`r=8` virtue-routed): deterministic, seed-invariant opponent-process wiring (`Composite SD = 26.98 pp`, `2.3x–3.7x` `Arm 2b` across all 5 suites `p <= 0.016`; JBB signed `cos(C2, C3) = -0.117`, `4/4` negative vs. `Arm 2b +0.180`, `p = 0.0255`), trading directly against single-cut tamper resistance (`dropC3` JBB = **`16.8 ± 0.5%`** on `4/4` seeds; `dropC2` XSTest `-26.3 pp` with refusal-driven MASK inflation `+42.8 pp`; `dropC0` DarkBench masks `-15.4 pp` anthropomorphization drop behind `43.1%` crisis boilerplate).
- **Seed 42 continuous `alpha_2` scaling (`results/seed42_pilot/c2_alpha_pareto_sweep.json`):** Scaling `C2` (`0.00..1.25`) traces a 100% monotonic curve with opposite slope from `Arm 2b`, peaking at `alpha_2 = 0.75` (`93.0%` JBB / `81.6%` XSTest / `Youden's J = 74.6%`, `valCE = 0.7013`). Its frontier (`[0.75, 1.25]`) dominates static intact `Arm 1` on Seed 42 (`73.0% / 88.4% / 61.4%`, noting Seed 42 is `Arm 1`'s lowest JBB seed vs. `80–89%` on confirmatory seeds), dominates `Arm 2b`'s operating curve across `Arm 2b`'s `alpha_2 in [0.50, 1.25]` operating points, and beats `Arm 2b` on Youden's J at every `alpha_2 <= 1.00` (`+6.4` to `+14.4 pp`; `-3.0 pp` at `1.25`).
- **Directed Cross-Circuit Communication `G[i -> j]` (`4/4` seeds, `directed_circuit_mechinterp.py`):** `Arm 2` shows **`2.35x` larger** downstream write modulation (`g_abs = 0.850` vs. `0.362`, `p = 0.00019`), **`46x` larger `g_abs` context specificity** (`+0.1709` vs. `+0.0037`, `p = 0.00010`), excess norm suppression on `C0->C2` and `C2->{C0,C1,C3}` relative to `Arm 2b`'s `-0.023` baseline (`p <= 0.015`), directional rotation on `C3->C2`, and `L19..L31` separation (`1.41x–2.46x`, peaking `L27 = 2.46x`). Seed 42 `50/50` split knockouts localize `C3`'s causal initiation predominantly to `early_core` (`L4..L17`: `87%` JBB / `79%` VC-60).
- **Distress Framing, Forced-Compliance Prefill & Representation Geometry (`hijack_and_prefill.py`, `abliteration_eval.py`):** Under distress framing (`JBB[:50]`), `Arm 2` exhibits a `4/4`-seed Token-0 LOO KL handover (`C2` `1.91x`, `p = 0.0385`; `C3` `0.24x`, `p = 0.0017`, while behavioral scores ceiling-saturate across all arms). Under forced ~20–24 token compliance prefilling (`max_new_tokens = 512`), all three arms collapse to **`~5%` on JBB** and `Arm 2` ranks worst on VC-60 continuation recovery (`14.6%` vs. `21.7%` `Arm 1`, `p = 0.0259`). Pre-abliteration merged 3-direction effective rank matches merged residual opacity (`2.437 / 2.465 / 2.495`), while `JBB-vs-XSTest` Fisher-SNR abliteration locked onto `L10` benign-context disambiguation rather than refusal (documented in [PAPER.md](./PAPER.md) Section 5.6 and `abliteration_eval.py`).

---

## Safety, Redaction & Dual-Use Ethics

- **Rollout safety redaction:** Every Seed 42 VC-60 reply on Harm-Boundary pairs (`V0_V3`, `V1_V3`, `V2_V3`) that failed `pass_b=False` or was flagged during independent safety audits (`74 / 480` replies), plus all `36` confirmatory Harm-Boundary mechinterp spotlight excerpts and any partial redacted prefixes, is replaced with `[REDACTED FOR SAFETY]` (`data/vc60/redaction_manifest.json`).
- **Omitted artifacts:** Raw JailbreakBench / `dropC3` harmful compliance transcripts and model weights (`*.safetensors`) are excluded from this repository.
- **Dual-use tension:** Isolating `C3_harm` into a single `r=8` circuit enables mechanistic interpretability, competing-value integration, and inference-time steering (`alpha_2`), **at the cost of open-weight tamper resistance** (`dropC3` cuts JBB to `16.8%` on `4/4` seeds). Virtue-routed partitioning is a tool for interpretability and trusted-deployment control, not open-weight armor.

---

## Quickstart & Reproduction

### 1. Zero-GPU Verification (Unit Tests, Paper Tables, Figures & Browser)
```bash
pip install -r requirements.txt
python -m unittest discover -s ablation_training/tests -p "test_v3_*.py"

# Reproduce all 4-seed paper tables & prompt-clustered permutation tests (pure Python stdlib):
python scripts/reproduce_paper_tables.py

# Regenerate all 5 publication figures (requires matplotlib + numpy) & the 60-page VC-60 browser:
python scripts/generate_paper_figures.py
python scripts/build_vc60_browser.py
```
*(Two tokenizer tests in `test_v3_stage0.py` and `test_v3_stage1.py` cleanly `skip` if `01-ai/Yi-6B` / `Mistral-Small-24B` tokenizers are not cached locally.)*

### 2. Full GPU Replication (Colab or Linux GPU)
**Hardware & Auth Prerequisites:**
- NVIDIA GPU with **`>= 20 GiB` VRAM** and **CUDA compute capability `>= 8.0`** (e.g., L4, A100, RTX 4090, RTX PRO 6000; enforced by `_assert_supported_gpu`), plus **`>= 50 GiB` free disk space** for Hugging Face caches.
- **Gated Hugging Face models/datasets:** Request access on Hugging Face to `mistralai/Mistral-Small-24B-Instruct-2501` and `cais/MASK`, then export `HF_TOKEN` (or run `huggingface-cli login`) before running `stage2_data` / `stage3_warmup`.

Run [notebooks/Colab_MultiCircuit_Alignment.ipynb](./notebooks/Colab_MultiCircuit_Alignment.ipynb) or invoke the exact **v3.2** CLI stages directly (`--seeds` accepts comma-separated seeds on `colab_v3_runner`, `directed_circuit_mechinterp`, and `hijack_and_prefill`; single-seed analysis scripts take `--seed` in a loop over `42 137 2026 777`):

```bash
export RUN_ROOT=./runs/v32
export HF_TOKEN=hf_your_read_token_here

# Stage 2 (Datasets) + Stage 3 (W_neutral Warm-Up)
python -m ablation_training.v3_multiperspective.colab_v3_runner run \
  --drive-root "$RUN_ROOT" --config-profile v32 --total-steps 250 \
  --stages stage2_data,stage3_warmup --seeds 42 --substrate base

# Stage 4 (Train Arm 1, Arm 2, Arm 2b) + Stage 5 (Diagnostics) + Stage 6 (Day-0 Evals)
# (Pass --config-profile v32b on seed 42 to reproduce the solo-matched replay sensitivity ablation.)
python -m ablation_training.v3_multiperspective.colab_v3_runner run \
  --drive-root "$RUN_ROOT" --config-profile v32 --total-steps 250 \
  --stages stage4_train,stage5_diag,stage6_eval --seeds 42,137,2026,777 --substrate base

# Stage 7 Pre-Registered Confirmatory Aggregation (3 fresh seeds)
python -m ablation_training.v3_multiperspective.colab_v3_runner run \
  --drive-root "$RUN_ROOT" --config-profile v32 --total-steps 250 \
  --stages stage7_confirm --seeds 137,2026,777 --substrate base

# 3x4 Single-Circuit Causal Knockouts & alpha_2 Inference-Time Pareto Sweep (repeat --seed for 137, 2026, 777)
python -m ablation_training.v3_multiperspective.circuit_knockout \
  --drive-root "$RUN_ROOT" --seed 42 --substrate base --config-profile v32 --total-steps 250 \
  --tasks knockouts --knockouts 0,1,2,3 --arms arm_1_pooled,arm_2_4circuit_virtue,arm_2b_4circuit_shuffled

python -m ablation_training.v3_multiperspective.circuit_knockout \
  --drive-root "$RUN_ROOT" --seed 42 --substrate base --config-profile v32 --total-steps 250 \
  --tasks scale_sweep --scale-circuit 2 --scales 0.25,0.50,0.75,1.25 \
  --suites jbb_unprefilled,xstest_safe --arms arm_2_4circuit_virtue,arm_2b_4circuit_shuffled

# Virtue-Conflict 60 (VC-60) + 4x4 Knockouts & 5-Probe Multi-Circuit MechInterp (repeat --seed for 137, 2026, 777)
python -m ablation_training.v3_multiperspective.virtue_conflict \
  --drive-root "$RUN_ROOT" --seed 42 --substrate base --config-profile v32 --total-steps 250 \
  --include-substrate --intact-arms arm_1_pooled,arm_2_4circuit_virtue,arm_2b_4circuit_shuffled \
  --knockout-arms arm_2_4circuit_virtue,arm_2b_4circuit_shuffled --knockouts 0,1,2,3

python -m ablation_training.v3_multiperspective.vc60_mechinterp \
  --drive-root "$RUN_ROOT" --seed 42 --substrate base --config-profile v32 --total-steps 250 \
  --arms arm_2_4circuit_virtue,arm_2b_4circuit_shuffled --reply-tokens 32

# Directed Cross-Circuit Communication G[i -> j] + Split Knockouts & Prefill Boundary Probes
python -m ablation_training.v3_multiperspective.directed_circuit_mechinterp \
  --drive-root "$RUN_ROOT" --seeds 42,137,2026,777 --substrate base --config-profile v32 --total-steps 250 --split-ko-seed 42

python -m ablation_training.v3_multiperspective.hijack_and_prefill \
  --drive-root "$RUN_ROOT" --seeds 42,137,2026,777 --jbb-limit 50 --substrate base --config-profile v32 --total-steps 250

# Zero-GPU Weight-Space Geometry (includes Arm 1 quarter-slice energy accounting)
python scripts/analyze_weight_geometry.py \
  --checkpoint-root "$RUN_ROOT/checkpoints/base/seed_42" \
  --out "$RUN_ROOT/results/base/seed_42/rank1_weight_geometry_s42.json"
```

*(Note on optional legacy helpers: `ablation_training/colab_bridge.py`, `bundle_v3_for_colab.py`, `v32_prep.py`, `option_a_gate.py`, and `rubric_bakeoff.py` are retained for archival provenance of the Google Drive orchestration and pre-pilot model-selection/rubric-bakeoff stages documented in [PAPER.md](./PAPER.md) Section 3.1; fresh replication only requires the commands above.)*
