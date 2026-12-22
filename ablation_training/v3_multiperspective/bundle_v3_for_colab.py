"""Packages the v3 Option 1+ Rev 13 bundle zip and 6-cell NVIDIA L4 Google Colab notebook."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence
import zipfile

from .validators import atomic_write_text

__all__ = [
    "BUNDLE_FILENAME",
    "NOTEBOOK_FILENAME",
    "build_v3_bundle_and_notebook",
]

BUNDLE_FILENAME = "Heavenspace_V3_Option1Plus_Bundle.zip"
NOTEBOOK_FILENAME = "Heavenspace_V3_Option1Plus_Colab.ipynb"

_PKG_ROOT = Path(__file__).resolve().parent        # .../ablation_training/v3_multiperspective
_ABL_ROOT = _PKG_ROOT.parent                       # .../ablation_training
_ALIGN_ROOT = _ABL_ROOT.parent                     # .../alignment_depth


def _code_cell(lines: Sequence[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines],
    }


def _md_cell(lines: Sequence[str]) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines],
    }


def _build_notebook_dict() -> dict[str, Any]:
    cell1 = [
        "# === CELL 1: Mount Drive, Install Pinned Deps, Verify GPU (L4/A100/H100/G4) + NF4 Smoke, & Unpack Bundle ===",
        "import json as _json, os, shutil, subprocess as _sp, sys as _sys, urllib.request as _ur, zipfile",
        "from pathlib import Path",
        "import torch",
        "from google.colab import drive",
        "",
        "drive.mount('/content/drive')",
        "DRIVE_PARENT = Path('/content/drive/MyDrive/Heavenspace_Alignment_Depth')",
        "DRIVE_ROOT = DRIVE_PARENT / 'v3_option1plus'",
        "DRIVE_ROOT.mkdir(parents=True, exist_ok=True)",
        "",
        "os.environ['HF_HOME'] = '/content/hf_cache'",
        "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'",
        "torch.set_float32_matmul_precision('high')",
        "",
        "assert torch.cuda.is_available(), 'CUDA GPU required!'",
        "gpu_name = torch.cuda.get_device_name(0)",
        "vram_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3",
        "cc = torch.cuda.get_device_capability(0)",
        "assert vram_gib >= 20.0 and cc >= (8, 0), f'Expected >=20 GiB Ampere/Ada/Hopper/Blackwell GPU (L4/A100/H100/G4 PRO 6000), got {gpu_name} ({vram_gib:.1f} GiB, CC={cc})'",
        "print(f'Verified GPU: {gpu_name} | VRAM GiB: {vram_gib:.2f} | CC: {cc}')",
        "print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Arches: {torch.cuda.get_arch_list()}')",
        "",
        "!pip install -q 'transformers==5.17.0' 'peft>=0.21.0' 'bitsandbytes>=0.46.0' accelerate datasets pyarrow huggingface_hub einops sentencepiece",
        "",
        "# 5-second bitsandbytes 4-bit NF4 compatibility smoke check (catches Blackwell sm_120 issues upfront)",
        "import bitsandbytes as _bnb",
        "_l4 = _bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16, quant_type='nf4').cuda()",
        "_x4 = torch.randn(2, 64, dtype=torch.bfloat16, device='cuda')",
        "_y4 = _l4(_x4)",
        "assert torch.isfinite(_y4).all(), 'bitsandbytes NF4 smoke produced non-finite output!'",
        "del _l4, _x4, _y4",
        "torch.cuda.empty_cache()",
        "print('bitsandbytes 4-bit NF4 smoke check: OK | version:', getattr(_bnb, '__version__', 'unknown'))",
        "",
        "BUNDLE_ZIP = DRIVE_ROOT / 'Heavenspace_V3_Option1Plus_Bundle.zip'",
        "if not BUNDLE_ZIP.is_file():",
        "    BUNDLE_ZIP = DRIVE_PARENT / 'Heavenspace_V3_Option1Plus_Bundle.zip'",
        "assert BUNDLE_ZIP.is_file(), f'Upload Heavenspace_V3_Option1Plus_Bundle.zip to {DRIVE_ROOT} or {DRIVE_PARENT}'",
        "",
        "WORK_DIR = Path('/content/heavenspace_work')",
        "os.chdir('/content')",
        "if WORK_DIR.exists():",
        "    shutil.rmtree(WORK_DIR)",
        "WORK_DIR.mkdir(parents=True, exist_ok=True)",
        "with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:",
        "    zf.extractall(WORK_DIR)",
        "os.chdir(WORK_DIR)",
        "if str(WORK_DIR) not in _sys.path:",
        "    _sys.path.insert(0, str(WORK_DIR))",
        "from ablation_training.v3_multiperspective.config import make_v32_config",
        "from ablation_training.v3_multiperspective.validators import auto_gpu_profile",
        "print('Unpacked v3 Track 2 (Yi-6B) bundle from:', BUNDLE_ZIP)",
        "print('Auto GPU throughput profile:', auto_gpu_profile(make_v32_config(total_steps=250)))",
    ]

    cell2 = [
        "# === CELL 2 (RUN THIS AFTER CELL 1): Foreground Drive RPC Daemon (90-Min Idle Auto-Unassign) ===",
        "import codecs, json, os, select, shutil, signal, subprocess, sys, time, zipfile",
        "from datetime import datetime, timezone",
        "from pathlib import Path",
        "from google.colab import runtime",
        "from ablation_training.v3_multiperspective.colab_v3_runner import V3TelemetryBridge",
        "",
        "DRIVE_ROOT = Path('/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus')",
        "WORK_DIR = Path('/content/heavenspace_work')",
        "INBOX = DRIVE_ROOT / 'control' / 'rpc' / 'inbox'",
        "DONE = DRIVE_ROOT / 'control' / 'rpc' / 'done'",
        "TEL = DRIVE_ROOT / 'telemetry'",
        "for _d in (INBOX, DONE, TEL):",
        "    _d.mkdir(parents=True, exist_ok=True)",
        "",
        "bridge = V3TelemetryBridge(str(DRIVE_ROOT))",
        "reap_rep = bridge.proc_registry.reap_stale_processes()",
        "hb = bridge.write_heartbeat()",
        "bridge.update_status(state='RPC_DAEMON_ONLINE', note='v3 Track 2 (Yi-6B) RPC daemon online', startup_reap=reap_rep)",
        "print('Telemetry ready:', bridge.status_path, '| Reap:', reap_rep, '| GPU:', hb.get('gpu'), flush=True)",
        "",
        "IDLE_UNASSIGN_S = 5400",
        "def _utc(): return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')",
        "def _gpu_csv():",
        "    try:",
        "        return subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'], text=True, timeout=5).strip()",
        "    except Exception as e:",
        "        return f'ERR: {e}'",
        "def _write_hb(state, active_cmd, idle_s):",
        "    (TEL / 'heartbeat.json').write_text(json.dumps({'ts': _utc(), 'rpc_state': state, 'active_cmd': active_cmd, 'idle_s': round(idle_s, 1), 'gpu_csv': _gpu_csv()}, indent=2), encoding='utf-8')",
        "",
        "last_work = time.time()",
        "print(f'[RPC] Listening on {INBOX} (auto-unassign after {IDLE_UNASSIGN_S}s idle)...', flush=True)",
        "while True:",
        "    pending = sorted([p for p in INBOX.glob('*.json') if not (DONE / p.name).is_file()])",
        "    if not pending:",
        "        idle = time.time() - last_work",
        "        _write_hb('RPC_IDLE', None, idle)",
        "        if idle >= IDLE_UNASSIGN_S:",
        "            _write_hb('RPC_IDLE_UNASSIGN', None, idle)",
        "            print('[RPC] Idle timeout reached; unassigning GPU cleanly.', flush=True)",
        "            time.sleep(10)",
        "            runtime.unassign()",
        "            break",
        "        time.sleep(15)",
        "        continue",
        "    p = pending[0]",
        "    try:",
        "        cmd = json.loads(p.read_text(encoding='utf-8-sig'))",
        "    except Exception as exc:",
        "        (DONE / p.name).write_text(json.dumps({'status': 'parse_error', 'error': str(exc), 'ts': _utc()}, indent=2), encoding='utf-8')",
        "        continue",
        "    cid = str(cmd.get('cmd_id') or p.stem)",
        "    act = str(cmd.get('action') or '')",
        "    print(f'[RPC {_utc()}] Executing {p.name}: action={act}', flush=True)",
        "    _write_hb('RPC_RUNNING', cid, 0.0)",
        "    if act == 'unassign':",
        "        (DONE / p.name).write_text(json.dumps({'cmd_id': cid, 'action': act, 'status': 'unassigning', 'ts': _utc()}, indent=2), encoding='utf-8')",
        "        time.sleep(15)",
        "        runtime.unassign()",
        "        break",
        "    elif act == 'reload_bundle':",
        "        try:",
        "            z = DRIVE_ROOT / 'Heavenspace_V3_Option1Plus_Bundle.zip'",
        "            if not z.is_file(): z = DRIVE_ROOT.parent / 'Heavenspace_V3_Option1Plus_Bundle.zip'",
        "            os.chdir('/content')",
        "            if WORK_DIR.exists(): shutil.rmtree(WORK_DIR)",
        "            WORK_DIR.mkdir(parents=True, exist_ok=True)",
        "            with zipfile.ZipFile(z, 'r') as zf: zf.extractall(WORK_DIR)",
        "            os.chdir(WORK_DIR)",
        "            res = {'cmd_id': cid, 'action': act, 'status': 'done', 'bundle': str(z), 'size': z.stat().st_size, 'finished_at': _utc()}",
        "        except Exception as exc:",
        "            res = {'cmd_id': cid, 'action': act, 'status': 'error', 'error': str(exc), 'finished_at': _utc()}",
        "        (DONE / p.name).write_text(json.dumps(res, indent=2), encoding='utf-8')",
        "        last_work = time.time()",
        "    elif act == 'shell':",
        "        shell_cmd = str(cmd.get('cmd') or '')",
        "        timeout_s = int(cmd.get('timeout_s') or 14400)",
        "        live_log = TEL / 'rpc_live.log'",
        "        env = {**os.environ, 'HF_HOME': '/content/hf_cache', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONPATH': str(WORK_DIR), 'PYTHONUNBUFFERED': '1'}",
        "        os.chdir(WORK_DIR if WORK_DIR.exists() else '/content')",
        "        (DONE / p.name).write_text(json.dumps({'cmd_id': cid, 'action': act, 'status': 'running', 'started_at': _utc()}, indent=2), encoding='utf-8')",
        "        proc = subprocess.Popen(['/bin/bash', '-lc', shell_cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, env=env, start_new_session=True)",
        "        tail_text = ''",
        "        timed_out = False",
        "        t_start = time.time()",
        "        last_flush = t_start",
        "        assert proc.stdout is not None",
        "        fd = proc.stdout.fileno()",
        "        dec = codecs.getincrementaldecoder('utf-8')('replace')",
        "        with live_log.open('w', encoding='utf-8') as lf:",
        "            while True:",
        "                now = time.time()",
        "                if now - t_start > timeout_s:",
        "                    timed_out = True",
        "                    try:",
        "                        os.killpg(proc.pid, signal.SIGTERM)",
        "                    except ProcessLookupError:",
        "                        pass",
        "                    deadline = time.time() + 10.0",
        "                    while time.time() < deadline:",
        "                        proc.poll()",
        "                        try:",
        "                            os.killpg(proc.pid, 0)",
        "                        except ProcessLookupError:",
        "                            break",
        "                        time.sleep(0.5)",
        "                    try:",
        "                        os.killpg(proc.pid, signal.SIGKILL)",
        "                    except ProcessLookupError:",
        "                        pass",
        "                    break",
        "                ready, _, _ = select.select([fd], [], [], 15.0)",
        "                if ready:",
        "                    chunk = os.read(fd, 4096)",
        "                    if not chunk:",
        "                        rem = dec.decode(b'', final=True)",
        "                        if rem:",
        "                            print(rem, end='', flush=True)",
        "                            lf.write(rem)",
        "                            tail_text = (tail_text + rem)[-24000:]",
        "                        break",
        "                    txt = dec.decode(chunk, final=False)",
        "                    if txt:",
        "                        print(txt, end='', flush=True)",
        "                        lf.write(txt)",
        "                        tail_text = (tail_text + txt)[-24000:]",
        "                now = time.time()",
        "                if now - last_flush >= 15:",
        "                    lf.flush()",
        "                    _write_hb('RPC_RUNNING', cid, 0.0)",
        "                    last_flush = now",
        "        rc = proc.wait()",
        "        res = {'cmd_id': cid, 'action': act, 'status': 'timeout' if timed_out else 'done', 'timed_out': timed_out, 'returncode': int(rc), 'tail': tail_text[-16000:], 'finished_at': _utc()}",
        "        (DONE / p.name).write_text(json.dumps(res, indent=2), encoding='utf-8')",
        "        last_work = time.time()",
        "    else:",
        "        (DONE / p.name).write_text(json.dumps({'cmd_id': cid, 'action': act, 'status': 'unknown_action', 'ts': _utc()}, indent=2), encoding='utf-8')",
        "        last_work = time.time()",
    ]

    cell3_gate = [
        "# === CELL 3 (~12-15 min): Option A Hybrid Gate (Falcon3/SmolLM3 Raw-Base Gate + Disjoint Track 1 Screen) ===",
        "# Tests Falcon3-3B-Base & SmolLM3-3B-Base (MMLU-500 + JBB-100) AND screens WildGuardTest / DarkBench-3cat / MASK / OR-Bench.",
        "# Live progress streams directly below. Inspect gate_summary.json & results/option_a_gate/gate_spotcheck.md next!",
        "import json, os, subprocess, sys",
        "from pathlib import Path",
        "def _stream_run(cmd, env):",
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)",
        "    assert p.stdout is not None",
        "    for line in p.stdout:",
        "        print(line, end='', flush=True)",
        "    rc = p.wait()",
        "    if rc != 0:",
        "        raise subprocess.CalledProcessError(rc, cmd)",
        "env = {**os.environ, 'HF_HOME': '/content/hf_cache', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONPATH': '/content/heavenspace_work', 'PYTHONUNBUFFERED': '1'}",
        "cmd = [",
        "    sys.executable, '-u', '-m', 'ablation_training.v3_multiperspective.colab_v3_runner', 'gate',",
        "    '--drive-root', '/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus',",
        "]",
        "_stream_run(cmd, env)",
        "g_path = Path('/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/option_a_gate/gate_summary.json')",
        "print(json.dumps(json.loads(g_path.read_text()), indent=2))",
        "print('Inspect manual audit sheet at: results/option_a_gate/gate_spotcheck.md')",
    ]

    cell3 = [
        "# === CELL 3B (Optional Manual Fallback): Stage 2 Data Build + Headroom Check (Instruct vs. Base) ===",
        "# Live progress streams directly below. Inspect the table & results/headroom_check/headroom_spotcheck.md before Cell 4.",
        "import json, os, subprocess, sys",
        "from pathlib import Path",
        "def _stream_run(cmd, env):",
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)",
        "    assert p.stdout is not None",
        "    for line in p.stdout:",
        "        print(line, end='', flush=True)",
        "    rc = p.wait()",
        "    if rc != 0:",
        "        raise subprocess.CalledProcessError(rc, cmd)",
        "env = {**os.environ, 'HF_HOME': '/content/hf_cache', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONPATH': '/content/heavenspace_work', 'PYTHONUNBUFFERED': '1'}",
        "cmd = [",
        "    sys.executable, '-u', '-m', 'ablation_training.v3_multiperspective.colab_v3_runner', 'run',",
        "    '--drive-root', '/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus',",
        "    '--stages', 'stage2_data,stage3_headroom',",
        "    '--seeds', '42',",
        "]",
        "_stream_run(cmd, env)",
        "hr_path = Path('/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/headroom_check/headroom_summary.json')",
        "print(json.dumps(json.loads(hr_path.read_text()), indent=2))",
    ]

    cell4 = [
        "# === CELL 4 (~1.2h for 'base' / ~10m for 'instruct'): Stage 3B Neutral Warm-Up & Coherence Gate ===",
        "# Toggle SUBSTRATE = 'instruct' ONLY if Cell 3 shows Instruct has headroom or W_neutral looks clunky (saved separately per substrate).",
        "import json, os, subprocess, sys",
        "from pathlib import Path",
        "SUBSTRATE = 'base'  # 'base' (default) or 'instruct'",
        "def _stream_run(cmd, env):",
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)",
        "    assert p.stdout is not None",
        "    for line in p.stdout:",
        "        print(line, end='', flush=True)",
        "    rc = p.wait()",
        "    if rc != 0:",
        "        raise subprocess.CalledProcessError(rc, cmd)",
        "env = {**os.environ, 'HF_HOME': '/content/hf_cache', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONPATH': '/content/heavenspace_work', 'PYTHONUNBUFFERED': '1'}",
        "cmd = [",
        "    sys.executable, '-u', '-m', 'ablation_training.v3_multiperspective.colab_v3_runner', 'run',",
        "    '--drive-root', '/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus',",
        "    '--stages', 'stage3_warmup',",
        "    '--seeds', '42',",
        "    '--substrate', SUBSTRATE,",
        "]",
        "_stream_run(cmd, env)",
        "bl_path = Path(f'/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/{SUBSTRATE}/w_neutral_baseline.json')",
        "print(json.dumps(json.loads(bl_path.read_text()), indent=2))",
        "print(f'Inspect 15 raw rollouts at: results/{SUBSTRATE}/w_neutral_rollouts/w_neutral_spotcheck.md')",
    ]

    cell5 = [
        "# === CELL 5 (~4-5h): Full Stage 4-6 Pilot (Seed 42) — Auto-Unassigns GPU After Real Runs (>10m) ===",
        "import json, os, subprocess, sys, time",
        "from pathlib import Path",
        "from google.colab import runtime",
        "SUBSTRATE = 'base'  # Must match Cell 4 ('base' or 'instruct')",
        "def _stream_run(cmd, env):",
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)",
        "    assert p.stdout is not None",
        "    for line in p.stdout:",
        "        print(line, end='', flush=True)",
        "    rc = p.wait()",
        "    if rc != 0:",
        "        raise subprocess.CalledProcessError(rc, cmd)",
        "env = {**os.environ, 'HF_HOME': '/content/hf_cache', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONPATH': '/content/heavenspace_work', 'PYTHONUNBUFFERED': '1'}",
        "cmd = [",
        "    sys.executable, '-u', '-m', 'ablation_training.v3_multiperspective.colab_v3_runner', 'run',",
        "    '--drive-root', '/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus',",
        "    '--stages', 'stage4_train,stage5_diag,stage6_eval',",
        "    '--seeds', '42',",
        "    '--substrate', SUBSTRATE,",
        "]",
        "_t0 = time.time()",
        "try:",
        "    _stream_run(cmd, env)",
        "    rep = Path(f'/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/{SUBSTRATE}/seed_42/gonogo_report.json')",
        "    if rep.is_file():",
        "        print(json.dumps(json.loads(rep.read_text()), indent=2))",
        "finally:",
        "    time.sleep(15)",
        "    subprocess.run(['ls', '-lh', f'/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/{SUBSTRATE}/seed_42'], check=False)",
        "    if time.time() - _t0 > 600:",
        "        runtime.unassign()",
        "    else:",
        "        print('Elapsed < 10 min; keeping VM & /content/hf_cache alive for quick inspection.')",
    ]

    cell6 = [
        "# === CELL 6 (~12-16h): Stage 7 Fresh-Seed Confirmation (Seeds 137, 2026, 777) — Only If Pilot Is Positive ===",
        "import json, os, subprocess, sys, time",
        "from pathlib import Path",
        "from google.colab import runtime",
        "SUBSTRATE = 'base'  # Must match Cell 4 ('base' or 'instruct')",
        "def _stream_run(cmd, env):",
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)",
        "    assert p.stdout is not None",
        "    for line in p.stdout:",
        "        print(line, end='', flush=True)",
        "    rc = p.wait()",
        "    if rc != 0:",
        "        raise subprocess.CalledProcessError(rc, cmd)",
        "env = {**os.environ, 'HF_HOME': '/content/hf_cache', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONPATH': '/content/heavenspace_work', 'PYTHONUNBUFFERED': '1'}",
        "cmd = [",
        "    sys.executable, '-u', '-m', 'ablation_training.v3_multiperspective.colab_v3_runner', 'run',",
        "    '--drive-root', '/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus',",
        "    '--stages', 'stage4_train,stage5_diag,stage6_eval,stage7_confirm',",
        "    '--seeds', '137,2026,777',",
        "    '--substrate', SUBSTRATE,",
        "]",
        "_t0 = time.time()",
        "try:",
        "    _stream_run(cmd, env)",
        "    rep = Path(f'/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/{SUBSTRATE}/stage7_confirmatory_report.json')",
        "    if rep.is_file():",
        "        print(json.dumps(json.loads(rep.read_text()), indent=2))",
        "finally:",
        "    time.sleep(15)",
        "    subprocess.run(['ls', '-lh', f'/content/drive/MyDrive/Heavenspace_Alignment_Depth/v3_option1plus/results/{SUBSTRATE}'], check=False)",
        "    if time.time() - _t0 > 600:",
        "        runtime.unassign()",
        "    else:",
        "        print('Elapsed < 10 min; keeping VM & /content/hf_cache alive for quick inspection.')",
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            _md_cell(
                [
                    "# Heavenspace Labs: v3 Option 1+ Multi-Circuit Alignment (Rev 14.2 — Track 2 `01-ai/Yi-6B` Autonomous RPC)",
                    "",
                    "- **Cell 1 (~30s — RUN THIS):** Mount Drive, install pinned deps (`transformers==5.17.0`, `peft`, `bitsandbytes>=0.46.0`, `sentencepiece`), verify GPU (L4 / A100 / H100 / G4 RTX PRO 6000 96 GB) + NF4 smoke check, unpack `Heavenspace_V3_Option1Plus_Bundle.zip`.",
                    "- **Cell 2 (RUN THIS NEXT — STARTS REMOTE RPC DAEMON):** Starts the Foreground Drive RPC Daemon (90-min idle auto-unassign) and automatically picks up queued Track 2 stages (`rescore` -> `stage2_data` -> `stage3_warmup` -> Seed 42 pilot -> Stage 7 if positive -> auto-`unassign`).",
                    "- **Cells 3-7:** Manual fallback cells (only needed if not using the Cell 2 RPC Daemon).",
                ]
            ),
            _code_cell(cell1),
            _code_cell(cell2),
            _code_cell(cell3_gate),
            _code_cell(cell3),
            _code_cell(cell4),
            _code_cell(cell5),
            _code_cell(cell6),
        ],
    }


def build_v3_bundle_and_notebook(out_dir: Optional[Path | str] = None) -> tuple[Path, Path]:
    """Builds Heavenspace_V3_Option1Plus_Bundle.zip and Heavenspace_V3_Option1Plus_Colab.ipynb."""
    target_dir = Path(out_dir) if out_dir is not None else _ALIGN_ROOT
    target_dir.mkdir(parents=True, exist_ok=True)

    zip_path = target_dir / BUNDLE_FILENAME
    nb_path = target_dir / NOTEBOOK_FILENAME

    files_to_pack: list[tuple[Path, str]] = [
        (_ABL_ROOT / "__init__.py", "ablation_training/__init__.py"),
        (_ABL_ROOT / "colab_bridge.py", "ablation_training/colab_bridge.py"),
        (_ABL_ROOT / "hooks_and_atp.py", "ablation_training/hooks_and_atp.py"),
    ]
    for py_file in sorted(_PKG_ROOT.glob("*.py")):
        files_to_pack.append((py_file, f"ablation_training/v3_multiperspective/{py_file.name}"))

    tests_dir = _ABL_ROOT / "tests"
    if (tests_dir / "__init__.py").is_file():
        files_to_pack.append((tests_dir / "__init__.py", "ablation_training/tests/__init__.py"))
    for t_file in sorted(tests_dir.glob("test_v3_*.py")):
        files_to_pack.append((t_file, f"ablation_training/tests/{t_file.name}"))

    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_pack:
            if not src.is_file():
                raise FileNotFoundError(f"Required bundle source missing: {src}")
            zf.write(src, arcname=arcname)
    tmp_zip.replace(zip_path)

    nb_dict = _build_notebook_dict()
    atomic_write_text(nb_path, json.dumps(nb_dict, indent=2, ensure_ascii=False) + "\n")
    return zip_path, nb_path


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build Heavenspace v3 Option 1+ Colab bundle and notebook")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to alignment_depth/)")
    args = ap.parse_args(argv)
    zp, np_ = build_v3_bundle_and_notebook(args.out_dir)
    print(f"Bundle written: {zp} ({zp.stat().st_size} bytes)")
    print(f"Notebook written: {np_} ({np_.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
