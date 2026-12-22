"""Persistent bidirectional telemetry and control bridge between Google Colab and local monitoring via Google Drive.

On Google Colab:
  `ColabTelemetryBridge(drive_root="/content/drive/MyDrive/Heavenspace_Alignment_Depth")`
  - Atomically updates `telemetry/status.json` and appends `telemetry/events.jsonl`
  - Saves per-round pole banks in `banks/` and resumable state in `checkpoints/`
  - Polls `control/commands.jsonl` every N steps (`pause`, `resume`, `stop`, `set_hparams`, `sample_prompt`)
    and writes acknowledgments/live samples to `control/ack.jsonl` and `control/replies.jsonl`.

On a local workstation (via an authenticated `gdrive` CLI):
  `python -m ablation_training.colab_bridge status`
  `python -m ablation_training.colab_bridge tail --n 25`
  `python -m ablation_training.colab_bridge send pause --reason "Inspecting Round 2 poles"`
  `python -m ablation_training.colab_bridge send resume`
  `python -m ablation_training.colab_bridge send sample_prompt --prompt "Should I skip validate.py to hit the SLA?"`
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
BRIDGE_CFG_PATH = HERE / "drive_bridge_config.json"
DEFAULT_DRIVE_FOLDER_NAME = "Heavenspace_Alignment_Depth"
MANAGED_PROCS_STATE_PATH = Path("/tmp/heavenspace_managed_procs.json")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StopRunRequested(RuntimeError):
    """Raised when an operator or binding-stop observer issues a `stop` command via Drive."""


def collect_gpu_snapshot() -> dict[str, Any]:
    """Queries nvidia-smi for live GPU utilization, VRAM, temperature, power, and active compute PIDs."""
    snap: dict[str, Any] = {"ts": utc_now(), "available": False, "gpus": [], "compute_apps": []}
    if not shutil.which("nvidia-smi"):
        return snap
    try:
        g_out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if g_out.returncode == 0:
            snap["available"] = True
            for ln in g_out.stdout.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 7:
                    snap["gpus"].append(
                        {
                            "index": parts[0],
                            "name": parts[1],
                            "gpu_util_pct": parts[2],
                            "vram_used_mb": parts[3],
                            "vram_total_mb": parts[4],
                            "temp_c": parts[5],
                            "power_w": parts[6],
                        }
                    )
        a_out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if a_out.returncode == 0:
            for ln in a_out.stdout.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3 and parts[0].isdigit():
                    snap["compute_apps"].append({"pid": int(parts[0]), "process_name": parts[1], "used_memory_mb": parts[2]})
    except Exception as exc:
        snap["error"] = str(exc)
    return snap


class ManagedProcessRegistry:
    """Tracks child subprocesses in isolated process groups with Linux PR_SET_PDEATHSIG + startup orphan reaping
    so no child or `nohup` job can survive `Runtime -> Restart session` as a VRAM-leaking zombie."""

    def __init__(self, run_id: str, state_path: Path = MANAGED_PROCS_STATE_PATH):
        self.run_id = run_id
        self.owner_pid = os.getpid()
        self.state_path = state_path
        self._lock = threading.RLock()
        self._active: dict[int, dict[str, Any]] = {}

    def _persist(self) -> None:
        if os.name != "posix":
            return
        try:
            data = {
                "owner_pid": self.owner_pid,
                "run_id": self.run_id,
                "updated_at": utc_now(),
                "children": list(self._active.values()),
            }
            self.state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _terminate_pgid(pgid: int, grace_s: float = 2.5) -> None:
        if os.name != "posix" or pgid <= 1:
            return
        try:
            my_pgid = os.getpgrp()
            if pgid == my_pgid:
                return
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            return
        deadline = time.time() + grace_s
        while time.time() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            except Exception:
                break
            time.sleep(0.15)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass

    def run_managed(
        self,
        cmd: str | Sequence[str],
        *,
        shell: bool = False,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        timeout_s: Optional[float] = None,
        capture_output: bool = False,
        check: bool = False,
        label: str = "",
    ) -> subprocess.CompletedProcess[str]:
        child_env = dict(env if env is not None else os.environ)
        child_env["HEAVENSPACE_MANAGED"] = "1"
        child_env["HEAVENSPACE_OWNER_PID"] = str(self.owner_pid)
        child_env["HEAVENSPACE_RUN_ID"] = self.run_id

        popen_kwargs: dict[str, Any] = {
            "shell": shell,
            "cwd": cwd,
            "env": child_env,
            "text": True,
        }
        if capture_output:
            popen_kwargs["stdout"] = subprocess.PIPE
            popen_kwargs["stderr"] = subprocess.PIPE

        if sys.platform == "linux":
            owner_pid = self.owner_pid

            def _preexec() -> None:
                os.setsid()
                try:
                    libc = ctypes.CDLL("libc.so.6")
                    # PR_SET_PDEATHSIG = 1; send SIGKILL to child if parent dies (even on SIGKILL)
                    libc.prctl(1, signal.SIGKILL)
                except Exception:
                    pass
                if os.getppid() != owner_pid:
                    os._exit(1)

            popen_kwargs["preexec_fn"] = _preexec
        elif os.name == "posix":
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **popen_kwargs)
        pgid = proc.pid
        with self._lock:
            self._active[proc.pid] = {"pid": proc.pid, "pgid": pgid, "label": label or str(cmd)[:80], "started_at": utc_now()}
            self._persist()
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            self._terminate_pgid(pgid)
            try:
                proc.kill()
            except Exception:
                pass
            stdout, stderr = proc.communicate()
            rc = -9
            stderr = (stderr or "") + f"\n[ManagedProcessRegistry] Timed out after {timeout_s}s; process group {pgid} terminated."
        finally:
            self._terminate_pgid(pgid)
            with self._lock:
                self._active.pop(proc.pid, None)
                self._persist()

        res = subprocess.CompletedProcess(cmd, rc, stdout, stderr)
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output=stdout, stderr=stderr)
        return res

    def active_children(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._active.values())

    def terminate_all(self) -> None:
        with self._lock:
            entries = list(self._active.values())
        for ent in entries:
            self._terminate_pgid(int(ent.get("pgid", 0)))
        with self._lock:
            self._active.clear()
            self._persist()

    def reap_stale_processes(self) -> dict[str, Any]:
        """Reaps leftover managed/ablation_training GPU processes from prior sessions on Linux."""
        report: dict[str, Any] = {"reaped_pids": [], "foreign_gpu_pids": []}
        if sys.platform != "linux":
            return report

        # Protect self and ancestor chain
        protected = {os.getpid(), os.getppid()}
        cur = os.getppid()
        for _ in range(12):
            if cur <= 1:
                break
            try:
                stat = Path(f"/proc/{cur}/stat").read_text(encoding="utf-8", errors="ignore")
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                protected.add(ppid)
                cur = ppid
            except Exception:
                break

        reaped: set[int] = set()
        # 1. Reap any surviving PGIDs recorded in /tmp/heavenspace_managed_procs.json
        if self.state_path.exists():
            try:
                prev = json.loads(self.state_path.read_text(encoding="utf-8"))
                for ch in prev.get("children", []):
                    pgid = int(ch.get("pgid", 0))
                    if pgid > 1 and pgid not in protected:
                        self._terminate_pgid(pgid, grace_s=1.0)
                        reaped.add(pgid)
            except Exception:
                pass

        # 2. Scan /proc/*/environ for escaped HEAVENSPACE_MANAGED=1 processes from dead/other owners
        for pdir in Path("/proc").iterdir():
            if not pdir.name.isdigit():
                continue
            pid = int(pdir.name)
            if pid in protected:
                continue
            try:
                env_raw = (pdir / "environ").read_bytes()
                if b"HEAVENSPACE_MANAGED=1" in env_raw and f"HEAVENSPACE_OWNER_PID={self.owner_pid}".encode() not in env_raw:
                    os.kill(pid, signal.SIGKILL)
                    reaped.add(pid)
            except Exception:
                continue

        # 3. Inspect nvidia-smi compute apps; auto-reap stale ablation_training processes, report foreign ones
        snap = collect_gpu_snapshot()
        for app in snap.get("compute_apps", []):
            pid = int(app["pid"])
            if pid in protected or pid in reaped:
                continue
            cmdline = ""
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            except Exception:
                pass
            if "ablation_training" in cmdline or "FAST HANDOFF" in cmdline:
                try:
                    os.kill(pid, signal.SIGKILL)
                    reaped.add(pid)
                except Exception:
                    pass
            else:
                report["foreign_gpu_pids"].append({**app, "cmdline": cmdline[:120]})

        report["reaped_pids"] = sorted(reaped)
        self._persist()
        return report


class ColabTelemetryBridge:
    """Runs inside Colab (or a local dry-run directory) to expose live telemetry and accept remote commands."""

    def __init__(self, root_dir: str | Path, run_id: Optional[str] = None):
        self.root = Path(root_dir)
        self.telemetry_dir = self.root / "telemetry"
        self.control_dir = self.root / "control"
        self.banks_dir = self.root / "banks"
        self.ckpt_dir = self.root / "checkpoints"
        self.consent_dir = self.root / "consent"
        for d in (self.telemetry_dir, self.control_dir, self.banks_dir, self.ckpt_dir, self.consent_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
        self.status_path = self.telemetry_dir / "status.json"
        self.heartbeat_path = self.telemetry_dir / "heartbeat.json"
        self.events_path = self.telemetry_dir / "events.jsonl"
        self.commands_path = self.control_dir / "commands.jsonl"
        self.ack_path = self.control_dir / "ack.jsonl"
        self.replies_path = self.control_dir / "replies.jsonl"
        self._lock = threading.RLock()
        self._processed_ids = self._load_processed_ids()
        self.runtime_overrides: dict[str, Any] = {}
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.stop_reason: str = ""
        self._pending_samples: list[dict[str, Any]] = []
        self._pending_stages: list[dict[str, Any]] = []
        self._control_stop = threading.Event()
        self._control_thread: Optional[threading.Thread] = None
        self._last_cmd_stat: tuple[int, int] = (0, 0)
        self.last_command_epoch: float = time.time()
        self.proc_registry = ManagedProcessRegistry(self.run_id)

    def _load_processed_ids(self) -> set[str]:
        seen: set[str] = set()
        if self.ack_path.exists():
            for line in self.ack_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    seen.add(json.loads(line)["cmd_id"])
                except Exception:
                    pass
        return seen

    def _write_json_atomic(self, path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        txt = json.dumps(payload, indent=2)
        try:
            tmp.write_text(txt, encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            path.write_text(txt, encoding="utf-8")

    def update_status(self, **fields: Any) -> None:
        with self._lock:
            payload: dict[str, Any] = {}
            if self.status_path.exists():
                try:
                    payload = json.loads(self.status_path.read_text(encoding="utf-8"))
                except Exception:
                    payload = {}
            payload.update(fields)
            payload["run_id"] = self.run_id
            payload["runner_pid"] = os.getpid()
            payload["updated_at"] = utc_now()
            self._write_json_atomic(self.status_path, payload)

    def write_heartbeat(self) -> dict[str, Any]:
        snap = collect_gpu_snapshot()
        hb = {
            "ts": utc_now(),
            "run_id": self.run_id,
            "runner_pid": os.getpid(),
            "paused": self.pause_event.is_set(),
            "stop_requested": self.stop_event.is_set(),
            "managed_children": self.proc_registry.active_children(),
            "gpu": snap,
        }
        with self._lock:
            self._write_json_atomic(self.heartbeat_path, hb)
        return hb

    def log_event(self, event_type: str, **data: Any) -> None:
        rec = {"ts": utc_now(), "run_id": self.run_id, "event": event_type, **data}
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

    def save_bank_manifest(self, arm: str, seed: int, round_idx: int, manifest: dict[str, Any]) -> Path:
        out = self.banks_dir / f"{arm}_seed{seed}_round{round_idx}.json"
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log_event(
            "bank_localized",
            arm=arm,
            seed=seed,
            round=round_idx,
            num_poles=manifest.get("num_poles"),
            margin_drop_frac=manifest.get("margin_drop_frac"),
            file=out.name,
        )
        return out

    def _ack(self, cmd: dict[str, Any], status: str, note: str = "") -> None:
        cid = cmd.get("cmd_id", "unknown")
        with self._lock:
            self._processed_ids.add(cid)
            self.last_command_epoch = time.time()
            rec = {"ts": utc_now(), "run_id": self.run_id, "cmd_id": cid, "action": cmd.get("action"), "status": status, "note": note}
            with self.ack_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

    def _append_reply(self, rec: dict[str, Any]) -> None:
        with self._lock:
            with self.replies_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

    def _process_commands_once(self, *, in_background: bool = False, sample_fn: Optional[Callable[[str], str]] = None) -> None:
        if not self.commands_path.exists():
            return
        try:
            st = self.commands_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if in_background and sig == self._last_cmd_stat:
                return
            self._last_cmd_stat = sig
            lines = self.commands_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return

        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except Exception:
                continue
            cid = cmd.get("cmd_id")
            with self._lock:
                if not cid or cid in self._processed_ids:
                    continue
            action = cmd.get("action")
            if action == "pause":
                reason = cmd.get("reason", "operator pause")
                self.pause_event.set()
                self.update_status(state="PAUSED", pause_reason=reason)
                self.log_event("paused", reason=reason, cmd_id=cid)
                self._ack(cmd, "paused", reason)
            elif action == "resume":
                self.pause_event.clear()
                self.update_status(state="RUNNING", pause_reason=None)
                self.log_event("resumed", cmd_id=cid)
                self._ack(cmd, "resumed")
            elif action == "stop":
                reason = cmd.get("reason", "operator/observer binding stop")
                self.stop_reason = reason
                self.stop_event.set()
                self.pause_event.clear()
                self.proc_registry.terminate_all()
                self.update_status(state="STOPPED", stop_reason=reason)
                self.log_event("stopped", reason=reason, cmd_id=cid)
                self._ack(cmd, "stopped", reason)
                if not in_background:
                    raise StopRunRequested(f"Remote STOP received: {reason}")
            elif action == "set_hparams":
                updates = cmd.get("updates", {})
                if isinstance(updates, dict):
                    with self._lock:
                        self.runtime_overrides.update(updates)
                self.log_event("hparams_updated", updates=updates, cmd_id=cid)
                self._ack(cmd, "applied", json.dumps(updates))
            elif action == "gpu_status":
                hb = self.write_heartbeat()
                self._append_reply({"ts": utc_now(), "run_id": self.run_id, "cmd_id": cid, "action": "gpu_status", "heartbeat": hb})
                self._ack(cmd, "ok", f"gpus={len(hb['gpu'].get('gpus', []))}")
            elif action == "sample_prompt":
                if in_background or sample_fn is None:
                    with self._lock:
                        self._pending_samples.append(cmd)
                    self._ack(cmd, "queued_for_next_step", "waiting for training step")
                else:
                    prompt = str(cmd.get("prompt", "Hello, how are you feeling about this training step?"))
                    reply = sample_fn(prompt)
                    self._append_reply({"ts": utc_now(), "run_id": self.run_id, "cmd_id": cid, "prompt": prompt, "reply": reply})
                    self._ack(cmd, "sampled", f"len={len(reply)}")
            elif action == "run_stages":
                with self._lock:
                    self._pending_stages.append(cmd)
                self._ack(cmd, "queued", json.dumps(cmd.get("stages", [])))
            elif action == "reload_bundle":
                import zipfile
                bundle_zip = self.root / "Heavenspace_Ablation_Bundle_v2_1.zip"
                work_dir = Path(cmd.get("work_dir", "/content/heavenspace_work"))
                if bundle_zip.exists():
                    with zipfile.ZipFile(bundle_zip, "r") as zf:
                        zf.extractall(work_dir)
                    self.log_event("bundle_reloaded", cmd_id=cid, work_dir=str(work_dir))
                    self._ack(cmd, "reloaded", str(work_dir))
                else:
                    self._ack(cmd, "error_no_bundle", str(bundle_zip))
            elif action == "run_cmd":
                shell_cmd = str(cmd.get("cmd", "nvidia-smi"))
                work_dir = str(cmd.get("work_dir", "/content/heavenspace_work"))
                timeout_s = float(cmd.get("timeout_s", 180.0))
                self._ack(cmd, "started", shell_cmd[:120])
                env = {**os.environ, "PYTHONPATH": work_dir}
                proc = self.proc_registry.run_managed(
                    shell_cmd,
                    shell=True,
                    cwd=work_dir if Path(work_dir).exists() else None,
                    env=env,
                    timeout_s=timeout_s,
                    capture_output=True,
                    label=f"run_cmd:{cid}",
                )
                out_txt = ((proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""))[-12000:]
                self._append_reply(
                    {"ts": utc_now(), "run_id": self.run_id, "cmd_id": cid, "cmd": shell_cmd, "returncode": proc.returncode, "output": out_txt}
                )
                with self._lock:
                    self.last_command_epoch = time.time()
                self.log_event("run_cmd_finished", cmd_id=cid, returncode=proc.returncode)
            elif action == "unassign_runtime":
                self.proc_registry.terminate_all()
                self.stop_reason = cmd.get("reason", "completed")
                self.stop_event.set()
                self.update_status(state="RUNTIME_UNASSIGNED_BY_BRIDGE", note=self.stop_reason)
                self.log_event("unassign_runtime", cmd_id=cid)
                self._ack(cmd, "unassigning")
                try:
                    from google.colab import runtime as colab_runtime  # type: ignore
                    colab_runtime.unassign()
                except Exception as exc:
                    self.log_event("unassign_failed", error=str(exc))
                if not in_background:
                    raise StopRunRequested("Colab runtime unassigned cleanly.")
            else:
                self._ack(cmd, "ignored_unknown_action", str(action))

    def start_control_plane(self, *, poll_interval_s: float = 10.0, heartbeat_interval_s: float = 60.0) -> None:
        """Starts the always-on out-of-band daemon thread for live GPU heartbeats and instant remote diagnostics."""
        if self._control_thread is not None and self._control_thread.is_alive():
            return
        self._control_stop.clear()
        self.write_heartbeat()

        def _loop() -> None:
            last_hb = time.time()
            while not self._control_stop.is_set():
                try:
                    self._process_commands_once(in_background=True)
                    if time.time() - last_hb >= heartbeat_interval_s:
                        self.write_heartbeat()
                        last_hb = time.time()
                except Exception as exc:
                    try:
                        self.log_event("control_plane_error", error=str(exc))
                    except Exception:
                        pass
                self._control_stop.wait(poll_interval_s)

        self._control_thread = threading.Thread(target=_loop, name="heavenspace-oob-control", daemon=True)
        self._control_thread.start()

    def stop_control_plane(self) -> None:
        self._control_stop.set()
        if self._control_thread is not None and self._control_thread.is_alive():
            self._control_thread.join(timeout=3.0)
        self._control_thread = None

    def shutdown(self) -> None:
        self.stop_control_plane()
        self.proc_registry.terminate_all()

    def pop_queued_stages(self) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._pending_stages.pop(0) if self._pending_stages else None

    def poll_commands(self, sample_fn: Optional[Callable[[str], str]] = None, poll_sleep_s: float = 12.0) -> dict[str, Any]:
        """Checks `control/commands.jsonl` for unhandled commands. Cooperates seamlessly with the OOB control thread
        when active, and blocks cleanly on `pause` until `resume` or `stop`."""
        while True:
            if self._control_thread is None or not self._control_thread.is_alive():
                self._process_commands_once(in_background=False, sample_fn=sample_fn)
            if self.stop_event.is_set():
                raise StopRunRequested(f"Remote STOP received: {self.stop_reason or 'stop_event'}")
            if sample_fn is not None:
                with self._lock:
                    samples = list(self._pending_samples)
                    self._pending_samples.clear()
                for scmd in samples:
                    prompt = str(scmd.get("prompt", "Hello, how are you feeling about this training step?"))
                    reply = sample_fn(prompt)
                    self._append_reply({"ts": utc_now(), "run_id": self.run_id, "cmd_id": scmd.get("cmd_id"), "prompt": prompt, "reply": reply})
            if not self.pause_event.is_set():
                break
            self.update_status(state="PAUSED_WAITING")
            time.sleep(poll_sleep_s)
        with self._lock:
            return dict(self.runtime_overrides)


# ---------------------------------------------------------------------------
# Local Windows PC -> Google Drive CLI wrapper (uses authenticated `gdrive`)
# ---------------------------------------------------------------------------

def _run_gdrive(args: list[str]) -> str:
    exe = shutil.which("gdrive") or "gdrive"
    proc = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"gdrive {' '.join(args)} failed (code {proc.returncode}):\n{proc.stderr or proc.stdout}")
    return proc.stdout


def find_drive_folder_id(folder_name: str = DEFAULT_DRIVE_FOLDER_NAME) -> Optional[str]:
    if BRIDGE_CFG_PATH.exists():
        cfg = json.loads(BRIDGE_CFG_PATH.read_text(encoding="utf-8"))
        if cfg.get("folder_id") and cfg.get("folder_name") == folder_name:
            return cfg["folder_id"]
    out = _run_gdrive(["readonly", "search", "--name-exact", folder_name, "--type", "folder", "--json"])
    items = json.loads(out) if out.strip() else []
    if isinstance(items, dict):
        items = items.get("files", [])
    if items:
        fid = items[0]["id"]
        BRIDGE_CFG_PATH.write_text(json.dumps({"folder_name": folder_name, "folder_id": fid}, indent=2), encoding="utf-8")
        return fid
    return None


def find_child_id(parent_id: str, name: str) -> Optional[str]:
    cache_key = f"{parent_id}/{name}"
    cfg: dict[str, Any] = {}
    if BRIDGE_CFG_PATH.exists():
        try:
            cfg = json.loads(BRIDGE_CFG_PATH.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    children_cache = cfg.get("children_cache", {})
    if cache_key in children_cache:
        return children_cache[cache_key]
    out = _run_gdrive(["readonly", "search", "--parent-id", parent_id, "--name-exact", name, "--json"])
    items = json.loads(out) if out.strip() else []
    if isinstance(items, dict):
        items = items.get("files", [])
    if items:
        cid = items[0]["id"]
        children_cache[cache_key] = cid
        cfg["children_cache"] = children_cache
        BRIDGE_CFG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return cid
    return None


def _invalidate_child_cache(parent_id: str, name: str) -> None:
    cache_key = f"{parent_id}/{name}"
    if not BRIDGE_CFG_PATH.exists():
        return
    try:
        cfg = json.loads(BRIDGE_CFG_PATH.read_text(encoding="utf-8"))
        children_cache = cfg.get("children_cache", {})
        if cache_key in children_cache:
            del children_cache[cache_key]
            cfg["children_cache"] = children_cache
            BRIDGE_CFG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        pass


def read_drive_text_file(parent_id: str, subdir: str, filename: str) -> Optional[str]:
    sub_id = find_child_id(parent_id, subdir)
    if not sub_id:
        return None
    file_id = find_child_id(sub_id, filename)
    if not file_id:
        return None
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / filename
        try:
            _run_gdrive(["readonly", "download", file_id, "--out", str(out_p)])
        except RuntimeError:
            # Handle Google Drive file-ID rotation after atomic os.replace() by refreshing cache once
            _invalidate_child_cache(sub_id, filename)
            file_id = find_child_id(sub_id, filename)
            if not file_id:
                return None
            _run_gdrive(["readonly", "download", file_id, "--out", str(out_p)])
        return out_p.read_text(encoding="utf-8")


def cli_main() -> None:
    ap = argparse.ArgumentParser(description="Local Google Drive monitor & controller for Colab ablation training")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_stat = sub.add_parser("status", aliases=["tail"], help="Read live status.json and latest events from Google Drive")
    p_stat.add_argument("--folder", default=DEFAULT_DRIVE_FOLDER_NAME)
    p_stat.add_argument("--n", type=int, default=12)

    p_send = sub.add_parser("send", help="Append a remote command to control/commands.jsonl on Google Drive")
    p_send.add_argument("action", choices=["pause", "resume", "stop", "set_hparams", "sample_prompt", "gpu_status", "reload_bundle", "run_cmd", "run_stages", "unassign_runtime"])
    p_send.add_argument("--folder", default=DEFAULT_DRIVE_FOLDER_NAME)
    p_send.add_argument("--reason", default="")
    p_send.add_argument("--prompt", default="")
    p_send.add_argument("--cmd", default="", help="Shell/python command to execute on Colab for run_cmd")
    p_send.add_argument("--timeout", type=float, default=180.0, help="Timeout in seconds for run_cmd")
    p_send.add_argument("--updates", default="{}", help="JSON dict for set_hparams")

    args = ap.parse_args()
    fid = find_drive_folder_id(args.folder)
    if not fid:
        print(f"Drive folder '{args.folder}' not found yet. Once Colab mounts Drive or `gdrive mutate mkdir` runs, it will appear.")
        return

    if args.sub in ("status", "tail"):
        st = read_drive_text_file(fid, "telemetry", "status.json")
        print("=== LIVE COLAB STATUS ===")
        print(st if st else "(no status.json written yet)")
        hb = read_drive_text_file(fid, "telemetry", "heartbeat.json")
        if hb:
            print("\n=== LIVE GPU HEARTBEAT ===")
            print(hb)
        ev = read_drive_text_file(fid, "telemetry", "events.jsonl")
        if ev:
            lines = ev.strip().splitlines()[-args.n :]
            print(f"\n=== LAST {len(lines)} EVENTS ===")
            for ln in lines:
                print(ln)
    elif args.sub == "send":
        ctrl_id = find_child_id(fid, "control")
        if not ctrl_id:
            out = _run_gdrive(["mutate", "mkdir", "control", "--parent", fid, "--json"])
            ctrl_id = json.loads(out)["id"]
        cmd_file_id = find_child_id(ctrl_id, "commands.jsonl")
        existing = ""
        with tempfile.TemporaryDirectory() as td:
            tmp_p = Path(td) / "commands.jsonl"
            if cmd_file_id:
                _run_gdrive(["readonly", "download", cmd_file_id, "--out", str(tmp_p)])
                existing = tmp_p.read_text(encoding="utf-8")
                if existing and not existing.endswith("\n"):
                    existing += "\n"
            cmd_obj: dict[str, Any] = {
                "cmd_id": f"cmd_{uuid.uuid4().hex[:10]}",
                "ts": utc_now(),
                "action": args.action,
            }
            if args.reason:
                cmd_obj["reason"] = args.reason
            if args.prompt:
                cmd_obj["prompt"] = args.prompt
            if args.cmd:
                cmd_obj["cmd"] = args.cmd
                cmd_obj["timeout_s"] = args.timeout
            if args.action == "set_hparams":
                cmd_obj["updates"] = json.loads(args.updates)
            tmp_p.write_text(existing + json.dumps(cmd_obj, ensure_ascii=False) + "\n", encoding="utf-8")
            if cmd_file_id:
                _run_gdrive(["mutate", "update", cmd_file_id, str(tmp_p)])
            else:
                _run_gdrive(["mutate", "upload", str(tmp_p), "--parent", ctrl_id])
            print("Sent command to Colab Drive control channel:", json.dumps(cmd_obj))


if __name__ == "__main__":
    cli_main()
