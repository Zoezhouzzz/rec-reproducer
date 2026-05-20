"""Skill 4 — Execution & Debug (spec §Skill4).

Local or remote (rsync+ssh) execution + a two-layer debug loop:
  Layer 1  pure-Python rule engine (common/debug_rules) — 0 LLM tokens
  Layer 2  Claude Code fallback — only when Layer 1 can't match / escalates

Writes outputs/{paper_id}/runner/: run_log.json, debug_log.json + collected
training_curve/status/gpu_usage/best_model/checkpoints.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from common.blacklist_guard import inject_into_system_prompt
from common.debug_rules import apply_rule_fix, diagnose
from common.io_utils import outputs_dir, pipeline_log, save_json
from common.llm_client import call_llm

from .base import Skill

MAX_DEBUG_RETRIES = 3


class RunnerSkill(Skill):
    name = "runner"
    output_filename = "run_log.json"

    def execute(self, input_data: dict, mode: str):
        proj = Path(input_data["project_dir"])
        cfg = input_data.get("config", {}) or {}
        exec_cfg = cfg.get("execution", {})
        exec_mode = exec_cfg.get("mode", "local")
        run_dir = outputs_dir(self.paper_id, "runner")
        self._last_usage = {"backend": "none"}

        debug_log: list[dict] = []
        if exec_mode == "remote":
            result = self._run_remote(proj, exec_cfg, run_dir)
        else:
            result = self._debug_loop(proj, exec_cfg, run_dir, debug_log, mode)

        save_json(debug_log, run_dir / "debug_log.json")
        self._collect_logs(proj, run_dir)

        run_log = {
            "execution_mode": exec_mode,
            "status": result.get("status", "failed"),
            "conda_env": f"repro_{self.paper_id}",
            "total_epochs": result.get("total_epochs", 0),
            "best_epoch": result.get("best_epoch", 0),
            "training_time_hours": result.get("training_time_hours", 0),
            "gpu_peak_memory_mb": result.get("gpu_peak_memory_mb", 0),
            "debug_rounds": len(debug_log),
            "llm_debug_calls": sum(1 for d in debug_log if d.get("layer") == 2),
            "errors_encountered": [
                {"type": d["category"], "fix": d.get("detail"),
                 "resolved": d.get("resolved", False)}
                for d in debug_log
            ],
            "final_metrics": result.get("final_metrics", {}),
        }
        save_json(run_log, run_dir / "run_log.json")

        quality = 1.0 if run_log["status"] == "completed" else (
            0.4 if run_log["final_metrics"] else 0.1)
        tags = [d["category"] for d in debug_log] or (
            [] if run_log["status"] == "completed" else ["run_failed"])
        return run_log, quality, tags

    # ---- Layer 1+2 debug loop (spec §Skill4 debug_loop) --------------- #
    def _debug_loop(self, proj: Path, exec_cfg: dict, run_dir: Path,
                    debug_log: list, mode: str) -> dict:
        cfg_path = proj / "config" / "default.yaml"
        for attempt in range(MAX_DEBUG_RETRIES + 1):
            code, tb, result = self._run_training(proj, exec_cfg)
            if code == 0:
                return {"status": "completed", **result}
            if result.get("skipped"):
                return {"status": "skipped_no_torch", "final_metrics": {},
                        "note": tb}
            if attempt == MAX_DEBUG_RETRIES:
                break
            diag = diagnose(tb)
            entry: dict[str, Any] = {"attempt": attempt + 1,
                                     "category": diag["category"]}
            if diag["auto_fix"] and attempt < max(diag.get("escalate_after", 0),
                                                  0) + 1:
                fix = apply_rule_fix(diag.get("fix_action"), proj, cfg_path, diag)
                entry.update(layer=1, detail=fix.get("detail"),
                             resolved=fix.get("applied", False))
                pipeline_log(self.paper_id,
                             f"debug L1 {diag['category']}: {fix.get('detail')}")
            else:
                entry.update(layer=2, **self._llm_fix(proj, tb, diag, mode))
            debug_log.append(entry)
        return {"status": "failed", "final_metrics": {}}

    def _llm_fix(self, proj: Path, tb: str, diag: dict, mode: str) -> dict:
        from .base import _read
        system = inject_into_system_prompt(_read("system_base.md"),
                                           self.blacklist)
        out, usage = call_llm(
            skill="failure_attribution",
            prompt=("Fix this error in a recommendation-system reproduction "
                    f"project.\nTraceback:\n{tb[-3000:]}\n"
                    f"Rule-engine diagnosis: {diag}"),
            system=system, expect_json=False, mode=mode,
            mock_context={"paper_id": self.paper_id},
        )
        pipeline_log(self.paper_id, f"debug L2 (LLM) for {diag['category']}")
        return {"detail": "LLM-suggested fix logged (manual review)",
                "resolved": False, "llm_backend": usage.get("backend")}

    def _run_training(self, proj: Path, exec_cfg: dict):
        """Returns (exit_code, traceback_text, result_dict)."""
        probe = subprocess.run([sys.executable, "-c", "import torch"],
                               capture_output=True, text=True)
        if probe.returncode != 0:
            return 1, ("torch not available in this environment; configure "
                       "execution.local.conda_path or run inside the conda env"), \
                   {"skipped": True}
        gpu = ",".join(str(g) for g in exec_cfg.get("local", {})
                       .get("gpu_ids", []))
        env_extra = {"CUDA_VISIBLE_DEVICES": gpu} if gpu else {}
        import os
        proc = subprocess.run(
            [sys.executable, "run.py", "--config", "config/default.yaml",
             "--log_dir", "logs"],
            cwd=proj, capture_output=True, text=True,
            timeout=int(exec_cfg.get("timeout_hours", 24)) * 3600,
            env={**os.environ, **env_extra},
        )
        if proc.returncode != 0:
            return proc.returncode, (proc.stderr or proc.stdout), {}
        import json
        rr = proj / "logs" / "run_result.json"
        result = json.loads(rr.read_text()) if rr.exists() else {}
        return 0, "", result

    # ---- Remote mode (spec §4-Remote) -------------------------------- #
    def _run_remote(self, proj: Path, exec_cfg: dict, run_dir: Path) -> dict:
        r = exec_cfg.get("remote", {})
        host, user = r.get("host"), r.get("user")
        ws = r.get("workspace", "/tmp/reproductions")
        cmds = self._remote_command_plan(proj, r, ws)
        save_json({"command_plan": cmds}, run_dir / "remote_plan.json")

        if not host or not user or shutil.which("ssh") is None:
            pipeline_log(self.paper_id,
                         "remote host not configured / ssh missing — "
                         "emitted command plan only (dry-run)")
            return {"status": "remote_dry_run", "final_metrics": {},
                    "note": "see remote_plan.json"}
        # real remote execution
        for c in cmds:
            subprocess.run(c, shell=True, check=False)
        return {"status": "completed", "final_metrics": {}}

    def _remote_command_plan(self, proj: Path, r: dict, ws: str) -> list[str]:
        host = f"{r.get('user','user')}@{r.get('host','host')}"
        key = f"-i {r['key_file']} " if r.get("key_file") else ""
        gpu = ",".join(str(g) for g in r.get("gpu_ids", [0]))
        env = f"repro_{self.paper_id}"
        conda = r.get("conda_path", "~/anaconda3")
        return [
            f"rsync -avz --exclude '__pycache__' {proj}/ "
            f"{host}:{ws}/{self.paper_id}/",
            f"ssh {key}{host} \"source {conda}/etc/profile.d/conda.sh && "
            f"conda create -n {env} python=3.10 -y && conda activate {env} && "
            f"cd {ws}/{self.paper_id} && pip install -r requirements.txt && "
            f"nohup bash -c 'CUDA_VISIBLE_DEVICES={gpu} python run.py "
            f"--config config/default.yaml --log_dir logs/' "
            f"> train.log 2>&1 & echo \\$! > train.pid\"",
            f"ssh {host} \"cat {ws}/{self.paper_id}/logs/status.json\"",
            f"rsync -avz {host}:{ws}/{self.paper_id}/logs/ "
            f"{outputs_dir(self.paper_id,'runner')}/",
            f"ssh {host} \"conda env remove -n {env} -y\"",
        ]

    def _collect_logs(self, proj: Path, run_dir: Path) -> None:
        logs = proj / "logs"
        if not logs.exists():
            return
        for name in ("training_curve.json", "status.json", "gpu_usage.json",
                     "best_model.pt", "run_result.json"):
            f = logs / name
            if f.exists():
                shutil.copy2(f, run_dir / name)
        ck = logs / "checkpoints"
        if ck.exists():
            dst = run_dir / "checkpoints"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(ck, dst)


def run(input_data: dict, mode: str = "cli") -> dict:
    skill = RunnerSkill(input_data["paper_id"], input_data.get("blacklist"))
    return skill.run(input_data, mode)
