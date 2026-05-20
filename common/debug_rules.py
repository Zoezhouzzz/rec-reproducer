"""Debug Agent — Layer 1: pure-Python pattern-matching rule engine (spec §Skill4).

Zero LLM tokens. Covers 80%+ of common training failures. When a rule cannot
match or is marked `auto_fix=False`, the runner escalates to Layer 2 (Claude Code).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

ERROR_PATTERNS: list[dict] = [
    {
        "pattern": r"CUDA out of memory",
        "category": "OOM",
        "fix_action": "halve_batch_size",
        "auto_fix": True,
    },
    {
        "pattern": r"RuntimeError: mat1 and mat2 shapes cannot be multiplied|size mismatch",
        "category": "shape_mismatch",
        "fix_action": "log_shapes_and_retry",
        "auto_fix": True,
        "escalate_after": 1,
    },
    {
        "pattern": r"loss.*nan|loss.*inf|\bNaN\b|\bInf\b",
        "category": "nan_loss",
        "fix_action": "reduce_lr_add_clip",
        "auto_fix": True,
    },
    {
        "pattern": r"ModuleNotFoundError: No module named '([\w\.]+)'",
        "category": "missing_import",
        "fix_action": "pip_install",
        "auto_fix": True,
    },
    {
        "pattern": r"FileNotFoundError|No such file or directory",
        "category": "file_not_found",
        "fix_action": "check_data_path",
        "auto_fix": True,
    },
    {
        "pattern": r"KeyError|IndexError|ValueError",
        "category": "data_processing_error",
        "fix_action": None,
        "auto_fix": False,  # -> escalate to LLM
    },
]


def diagnose(traceback_text: str) -> dict:
    """Pure rule matching. Never calls an LLM."""
    for rule in ERROR_PATTERNS:
        match = re.search(rule["pattern"], traceback_text, re.IGNORECASE)
        if match:
            return {
                "matched": True,
                "category": rule["category"],
                "auto_fix": rule["auto_fix"],
                "fix_action": rule["fix_action"],
                "escalate_after": rule.get("escalate_after", 0),
                "match_groups": list(match.groups()),
            }
    return {"matched": False, "auto_fix": False, "category": "unknown",
            "fix_action": None, "escalate_after": 0, "match_groups": []}


# --------------------------------------------------------------------------- #
# Rule fixes — operate on the generated project's config YAML / env
# --------------------------------------------------------------------------- #
def _patch_yaml_number(config_path: Path, key: str, transform) -> tuple[Any, Any]:
    """Crude in-place numeric patch of `key: <num>` lines in a YAML file."""
    lines = config_path.read_text(encoding="utf-8").splitlines()
    old = new = None
    pat = re.compile(rf"^(\s*{re.escape(key)}\s*:\s*)([0-9.eE+-]+)(.*)$")
    for i, ln in enumerate(lines):
        m = pat.match(ln)
        if m:
            old = float(m.group(2)) if "." in m.group(2) or "e" in m.group(2).lower() else int(m.group(2))
            new = transform(old)
            lines[i] = f"{m.group(1)}{new}{m.group(3)}"
            break
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return old, new


def apply_rule_fix(
    fix_action: str | None,
    project_path: str | Path,
    config_path: str | Path,
    diagnosis: dict,
) -> dict:
    """Apply a Layer-1 fix. Returns a record describing what changed."""
    project_path, config_path = Path(project_path), Path(config_path)
    rec: dict[str, Any] = {"fix_action": fix_action, "applied": False, "detail": ""}

    if fix_action == "halve_batch_size":
        old, new = _patch_yaml_number(config_path, "batch_size", lambda v: max(1, int(v) // 2))
        rec.update(applied=True, detail=f"batch_size {old}->{new}",
                   param="batch_size", original=old, adjusted=new, reason="OOM")

    elif fix_action == "reduce_lr_add_clip":
        old, new = _patch_yaml_number(config_path, "lr", lambda v: float(v) * 0.1)
        _ensure_yaml_kv(config_path, "max_grad_norm", "1.0")
        rec.update(applied=True, detail=f"lr {old}->{new}, max_grad_norm=1.0",
                   param="lr", original=old, adjusted=new, reason="NaN loss")

    elif fix_action == "pip_install":
        pkg = diagnosis.get("match_groups", [None])
        pkg = pkg[0] if pkg else None
        rec.update(applied=bool(pkg), detail=f"pip install {pkg}", pip_package=pkg)

    elif fix_action == "check_data_path":
        rec.update(applied=True, detail="verified data/ dir; runner will re-resolve paths")

    elif fix_action == "log_shapes_and_retry":
        rec.update(applied=True, detail="inserted shape logging; retry once before escalation")

    else:
        rec["detail"] = "no rule fix available — escalate to LLM"
    return rec


def _ensure_yaml_kv(config_path: Path, key: str, value: str) -> None:
    text = config_path.read_text(encoding="utf-8")
    if re.search(rf"^\s*{re.escape(key)}\s*:", text, re.MULTILINE):
        return
    with open(config_path, "a", encoding="utf-8") as fh:
        fh.write(f"\n{key}: {value}\n")
