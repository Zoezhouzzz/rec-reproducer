"""JSON schemas + lightweight validator for every skill's I/O (spec §1 common/schema.py).

We intentionally use a tiny hand-rolled validator instead of `jsonschema` so the
framework has zero hard third-party dependency for its control plane.
"""
from __future__ import annotations

from typing import Any

CONFIDENCE_LEVELS = (
    "explicit",
    "table",
    "inferred_text",
    "inferred_convention",
    "missing",
    "auto_adjusted",  # set by Skill 4 when debug agent mutates a param
)

# --------------------------------------------------------------------------- #
# Schemas (subset validation: required keys + types)
# --------------------------------------------------------------------------- #
FEASIBILITY_SCHEMA = {
    "paper_id": str,
    "feasible": bool,
    "score": (int, float),
    "risks": list,
    "datasets_available": list,
    "estimated_gpu_hours": (int, float),
    "recommendation": str,
}

PAPER_INFO_SCHEMA = {
    "paper_id": str,
    "title": str,
    "architecture": dict,
    "hyperparams": dict,
    "optimizer": dict,
    "datasets": list,
    "training": dict,
    "missing_critical": list,
}

EVAL_PROTOCOL_SCHEMA = {
    "metrics": list,
    "eval_protocol": dict,
    "num_runs": (int, float),
    "reports_std": bool,
    "results_table": dict,
}

TECH_PLAN_SCHEMA = {
    "framework": str,
    "dependencies": list,
    "python_version": str,
}

SANITY_CHECK_SCHEMA = {
    "import_check": str,
    "forward_pass": str,
    "mini_train": dict,
    "eval_dry_run": str,
    "total_fix_rounds": int,
    "fixes_applied": list,
}

RUN_LOG_SCHEMA = {
    "execution_mode": str,
    "status": str,
    "total_epochs": (int, float),
    "final_metrics": dict,
}

REPRODUCTION_REPORT_SCHEMA = {
    "paper_id": str,
    "overall_verdict": str,
    "comparison": dict,
}

DATASET_RECORD_SCHEMA = {
    "paper_id": str,
    "timestamp": str,
    "skill": str,
    "status": str,
}


class SchemaError(ValueError):
    """Raised when a skill output fails schema validation."""


def validate(obj: Any, schema: dict, *, name: str = "object") -> list[str]:
    """Return a list of human-readable problems; empty list == valid."""
    problems: list[str] = []
    if not isinstance(obj, dict):
        return [f"{name}: expected dict, got {type(obj).__name__}"]
    for key, expected in schema.items():
        if key not in obj:
            problems.append(f"{name}: missing required key '{key}'")
            continue
        if not isinstance(obj[key], expected):
            exp = (
                "/".join(t.__name__ for t in expected)
                if isinstance(expected, tuple)
                else expected.__name__
            )
            problems.append(
                f"{name}.{key}: expected {exp}, got {type(obj[key]).__name__}"
            )
    return problems


def assert_valid(obj: Any, schema: dict, *, name: str = "object") -> None:
    problems = validate(obj, schema, name=name)
    if problems:
        raise SchemaError(" | ".join(problems))
