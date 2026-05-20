"""Confidence-tracking data-lineage chain (spec §0.4).

Confidence is not a local feature of Skill 1 — it is a lineage that threads the
whole pipeline. This module owns the weights and the summary builder consumed by
Skill 3 (codegen_confidence_summary) and Skill 5 (failure attribution).
"""
from __future__ import annotations

from typing import Any

# spec §0.4 — global weight table
CONFIDENCE_WEIGHTS = {
    "explicit": 1.0,
    "table": 0.9,
    "inferred_text": 0.6,
    "inferred_convention": 0.4,
    "missing": 0.1,
    "auto_adjusted": 0.3,  # downgraded by Skill 4 debug agent
}

# heuristic sensitivity of common rec-sys hyper-params to final metrics
PARAM_SENSITIVITY = {
    "lr": "high",
    "learning_rate": "high",
    "temperature": "high",
    "embed_dim": "medium",
    "embedding_dim": "medium",
    "hidden_size": "medium",
    "num_layers": "medium",
    "weight_decay": "medium",
    "dropout": "medium",
    "batch_size": "low",
    "num_heads": "low",
    "max_seq_len": "low",
    "neg_samples": "medium",
    "seed": "low",
}


def weight(level: str) -> float:
    return CONFIDENCE_WEIGHTS.get(level, 0.1)


def _iter_params(paper_info: dict):
    """Yield (param_name, confidence_level) for every confidence-tagged field."""
    for name, field in (paper_info.get("hyperparams") or {}).items():
        if isinstance(field, dict) and "confidence" in field:
            yield name, field["confidence"]
    opt = paper_info.get("optimizer") or {}
    for name in ("weight_decay", "scheduler"):
        field = opt.get(name)
        if isinstance(field, dict) and "confidence" in field:
            yield name, field["confidence"]
    tr = paper_info.get("training") or {}
    for name in ("epochs", "early_stopping", "seed"):
        field = tr.get(name)
        if isinstance(field, dict) and "confidence" in field:
            yield name, field["confidence"]


def build_confidence_summary(
    paper_info: dict,
    eval_protocol: dict | None = None,
    auto_adjusted: list[dict] | None = None,
) -> dict:
    """Produce the `confidence_summary` block (spec §0.4)."""
    params = list(_iter_params(paper_info))
    counts = {lvl: 0 for lvl in CONFIDENCE_WEIGHTS}
    for _, lvl in params:
        counts[lvl] = counts.get(lvl, 0) + 1

    total = len(params) or 1
    explicit = counts.get("explicit", 0) + counts.get("table", 0)
    score = sum(weight(lvl) for _, lvl in params) / total

    weakest = sorted(
        (
            {
                "param": name,
                "confidence": lvl,
                "sensitivity": PARAM_SENSITIVITY.get(name, "unknown"),
            }
            for name, lvl in params
            if weight(lvl) < 0.6
        ),
        key=lambda x: weight(x["confidence"]),
    )

    summary = {
        "total_params": len(params),
        "explicit": counts.get("explicit", 0),
        "table": counts.get("table", 0),
        "inferred_text": counts.get("inferred_text", 0),
        "inferred_convention": counts.get("inferred_convention", 0),
        "missing": counts.get("missing", 0),
        "explicit_ratio": round(explicit / total, 3),
        "confidence_score": round(score, 3),
        "weakest_links": weakest,
        "auto_adjusted": auto_adjusted or [],
    }
    if eval_protocol:
        ep = eval_protocol.get("eval_protocol", {})
        summary["eval_protocol_confidence"] = ep.get("confidence", "missing")
    return {"confidence_summary": summary}


def attribution_hint(summary: dict, reproduced_ok: bool) -> dict:
    """Skill 5 core logic (spec §0.4): map confidence state -> likely cause."""
    s = summary["confidence_summary"]
    score = s["confidence_score"]
    ep_conf = s.get("eval_protocol_confidence", "missing")

    if reproduced_ok:
        return {"most_likely_cause": "reproduced", "detail": "metrics within tolerance"}
    if score < 0.6:
        return {
            "most_likely_cause": "insufficient_information",
            "detail": f"confidence_score={score} < 0.6; complete missing params first",
        }
    if ep_conf != "explicit":
        return {
            "most_likely_cause": "eval_protocol_mismatch",
            "detail": f"eval_protocol confidence={ep_conf}; try alternative eval setups",
        }
    if score > 0.8:
        return {
            "most_likely_cause": "code_bug_or_paper_error",
            "detail": f"confidence_score={score} > 0.8 yet failed; needs manual review",
        }
    return {
        "most_likely_cause": "mixed",
        "detail": "no single dominant factor; inspect weakest_links",
    }
