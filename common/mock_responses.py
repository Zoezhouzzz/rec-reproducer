"""Deterministic mock LLM outputs (SASRec_2018 walkthrough from spec §2/§3).

Used when no Claude CLI / API backend is reachable so the entire pipeline can be
exercised offline. Every payload is spec-schema compliant.
"""
from __future__ import annotations

from typing import Any


def _feasibility(ctx: dict) -> dict:
    return {
        "paper_id": ctx.get("paper_id", "SASRec_2018"),
        "feasible": True,
        "score": 0.82,
        "risks": [
            {"type": "missing_hyperparams", "detail": "dropout rate partially specified",
             "severity": "low"},
            {"type": "large_scale", "detail": "full Amazon dataset may need >24h",
             "severity": "medium"},
        ],
        "datasets_available": ["ML-1M", "Amazon-Beauty"],
        "estimated_gpu_hours": 4,
        "recommendation": "proceed",
    }


def _paper_info(ctx: dict) -> dict:
    return {
        "paper_id": ctx.get("paper_id", "SASRec_2018"),
        "title": "Self-Attentive Sequential Recommendation",
        "architecture": {
            "type": "sequential",
            "encoder": "transformer",
            "prediction": "dot_product",
            "innovation": "self-attention over user interaction sequence",
            "base_framework": "PyTorch_custom",
            "confidence": "explicit",
        },
        "hyperparams": {
            "lr": {"value": 0.001, "confidence": "explicit"},
            "embed_dim": {"value": 64, "confidence": "explicit"},
            "num_layers": {"value": 2, "confidence": "explicit"},
            "num_heads": {"value": 1, "confidence": "inferred_text",
                          "source": "single-head reported in text"},
            "dropout": {"value": 0.2, "confidence": "explicit"},
            "batch_size": {"value": 128, "confidence": "explicit"},
            "max_seq_len": {"value": 50, "confidence": "explicit"},
            "neg_samples": {"value": 1, "confidence": "inferred_convention"},
        },
        "optimizer": {
            "type": "Adam",
            "weight_decay": {"value": 0.0, "confidence": "missing"},
            "scheduler": {"type": "none", "confidence": "missing"},
        },
        "datasets": [
            {
                "name": "ML-1M",
                "stats": {"users": 6040, "items": 3706,
                          "interactions": 1000209, "density": "4.47%"},
                "filtering": "5-core",
                "split": "leave-one-out",
                "confidence": "explicit",
            },
            {
                "name": "Amazon-Beauty",
                "stats": {"users": 22363, "items": 12101, "interactions": 198502},
                "filtering": "5-core",
                "split": "leave-one-out",
                "confidence": "explicit",
            },
        ],
        "training": {
            "epochs": {"value": 200, "confidence": "explicit"},
            "early_stopping": {"patience": 20, "metric": "NDCG@10",
                               "confidence": "inferred_text"},
            "loss": "binary cross-entropy (next-item)",
            "seed": {"value": None, "confidence": "missing"},
        },
        "missing_critical": [
            "weight_decay not specified",
            "random seed not reported",
        ],
    }


def _eval_protocol(ctx: dict) -> dict:
    return {
        "metrics": [
            {"name": "HR", "k_values": [10]},
            {"name": "NDCG", "k_values": [10]},
        ],
        "eval_protocol": {
            "type": "sampled_ranking",
            "filter_train_items": True,
            "sampled_negatives": 100,
            "confidence": "explicit",
        },
        "num_runs": 1,
        "reports_std": False,
        "results_table": {
            "ML-1M": {
                "ProposedMethod": {"HR@10": 0.8245, "NDCG@10": 0.5905},
                "GRU4Rec": {"HR@10": 0.7501, "NDCG@10": 0.5513},
            },
            "Amazon-Beauty": {
                "ProposedMethod": {"HR@10": 0.4854, "NDCG@10": 0.3219},
                "GRU4Rec": {"HR@10": 0.3949, "NDCG@10": 0.2556},
            },
        },
        "improvement_claims": {
            "ML-1M": "~9.9% HR@10 improvement over GRU4Rec",
            "Amazon-Beauty": "~22.9% HR@10 improvement over GRU4Rec",
        },
    }


def _tech_plan(ctx: dict) -> dict:
    return {
        "framework": "PyTorch_custom",
        "rationale": "Sequential / Transformer-based -> pure PyTorch (spec §3a table)",
        "dependencies": ["torch>=2.0", "numpy", "pyyaml", "tqdm"],
        "python_version": "3.10",
        "entrypoint": "run.py",
    }


def _model_code(ctx: dict) -> dict:
    """Skill 3c: the model body is template-driven; LLM only supplies notes."""
    return {
        "model_name": "sasrec",
        "notes": [
            "Self-attention blocks stacked num_layers times (paper §3.2).",
            "Causal mask enforces left-to-right attention over the sequence.",
            "Prediction = dot product between final hidden state and item embeddings.",
        ],
        "uses_template": True,
    }


def _failure_attribution(ctx: dict) -> dict:
    return {
        "most_likely_cause": "eval_protocol_mismatch",
        "detail": "If reproduced metrics deviate, the dominant risk is the "
        "sampled vs full ranking choice and the negative-sample count.",
        "supporting_evidence": [
            "absolute HR@10 magnitude is regime-sensitive to #negatives",
            "missing weight_decay / seed add variance",
        ],
        "recommendations": [
            "Re-run with full ranking to bracket the metric",
            "Sweep seeds and report mean ± std",
            "Search supplementary for missing hyper-params",
        ],
    }


_DISPATCH = {
    "feasibility": _feasibility,
    "parse": _paper_info,
    "metrics": _eval_protocol,
    "tech_plan": _tech_plan,
    "model_code": _model_code,
    "failure_attribution": _failure_attribution,
}


def mock_for_skill(skill: str, ctx: dict) -> Any:
    fn = _DISPATCH.get(skill)
    if fn is None:
        raise KeyError(f"no mock response registered for skill '{skill}'")
    return fn(ctx)
