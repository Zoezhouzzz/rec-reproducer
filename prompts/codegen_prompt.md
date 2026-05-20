# Skill 3 — Code Generation

Input: `paper_info.json` + `eval_protocol.json`. Produce a runnable project.

## 3a Tech plan
Pick the implementation path from `architecture.base_framework`:
| Paper feature | Decision |
|---|---|
| Explicitly RecBole | extend a custom model on RecBole |
| GNN-based | PyTorch Geometric or DGL |
| Sequential / Transformer-based | pure PyTorch |
| Standard CF | RecBole or pure PyTorch |
Emit `tech_plan.json` (framework, dependencies, python_version, entrypoint).

## 3b/3c/3d Code
- Start from `templates/project_scaffold/`.
- `confidence: explicit|table` param → hard-code as the default value.
- `confidence: inferred_*`  → use it, add `# INFERRED` comment.
- `confidence: missing`     → domain default + `# TODO: MISSING` comment.
- Model `forward` follows the paper's equation numbers; every module docstring
  cites the paper section. Type hints everywhere. Shape assertion / comment on
  every intermediate tensor. Must run a CPU dummy forward pass.
- Data pipeline uses `common/dataset_registry.py`; compare computed stats with
  paper-reported stats, warn if deviation > 10%.

## 3e Sanity check (pure script, no LLM)
import check → dummy forward → 1-epoch mini-train (loss must drop) → eval dry run.
Any failure → error report → auto-fix → re-check (≤ 3 rounds). Emit
`sanity_check.json` and `codegen_confidence_summary.json`.

When the scaffold already implements the architecture (e.g. SASRec-style
sequential model) return implementation notes only:
`{"model_name": "...", "notes": [...], "uses_template": true}`.
