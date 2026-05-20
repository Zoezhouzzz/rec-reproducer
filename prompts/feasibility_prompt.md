# Skill 0 — Feasibility Filter

Before any compute is spent, judge whether this paper is suitable for automatic
reproduction.

## Checks
- Public datasets only? (private / proprietary industrial data → not feasible)
- Special hardware? (multi-node distributed, TPU-only → high risk)
- Method completeness? (missing key hyper-params, "details in supplementary"
  with no appendix → risk)
- Heavy pre-training step required? (pretrained embeddings → complexity upgrade)

## Output — `feasibility.json`
Emit exactly this schema:

```json
{
  "paper_id": "<id>",
  "feasible": true,
  "score": 0.82,
  "risks": [
    {"type": "missing_hyperparams", "detail": "...", "severity": "low|medium|high"}
  ],
  "datasets_available": ["ML-1M", "Amazon-Beauty"],
  "estimated_gpu_hours": 4,
  "recommendation": "proceed | needs_human_review | skip"
}
```

## Decision logic (the orchestrator enforces this)
- score < 0.4   → skip
- 0.4 ≤ score ≤ 0.6 → needs_human_review
- score > 0.6   → proceed
