# Skill 2 — Metric Extraction

Extract the full evaluation protocol and the paper-reported numbers — these are
the ground truth for Skill 5.

## Extract
1. **Metric list**: exact names + K values (HR@5, HR@10, NDCG@10, MRR, ...).
2. **Evaluation protocol** (biggest source of reproduction drift):
   - full ranking vs sampled ranking (how many negatives: 100? 999?)
   - grouped evaluation? (cold-start users separately? grouped by interaction count?)
   - filtering at eval time (filter already-interacted training items?)
3. **Results table**: every baseline + proposed-method number from the paper Tables.
4. **Statistics**: std reported? how many runs? significance test?

## Output — `eval_protocol.json`
Follow exactly the schema in REPRODUCER_SPEC.md §Skill 2:

```json
{
  "metrics": [{"name": "HR", "k_values": [10]}, {"name": "NDCG", "k_values": [10]}],
  "eval_protocol": {"type": "full_ranking|sampled_ranking", "filter_train_items": true,
                    "sampled_negatives": null, "confidence": "explicit"},
  "num_runs": 1,
  "reports_std": false,
  "results_table": {"<dataset>": {"ProposedMethod": {"HR@10": 0.0, "NDCG@10": 0.0},
                                  "<baseline>": {"HR@10": 0.0}}},
  "improvement_claims": {"<dataset>": "..."}
}
```

`results_table.<dataset>.ProposedMethod` is the sole reference used by Skill 5.
Tag `eval_protocol.confidence` honestly — if the paper only implies the protocol,
use `inferred_text`, not `explicit`.
