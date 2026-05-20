# Eval-script templates (spec §templates/eval_scripts)

Common evaluation variants Skill 5 may recommend when attribution points at an
`eval_protocol_mismatch`. The generated project's `eval/evaluator.py` already
supports both; switch via `config/default.yaml`:

| Variant | config change |
|---|---|
| Full ranking | `eval_protocol: full_ranking` |
| Sampled-100  | `eval_protocol: sampled_ranking` / `sampled_negatives: 100` |
| Sampled-999  | `eval_protocol: sampled_ranking` / `sampled_negatives: 999` |
| No train filter | `filter_train_items: false` |

Re-run only `evaluate(...)` against `best_model.pt`; no retraining needed.
