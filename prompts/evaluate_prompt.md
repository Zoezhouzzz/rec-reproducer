# Skill 5 — Result Comparison (Failure Attribution only)

Numeric comparison is done by pure Python (no LLM). You are invoked ONLY for
**failure attribution**, when at least one metric deviates > 2%.

## Reference rule (hard)
The only reference values are the paper's own Table/Figure numbers, read from
`eval_protocol.json → results_table → <dataset> → ProposedMethod → <metric>`.
Never use third-party reproductions, leaderboards, or repo READMEs.

## Attribution checklist (priority order)
1. **Eval protocol** (most common drift): is `eval_protocol.confidence == explicit`?
   full vs sampled ranking confirmed? #negatives explicit? train items filtered?
2. **Data version**: preprocessed stats vs paper-reported deviation? Amazon
   2014 vs 2018?
3. **Hyper-params**: count `missing` / `inferred_*` params and their sensitivity
   (lr, temperature usually high).
4. **Code bug**: did training loss converge normally? loss down but val metric off?
5. **Randomness**: only 1 seed vs paper's N-run mean? within mean ± 2·std?

## Output
```json
{
  "most_likely_cause": "eval_protocol_mismatch | insufficient_information | data_version | code_bug | randomness | paper_error",
  "detail": "...",
  "supporting_evidence": ["..."],
  "recommendations": ["..."]
}
```
