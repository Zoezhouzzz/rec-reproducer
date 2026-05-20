# Reproduction Report — Self-Attentive Sequential Recommendation

**Paper ID:** `SASRec_2018`  
**Overall verdict:** ❌ **failed**

## Per-metric comparison

| Dataset | Metric | Paper | Reproduced | Rel. Error | Verdict |
|---|---|---|---|---|---|
| ML-1M | HR@10 | 0.8245 | 0.126667 | -84.64% | ❌ failed |
| ML-1M | NDCG@10 | 0.5905 | 0.052135 | -91.17% | ❌ failed |

## Confidence factors
- explicit hyper-param ratio: **0.538**
- missing hyper-params: **3**
- eval-protocol confidence: **explicit**
- aggregate confidence score: **0.685**

## Failure attribution — ML-1M
- **Most likely cause:** mixed
- If reproduced metrics deviate, the dominant risk is the sampled vs full ranking choice and the negative-sample count.

## Recommendations
- Re-run with full ranking to bracket the metric
- Sweep seeds and report mean ± std
- Search supplementary for missing hyper-params
