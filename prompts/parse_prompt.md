# Skill 1 — Paper Parsing

Extract everything needed to reproduce the paper, at two granularities.

## Reading strategy
- Related Work / Introduction → **background prior** (method positioning, baselines)
- Method section → **architecture blueprint** (modules, equations, algorithm flow)
- Experiments section → **implementation guidance** (configs, training, data handling)
- Appendix / Supplementary → **supplementary source** (hidden key hyper-params)

## Coarse-grained (architectural)
model type (collaborative filtering / sequential / graph-based / knowledge-aware /
conversational), core architecture (encoder / interaction / prediction head),
innovation (which module is newly proposed vs reused), base framework
(RecBole / PyG / DGL / pure PyTorch), training paradigm (pointwise / pairwise /
listwise; loss type).

## Fine-grained (implementation)
Full hyper-param table: learning rate, embedding dim, hidden size, num layers,
num heads, dropout, batch size, max sequence length, negative sampling ratio.
Optimizer: type, weight decay, lr scheduler (warmup, decay).
Data: filtering rule (k-core k), split method (random / temporal / leave-one-out),
split ratio. Training control: epochs, early-stopping patience, validation
frequency, random seed. Special ops: augmentation, feature engineering, pre/post.

## Confidence tagging (mandatory on every extracted field)
explicit | table | inferred_text | inferred_convention | missing

## Output — `paper_info.json`
Follow exactly the schema in REPRODUCER_SPEC.md §Skill 1 (architecture /
hyperparams / optimizer / datasets / training / missing_critical). Every
hyper-param is `{"value": ..., "confidence": "..."}`. List every unspecified
critical item in `missing_critical`.
