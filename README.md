# RecPaper Reproducer — Multi-Agent System

Reference implementation of `REPRODUCER_SPEC.md` (v1.0, CLI-first). A 6-skill
pipeline that reproduces recommendation-systems papers **purely from the paper
text** — no official or third-party code is ever consulted (blacklist enforced,
spec §0.1).

```
feasibility → parse → metrics → codegen → runner → evaluate
            confidence lineage threads all six (spec §0.4)
```

## Quick start (offline, zero dependencies)

The control plane is stdlib-only. With no Claude CLI / API key it runs a
deterministic SASRec walkthrough end-to-end via the mock backend:

```bash
cd rec-reproducer
python orchestrator.py --mode mock
```

Outputs land in `outputs/SASRec_2018/` and experience records in
`dataset/SASRec_2018/records.jsonl`.

## Real run

```bash
# Uses the `claude` CLI if on PATH (spec §6); else falls back to mock.
python orchestrator.py --paper path/to/paper.pdf --mode cli

# Version-2 API backend (spec §9):
export ANTHROPIC_API_KEY=sk-...
python orchestrator.py --paper paper.pdf --mode api

# Resume after interruption (spec §0.3 checkpoint):
python orchestrator.py --paper paper.pdf --resume
```

To actually train a generated project install `torch` (and ideally configure a
conda env / GPU in `config.yaml`). Without `torch`, Skill 3e/4 record the real
check as *deferred to the runner's conda env* and the pipeline still completes
so the analysis artifacts are produced.

## Layout

| Path | Role |
|---|---|
| `orchestrator.py` | chains skills, feasibility gate, checkpoint resume |
| `skills/` | 6 skills, each exposing `run(input_data, mode="cli"\|"api"\|"mock")` |
| `common/` | schema, blacklist guard, debug rules, confidence, llm client, dataset registry |
| `prompts/` | system base + per-skill prompts |
| `templates/project_scaffold/` | runnable PyTorch sequential-rec project Skill 3 copies & parameterizes |
| `blacklist.yaml` / `config.yaml` | task + global configuration |
| `outputs/{paper_id}/` | all artifacts (per spec §3 manifest) |
| `dataset/{paper_id}/records.jsonl` | experience dataset (spec §5) |

## Design notes

- **LLM only where required** (spec §6/§3 manifest): feasibility, parse,
  metrics, codegen tech-plan/model-notes, and Skill-5 attribution. Everything
  else (sanity check, comparison, confidence roll-up, meta, logs) is pure script.
- **Debug agent is two-layer** (spec §Skill4): a zero-token Python rule engine
  (`common/debug_rules.py`) handles OOM / NaN / missing-import / file / shape;
  Claude Code is the fallback only when a rule can't match or escalates.
- **Confidence is a lineage**: `parse` seeds it, `codegen` annotates code with
  it, `runner` may downgrade params it auto-adjusts, `evaluate` aggregates it
  into the failure attribution (spec §0.4).
- **Graceful degradation**: missing PyYAML → mini YAML parser; missing Claude
  backend → deterministic mock; missing torch → real run deferred to Skill 4.
