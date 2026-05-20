# `papers/` — Reproduction Inputs

One subdirectory per paper. The orchestrator resolves all inputs by `paper_id`,
so the only thing you pass on the command line is the id.

## Layout

```
papers/
└── {paper_id}/
    ├── paper.pdf            # required — the paper itself
    ├── blacklist.yaml       # required — official repo & keyword blocklist (spec §0.1)
    └── supplementary.pdf    # optional — appendix / supplementary material
                             #   (parse picks it up automatically; many critical
                             #    hyperparams live here)
```

`{paper_id}` is yours to choose — use whatever short slug identifies the paper
(e.g. `SASRec_2018`, `BERT4Rec_2019`). It becomes the key for every downstream
artifact (`outputs/{paper_id}/`, `dataset/{paper_id}/records.jsonl`).

## Adding a new paper

1. `mkdir papers/{paper_id}`
2. Drop the PDF in as `paper.pdf` (and `supplementary.pdf` if any).
3. Write `blacklist.yaml` listing the paper's official repo(s) and keywords to
   block — see `SASRec_2018/blacklist.yaml` for the schema.
4. Run the pipeline by id:

   ```bash
   python orchestrator.py --paper-id {paper_id}
   ```

The orchestrator reads `papers/{paper_id}/paper.pdf` and
`papers/{paper_id}/blacklist.yaml` automatically.
