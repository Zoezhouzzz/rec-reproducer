# `papers/` — 复现输入目录

每篇论文一个子目录。orchestrator 通过 `paper_id` 来解析所有输入，因此命令行
只需要传 id 这一个参数。

## 目录结构

```
papers/
└── {paper_id}/
    ├── paper.pdf            # 必需 —— 论文 PDF 本体
    ├── blacklist.yaml       # 必需 —— 官方仓库与关键词屏蔽列表（spec §0.1）
    └── supplementary.pdf    # 可选 —— 附录 / 补充材料
                             #   （parse 阶段会自动读取；很多关键超参数
                             #    都藏在附录里）
```

`{paper_id}` 由你自己定，用一个能唯一标识该论文的短 slug 即可
（例如 `SASRec_2018`、`BERT4Rec_2019`）。它会作为下游所有产物的
key（`outputs/{paper_id}/`、`dataset/{paper_id}/records.jsonl`）。

## 新增一篇论文

1. `mkdir papers/{paper_id}`
2. 把 PDF 放进去并命名为 `paper.pdf`（如有附录则同时放 `supplementary.pdf`）。
3. 编写 `blacklist.yaml`，列出该论文的官方仓库以及需要屏蔽的关键词 ——
   schema 参考 `SASRec_2018/blacklist.yaml`。
4. 通过 paper_id 启动 pipeline：

   ```bash
   python orchestrator.py --paper-id {paper_id}
   ```

orchestrator 会自动读取 `papers/{paper_id}/paper.pdf` 和
`papers/{paper_id}/blacklist.yaml`，输入与输出（`outputs/{paper_id}/`）
完全隔离，互不污染。
