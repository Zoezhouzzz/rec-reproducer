# RecPaper Reproducer —— 多 Agent 系统

`REPRODUCER_SPEC.md`（v1.0，CLI 优先）的参考实现。一个 6-skill pipeline，
**仅依据论文文本** 复现推荐系统论文 —— 全程不查阅任何官方或第三方代码
（黑名单强制约束，spec §0.1）。

```
feasibility → parse → metrics → codegen → runner → evaluate
            confidence lineage 贯穿全部六个 skill（spec §0.4）
```

## 快速上手（离线，零依赖）

控制面只用 Python 标准库。在没有 Claude CLI / API key 的情况下，可以通过
mock backend 端到端跑一遍确定性的 SASRec walkthrough：

```bash
cd rec-reproducer
python orchestrator.py --mode mock
```

产物落在 `outputs/SASRec_2018/`，经验记录落在
`dataset/SASRec_2018/records.jsonl`。

## 真实运行

```bash
# 如果 PATH 中有 `claude` CLI 则会使用它（spec §6）；否则回退到 mock。
python orchestrator.py --paper path/to/paper.pdf --mode cli

# 使用 v2 API backend（spec §9）：
export ANTHROPIC_API_KEY=sk-...
python orchestrator.py --paper paper.pdf --mode api

# 中断后从 checkpoint 恢复（spec §0.3）：
python orchestrator.py --paper paper.pdf --resume
```

如果要真正训练生成出来的项目，需要安装 `torch`（最好在 `config.yaml` 里
配置好 conda 环境 / GPU）。没有 `torch` 时，Skill 3e/4 会把真正的检查
*延后到 runner 的 conda 环境* 里执行，pipeline 仍然能跑完并产出分析产物。

## 目录结构

| 路径 | 作用 |
|---|---|
| `orchestrator.py` | 串起所有 skill、可行性门控、checkpoint 恢复 |
| `skills/` | 6 个 skill，每个都暴露 `run(input_data, mode="cli"\|"api"\|"mock")` |
| `common/` | schema、黑名单守卫、debug 规则、confidence、LLM client、数据集注册表 |
| `prompts/` | 系统基础 prompt + 每个 skill 的 prompt |
| `templates/project_scaffold/` | Skill 3 复制并参数化的可运行 PyTorch 序列推荐项目模板 |
| `blacklist.yaml` / `config.yaml` | 任务级 + 全局配置 |
| `outputs/{paper_id}/` | 全部产物（按 spec §3 manifest 组织） |
| `dataset/{paper_id}/records.jsonl` | 经验数据集（spec §5） |

## 设计要点

- **仅在必要处使用 LLM**（spec §6 / §3 manifest）：feasibility、parse、
  metrics、codegen 的 tech-plan / model-notes，以及 Skill-5 的归因分析。
  其它部分（sanity check、对比、confidence 汇总、meta、日志）全部是纯脚本。
- **Debug agent 双层架构**（spec §Skill4）：零 token 的 Python 规则引擎
  (`common/debug_rules.py`) 处理 OOM / NaN / 缺失 import / 文件 / shape；
  Claude Code 仅在规则无法命中或主动 escalate 时作为兜底。
- **Confidence 是一条 lineage**：`parse` 播种、`codegen` 把它标注到代码、
  `runner` 可能把自动调整过的参数降级、`evaluate` 把它聚合进失败归因
  （spec §0.4）。
- **优雅降级**：缺少 PyYAML → 切到迷你 YAML 解析器；缺少 Claude backend →
  使用确定性 mock；缺少 torch → 真实运行延后到 Skill 4 执行。
