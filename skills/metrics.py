"""Skill 2 — Metric Extraction (spec §Skill2).

Extracts the evaluation protocol + the paper's reported numbers. The
`results_table.<dataset>.ProposedMethod` values are the *only* ground truth
Skill 5 is allowed to compare against.
"""
from __future__ import annotations

from common import schema as S

from .base import Skill


class MetricsSkill(Skill):
    name = "metrics"
    schema = S.EVAL_PROTOCOL_SCHEMA
    output_filename = "eval_protocol.json"

    def execute(self, input_data: dict, mode: str):
        pdf = input_data.get("paper_pdf")
        out, usage = self.llm(
            prompt_file="metrics_prompt.md",
            input_files=[pdf] if pdf else None,
            mock_context={"paper_id": self.paper_id},
            mode=mode,
        )
        self._last_usage = usage

        ep = out.get("eval_protocol", {})
        conf = ep.get("confidence", "missing")
        # quality: explicit protocol + presence of a ProposedMethod row
        has_proposed = any(
            "ProposedMethod" in v for v in out.get("results_table", {}).values()
        )
        quality = (0.6 if has_proposed else 0.2) + (
            0.4 if conf in ("explicit", "table") else 0.1
        )
        tags = []
        if conf not in ("explicit", "table"):
            tags.append("ambiguous_eval_protocol")
        if not has_proposed:
            tags.append("missing_results_table")
        return out, min(quality, 1.0), tags


def run(input_data: dict, mode: str = "cli") -> dict:
    skill = MetricsSkill(input_data["paper_id"], input_data.get("blacklist"))
    return skill.run(input_data, mode)
