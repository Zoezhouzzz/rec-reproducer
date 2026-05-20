"""Skill 0 — Feasibility Filter (spec §Skill0).

Quick go/no-go before any compute. score < 0.4 -> skip,
0.4-0.6 -> human review, > 0.6 -> proceed (orchestrator enforces).
"""
from __future__ import annotations

from typing import Any

from common import schema as S

from .base import Skill


class FeasibilitySkill(Skill):
    name = "feasibility"
    schema = S.FEASIBILITY_SCHEMA
    output_filename = "feasibility.json"

    def execute(self, input_data: dict, mode: str):
        pdf = input_data.get("paper_pdf")
        out, usage = self.llm(
            prompt_file="feasibility_prompt.md",
            input_files=[pdf] if pdf else None,
            mock_context={"paper_id": self.paper_id},
            mode=mode,
        )
        self._last_usage = usage
        out.setdefault("paper_id", self.paper_id)

        score = float(out.get("score", 0.0))
        out["recommendation"] = (
            "skip" if score < 0.4
            else "needs_human_review" if score <= 0.6
            else "proceed"
        )
        tags = [r.get("type") for r in out.get("risks", []) if r.get("type")]
        quality = score
        return out, quality, tags


def run(input_data: dict, mode: str = "cli") -> dict:
    skill = FeasibilitySkill(input_data["paper_id"],
                             input_data.get("blacklist"))
    return skill.run(input_data, mode)
