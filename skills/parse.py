"""Skill 1 — Paper Parsing (spec §Skill1).

Extracts architecture + hyper-params + datasets + training config, every field
confidence-tagged. Emits paper_info.json and an explicit-ratio summary that
seeds the confidence lineage (spec §0.4).
"""
from __future__ import annotations

from common import schema as S
from common.confidence import build_confidence_summary
from common.io_utils import outputs_dir, save_json

from .base import Skill


class ParseSkill(Skill):
    name = "parse"
    schema = S.PAPER_INFO_SCHEMA
    output_filename = "paper_info.json"

    def execute(self, input_data: dict, mode: str):
        pdf = input_data.get("paper_pdf")
        supp = input_data.get("supplementary_pdf")
        input_files = [p for p in (pdf, supp) if p]
        out, usage = self.llm(
            prompt_file="parse_prompt.md",
            input_files=input_files or None,
            mock_context={"paper_id": self.paper_id},
            mode=mode,
        )
        self._last_usage = usage
        out.setdefault("paper_id", self.paper_id)

        # seed the confidence lineage immediately (spec §0.4)
        summary = build_confidence_summary(out)
        save_json(summary, outputs_dir(self.paper_id, "parse")
                  / "confidence_seed.json")

        cs = summary["confidence_summary"]
        quality = cs["confidence_score"]
        tags = []
        if cs["missing"]:
            tags.append("missing_hyperparams")
        if out.get("training", {}).get("loss", "").count("+"):
            tags.append("complex_loss_function")
        return out, quality, tags


def run(input_data: dict, mode: str = "cli") -> dict:
    skill = ParseSkill(input_data["paper_id"], input_data.get("blacklist"))
    return skill.run(input_data, mode)
