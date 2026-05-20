"""Skill 5 — Result Comparison (spec §Skill5).

Numeric comparison is PURE Python (no LLM). LLM is invoked only for failure
attribution when a metric deviates > 2%. Reference values come *exclusively*
from eval_protocol.json -> results_table -> <dataset> -> ProposedMethod.
"""
from __future__ import annotations

from common.confidence import attribution_hint, build_confidence_summary
from common.io_utils import outputs_dir, save_json

from .base import Skill

VERDICT_ORDER = ["reproduced", "acceptable", "partial", "failed"]


def classify_error(abs_rel_err: float) -> str:
    if abs_rel_err <= 0.02:
        return "reproduced"
    if abs_rel_err <= 0.05:
        return "acceptable"
    if abs_rel_err <= 0.10:
        return "partial"
    return "failed"


def worst_verdict(vs: list[str]) -> str:
    return max(vs, key=VERDICT_ORDER.index) if vs else "failed"


def compute_comparison(paper_results: dict, repro_results: dict) -> dict:
    """spec §5a — per-dataset, per-metric relative error (pure Python)."""
    comparison: dict = {}
    for dataset, repro_vals in repro_results.items():
        pr = paper_results.get(dataset, {})
        paper_vals = pr.get("ProposedMethod", {})
        comparison[dataset] = {}
        for metric, r in repro_vals.items():
            p = paper_vals.get(metric)
            if p in (None, 0):
                comparison[dataset][metric] = {
                    "paper_value": p, "reproduced_value": r,
                    "relative_error": None, "verdict": "no_reference"}
                continue
            rel = (r - p) / p
            comparison[dataset][metric] = {
                "paper_value": p,
                "reproduced_value": round(r, 6),
                "relative_error": round(rel, 6),
                "relative_error_pct": f"{rel * 100:+.2f}%",
                "verdict": classify_error(abs(rel)),
            }
        graded = [m["verdict"] for m in comparison[dataset].values()
                  if m["verdict"] in VERDICT_ORDER]
        comparison[dataset]["dataset_verdict"] = worst_verdict(graded)
    return comparison


def overall_verdict(comparison: dict) -> str:
    return worst_verdict([c["dataset_verdict"] for c in comparison.values()])


class EvaluateSkill(Skill):
    name = "evaluate"
    output_filename = "reproduction_report.json"

    def execute(self, input_data: dict, mode: str):
        run_log = input_data["run_log"]
        eval_protocol = input_data["eval_protocol"]
        paper_info = input_data.get("paper_info", {})
        ev_dir = outputs_dir(self.paper_id, "evaluate")
        self._last_usage = {"backend": "none"}

        repro = run_log.get("final_metrics", {})
        paper_table = eval_protocol.get("results_table", {})
        comparison = compute_comparison(paper_table, repro)
        verdict = overall_verdict(comparison) if comparison else "failed"
        save_json(comparison, ev_dir / "comparison_table.json")

        # confidence lineage roll-up (spec §0.4)
        auto_adj = [
            {"param": e.get("fix"), "reason": e.get("type")}
            for e in run_log.get("errors_encountered", [])
            if e.get("resolved")
        ]
        conf = build_confidence_summary(paper_info, eval_protocol, auto_adj)
        save_json(conf, ev_dir / "confidence_summary.json")

        reproduced_ok = verdict == "reproduced"
        report = {
            "paper_id": self.paper_id,
            "paper_title": paper_info.get("title", self.paper_id),
            "overall_verdict": verdict,
            "comparison": comparison,
            "confidence_factors": {
                "hyperparams_explicit_ratio":
                    conf["confidence_summary"]["explicit_ratio"],
                "hyperparams_missing_count":
                    conf["confidence_summary"]["missing"],
                "eval_protocol_confidence":
                    conf["confidence_summary"].get("eval_protocol_confidence"),
                "confidence_score":
                    conf["confidence_summary"]["confidence_score"],
            },
            "recommendations": [],
        }

        # 5c — failure attribution only when verdict != reproduced
        if not reproduced_ok and repro:
            hint = attribution_hint(conf, reproduced_ok)
            llm_attr, usage = self.llm(
                prompt_file="evaluate_prompt.md",
                mock_context={"paper_id": self.paper_id},
                mode=mode, schema=None, llm_skill="failure_attribution",
            )
            self._last_usage = usage
            attribution = {**hint}
            if isinstance(llm_attr, dict):
                attribution.update({
                    k: v for k, v in llm_attr.items()
                    if k in ("detail", "supporting_evidence")
                })
                report["recommendations"] = llm_attr.get("recommendations", [])
            for ds, blk in comparison.items():
                if blk["dataset_verdict"] != "reproduced":
                    blk["failure_attribution"] = attribution

        save_json(report, ev_dir / "reproduction_report.json")
        (ev_dir / "reproduction_report.md").write_text(
            self._render_md(report, comparison), encoding="utf-8")

        quality = {"reproduced": 1.0, "acceptable": 0.8,
                   "partial": 0.5, "failed": 0.2}.get(verdict, 0.2)
        tags = [verdict] + ([] if reproduced_ok else ["needs_attribution"])
        return report, quality, tags

    @staticmethod
    def _render_md(report: dict, comparison: dict) -> str:
        emoji = {"reproduced": "✅", "acceptable": "⚠️",
                 "partial": "🟡", "failed": "❌", "no_reference": "❔"}
        L = [
            f"# Reproduction Report — {report['paper_title']}",
            "",
            f"**Paper ID:** `{report['paper_id']}`  ",
            f"**Overall verdict:** {emoji.get(report['overall_verdict'],'')} "
            f"**{report['overall_verdict']}**",
            "",
            "## Per-metric comparison",
            "",
            "| Dataset | Metric | Paper | Reproduced | Rel. Error | Verdict |",
            "|---|---|---|---|---|---|",
        ]
        for ds, blk in comparison.items():
            for metric, m in blk.items():
                if not isinstance(m, dict) or "verdict" not in m:
                    continue  # skip dataset_verdict / failure_attribution
                L.append(
                    f"| {ds} | {metric} | {m.get('paper_value')} | "
                    f"{m.get('reproduced_value')} | "
                    f"{m.get('relative_error_pct','—')} | "
                    f"{emoji.get(m['verdict'],'')} {m['verdict']} |"
                )
        cf = report["confidence_factors"]
        L += [
            "",
            "## Confidence factors",
            f"- explicit hyper-param ratio: **{cf['hyperparams_explicit_ratio']}**",
            f"- missing hyper-params: **{cf['hyperparams_missing_count']}**",
            f"- eval-protocol confidence: **{cf['eval_protocol_confidence']}**",
            f"- aggregate confidence score: **{cf['confidence_score']}**",
        ]
        for ds, blk in comparison.items():
            fa = blk.get("failure_attribution")
            if fa:
                L += ["", f"## Failure attribution — {ds}",
                      f"- **Most likely cause:** {fa.get('most_likely_cause')}",
                      f"- {fa.get('detail','')}"]
        if report.get("recommendations"):
            L += ["", "## Recommendations"]
            L += [f"- {r}" for r in report["recommendations"]]
        return "\n".join(L) + "\n"


def run(input_data: dict, mode: str = "cli") -> dict:
    skill = EvaluateSkill(input_data["paper_id"], input_data.get("blacklist"))
    return skill.run(input_data, mode)
