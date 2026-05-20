"""orchestrator.py — main controller chaining all skills (spec §4).

    python orchestrator.py --paper path/to/paper.pdf [--mode cli|api|mock]
                           [--resume] [--config config.yaml]

Implements: blacklist loading, feasibility gate, confidence lineage, checkpoint
resume (spec §0.3), per-skill dataset logging (done inside Skill.run).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.blacklist_guard import load_blacklist, load_yaml  # noqa: E402
from common.io_utils import (  # noqa: E402
    load_json,
    outputs_dir,
    pipeline_log,
    read_checkpoint,
    save_checkpoint,
    save_json,
)
from skills import codegen, evaluate, feasibility, metrics, parse, runner  # noqa: E402

SKILL_SEQUENCE = ["feasibility", "parse", "metrics", "codegen", "runner",
                  "evaluate"]


def generate_paper_id(paper_path: str | None, override: str | None) -> str:
    if override:
        return override
    if paper_path:
        stem = Path(paper_path).stem
        return re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_") or "paper"
    return "SASRec_2018"  # offline default (matches mock walkthrough)


def resolve_paper_inputs(paper_id: str, paper_path: str | None) -> dict:
    """Locate PDF + optional supplementary under papers/{paper_id}/ (spec §1).

    If --paper was passed explicitly, honour it; otherwise pick up
    papers/{paper_id}/paper.pdf when present. Supplementary is always
    discovered from the per-paper directory.
    """
    paper_dir = ROOT / "papers" / paper_id
    resolved_pdf = paper_path
    if resolved_pdf is None:
        candidate = paper_dir / "paper.pdf"
        if candidate.exists():
            resolved_pdf = str(candidate)
    supp = paper_dir / "supplementary.pdf"
    return {
        "paper_pdf": resolved_pdf,
        "supplementary_pdf": str(supp) if supp.exists() else None,
        "paper_dir": str(paper_dir),
    }


_CANONICAL = {
    "feasibility": "feasibility.json",
    "parse": "paper_info.json",
    "metrics": "eval_protocol.json",
    "codegen": "codegen_output.json",
    "runner": "run_log.json",
    "evaluate": "reproduction_report.json",
}


def _load_prev(paper_id: str, skill: str):
    p = ROOT / "outputs" / paper_id / skill / _CANONICAL[skill]
    return load_json(p) if p.exists() else None


def run_pipeline(paper_path: str | None, paper_id: str, config: dict,
                 mode: str, resume: bool) -> dict:
    blacklist = load_blacklist(paper_id)
    inputs = resolve_paper_inputs(paper_id, paper_path)
    done = read_checkpoint(paper_id) if resume else None
    done_idx = SKILL_SEQUENCE.index(done) if done in SKILL_SEQUENCE else -1
    pipeline_log(paper_id, f"=== pipeline start (mode={mode}, "
                           f"resume_from='{done}', pdf='{inputs['paper_pdf']}',"
                           f" supp='{inputs['supplementary_pdf']}') ===")

    def need(skill: str) -> bool:
        return not (resume and SKILL_SEQUENCE.index(skill) <= done_idx)

    common_in = {"paper_id": paper_id, "blacklist": blacklist,
                 "paper_pdf": inputs["paper_pdf"],
                 "supplementary_pdf": inputs["supplementary_pdf"]}

    # ---- Skill 0: feasibility ----
    if need("feasibility"):
        r = feasibility.run(common_in, mode)
        feas = r["output"]
    else:
        feas = _load_prev(paper_id, "feasibility")
    score = float(feas.get("score", 0.0))
    if score < 0.4:
        pipeline_log(paper_id, f"feasibility score {score} < 0.4 -> SKIP")
        return {"status": "skipped", "reason": "low feasibility",
                "score": score}
    if score <= 0.6:
        pipeline_log(paper_id, f"feasibility score {score} in [0.4,0.6] -> "
                               "needs human review (continuing per config)")
    save_checkpoint(paper_id, "feasibility")

    # ---- Skill 1: parse ----
    paper_info = (parse.run({**common_in, "feasibility": feas}, mode)["output"]
                  if need("parse") else _load_prev(paper_id, "parse"))
    save_checkpoint(paper_id, "parse")

    # ---- Skill 2: metrics ----
    eval_protocol = (
        metrics.run({**common_in, "paper_info": paper_info}, mode)["output"]
        if need("metrics") else _load_prev(paper_id, "metrics"))
    save_checkpoint(paper_id, "metrics")

    # ---- Skill 3: codegen ----
    if need("codegen"):
        cg = codegen.run({"paper_id": paper_id, "blacklist": blacklist,
                          "paper_info": paper_info,
                          "eval_protocol": eval_protocol}, mode)["output"]
    else:
        cg = _load_prev(paper_id, "codegen")
    project_dir = cg["project_dir"]
    save_checkpoint(paper_id, "codegen")

    # ---- Skill 4: runner ----
    if need("runner"):
        run_log = runner.run({"paper_id": paper_id, "blacklist": blacklist,
                              "project_dir": project_dir,
                              "config": config}, mode)["output"]
    else:
        run_log = _load_prev(paper_id, "runner")
    save_checkpoint(paper_id, "runner")

    # ---- Skill 5: evaluate ----
    report = evaluate.run({"paper_id": paper_id, "blacklist": blacklist,
                           "run_log": run_log,
                           "eval_protocol": eval_protocol,
                           "paper_info": paper_info}, mode)["output"]
    save_checkpoint(paper_id, "evaluate")

    summary = {
        "paper_id": paper_id,
        "status": "completed",
        "overall_verdict": report.get("overall_verdict"),
        "outputs": str(outputs_dir(paper_id)),
        "report": str(ROOT / "outputs" / paper_id / "evaluate"
                      / "reproduction_report.md"),
    }
    save_json(summary, outputs_dir(paper_id) / "pipeline_summary.json")
    pipeline_log(paper_id, f"=== pipeline done: {report.get('overall_verdict')} ===")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="RecPaper Reproducer pipeline")
    ap.add_argument("--paper", help="path to paper PDF "
                                    "(omit -> offline SASRec mock walkthrough)")
    ap.add_argument("--paper-id", help="override paper id")
    ap.add_argument("--mode", default="cli", choices=["cli", "api", "mock"],
                    help="LLM backend (cli falls back to mock if unavailable)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--resume", action="store_true",
                    help="resume from last checkpoint")
    args = ap.parse_args()

    config = load_yaml(args.config) if Path(args.config).exists() else {}
    paper_id = generate_paper_id(args.paper, args.paper_id)
    result = run_pipeline(args.paper, paper_id, config, args.mode, args.resume)
    print("\n" + "=" * 60)
    for k, v in result.items():
        print(f"{k:>18}: {v}")
    print("=" * 60)


if __name__ == "__main__":
    main()
