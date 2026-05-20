"""Skill registry. Every skill exposes `run(input_data, mode="cli"|"api")`
(spec §9 — Version-2 forward compatibility)."""
from . import codegen, evaluate, feasibility, metrics, parse, runner

SKILLS = {
    "feasibility": feasibility,
    "parse": parse,
    "metrics": metrics,
    "codegen": codegen,
    "runner": runner,
    "evaluate": evaluate,
}

__all__ = ["SKILLS", "feasibility", "parse", "metrics", "codegen", "runner",
           "evaluate"]
