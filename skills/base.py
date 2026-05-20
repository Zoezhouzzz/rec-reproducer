"""Shared skill machinery: prompt loading, LLM call with schema-retry, output
persistence, meta.json, dataset logging, blacklist injection (spec §0.2, §8).

Each skill module defines a `Skill` subclass and a module-level
`run(input_data, mode="cli")` wrapper so the orchestrator (and a future API
driver, spec §9) call a uniform interface.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import schema as S  # noqa: E402
from common.blacklist_guard import inject_into_system_prompt, scan_text  # noqa: E402
from common.io_utils import (  # noqa: E402
    Timer,
    hash_input,
    log_to_dataset,
    outputs_dir,
    pipeline_log,
    save_json,
    write_meta,
)
from common.llm_client import call_llm  # noqa: E402

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

# spec §8 — max retries when LLM output fails schema validation
MAX_SCHEMA_RETRIES = 3


def _read(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


class Skill:
    """Base class. Subclasses set `name`, optionally `schema`, and implement
    `execute(...)` returning (output_obj, quality_score, difficulty_tags)."""

    name: str = "skill"
    schema: dict | None = None
    # canonical artifact name per spec §3 manifest (None -> {name}_output.json)
    output_filename: str | None = None

    def __init__(self, paper_id: str, blacklist: dict | None = None) -> None:
        self.paper_id = paper_id
        self.blacklist = blacklist or {}

    # ---- LLM helper with schema-retry (spec §8 row 1) ------------------- #
    def llm(
        self,
        *,
        prompt_file: str,
        input_files: list[str] | None = None,
        mock_context: dict | None = None,
        mode: str = "cli",
        expect_json: bool = True,
        schema: dict | None = None,
        llm_skill: str | None = None,
    ) -> tuple[Any, dict]:
        system = inject_into_system_prompt(_read("system_base.md"), self.blacklist)
        prompt = _read(prompt_file)
        last_err = None
        for attempt in range(1, MAX_SCHEMA_RETRIES + 1):
            p = prompt if attempt == 1 else (
                prompt + f"\n\n[RETRY {attempt}] Previous output failed schema "
                f"validation: {last_err}. Return ONLY valid JSON for the schema."
            )
            out, usage = call_llm(
                skill=llm_skill or self.name, prompt=p, system=system,
                input_files=input_files, expect_json=expect_json,
                mode=mode, mock_context=mock_context,
            )
            usage["schema_attempts"] = attempt
            sch = schema if schema is not None else self.schema
            if not expect_json or sch is None:
                return out, usage
            problems = S.validate(out, sch, name=self.name)
            if not problems:
                return out, usage
            last_err = "; ".join(problems)
            pipeline_log(self.paper_id,
                         f"{self.name}: schema retry {attempt} ({last_err})")
        return out, {"schema_error": last_err, "schema_attempts":
                     MAX_SCHEMA_RETRIES, "backend": "mock"}

    # ---- subclasses override ------------------------------------------- #
    def execute(self, input_data: Any, mode: str) -> tuple[Any, float, list[str]]:
        raise NotImplementedError

    # ---- the public entrypoint ----------------------------------------- #
    def run(self, input_data: Any, mode: str = "cli") -> dict:
        skill_dir = outputs_dir(self.paper_id, self.name)
        in_hash = hash_input(input_data)
        status, quality, tags, output, usage = "failure", 0.0, [], None, {}
        with Timer() as t:
            try:
                output, quality, tags = self.execute(input_data, mode)
                usage = getattr(self, "_last_usage", {})
                status = "success"
            except Exception as exc:  # noqa: BLE001
                output = {"error": repr(exc), "skill": self.name}
                tags = ["exception"]
                pipeline_log(self.paper_id, f"{self.name} FAILED: {exc!r}")

        # blacklist scan over the textual output (spec §0.1)
        violations = scan_text(str(output), self.blacklist)
        if violations:
            status = "tainted"
            pipeline_log(self.paper_id,
                         f"{self.name}: blacklist violation {violations}")

        fname = self.output_filename or f"{self.name}_output.json"
        out_path = save_json(output, skill_dir / fname)
        out_hash = hash_input(output)
        write_meta(
            skill_dir, skill=self.name, input_hash=in_hash,
            output_hash=out_hash, status=status, wall_time_seconds=t.seconds,
            extra={"blacklist_violations": len(violations)},
        )
        log_to_dataset(self.paper_id, {
            "skill": self.name,
            "step_name": self.name,
            "input_hash": in_hash,
            "output_hash": out_hash,
            "status": status,
            "quality_score": round(quality, 3),
            "failure_reason": output.get("error") if isinstance(output, dict) else None,
            "human_fix": None,
            "retry_count": usage.get("schema_attempts", 0),
            "token_usage": {"prompt": usage.get("prompt"),
                            "completion": usage.get("completion"),
                            "backend": usage.get("backend")},
            "wall_time_seconds": round(t.seconds, 2),
            "difficulty_tags": tags,
            "blacklist_violations": len(violations),
            "output_path": str(out_path),
        })
        return {"status": status, "output": output, "path": str(out_path),
                "quality_score": quality}
