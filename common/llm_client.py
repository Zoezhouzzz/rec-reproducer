"""LLM backend (spec §6) — Claude Code CLI subprocess with deterministic mock fallback.

Real path:  `claude -p <prompt> --system <system> ...`  (CLI must be on PATH)
Fallback :  a deterministic mock that emits spec-compliant SASRec-style JSON so
            the whole pipeline runs end-to-end offline (CI / no API key).

Every skill calls `call_llm(...)`; the unified `run(input_data, mode)` interface
in skills/base.py decides cli vs api vs mock.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .mock_responses import mock_for_skill


def cli_available() -> bool:
    return shutil.which("claude") is not None


def _extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of an LLM response (handles ```json fences)."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    candidate = fence.group(1) if fence else text
    start = min(
        [i for i in (candidate.find("{"), candidate.find("[")) if i != -1],
        default=-1,
    )
    if start == -1:
        raise ValueError("no JSON found in LLM response")
    depth, in_str, esc = 0, False, False
    open_ch = candidate[start]
    close_ch = "}" if open_ch == "{" else "]"
    for i in range(start, len(candidate)):
        c = candidate[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    return json.loads(candidate[start : i + 1])
    return json.loads(candidate[start:])


def call_llm(
    *,
    skill: str,
    prompt: str,
    system: str,
    input_files: list[str] | None = None,
    expect_json: bool = True,
    mode: str = "cli",
    mock_context: dict | None = None,
) -> tuple[Any, dict]:
    """Return (parsed_output, usage_meta).

    `mode`: "cli" (Claude Code subprocess), "api" (reserved Version 2), or "mock".
    Any failure of the cli/api path degrades gracefully to the mock so the
    pipeline never hard-stops on a missing backend.
    """
    usage: dict[str, Any] = {"backend": mode, "prompt_chars": len(prompt) + len(system)}

    if mode == "cli" and cli_available():
        try:
            argv = ["claude", "-p", prompt, "--system", system]
            for f in input_files or []:
                argv += ["--input-file", str(f)]
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=900
            )
            if proc.returncode == 0 and proc.stdout.strip():
                out = _extract_json(proc.stdout) if expect_json else proc.stdout
                usage.update(backend="claude-cli", returncode=0)
                return out, usage
            usage["cli_stderr"] = proc.stderr[:500]
        except Exception as exc:  # noqa: BLE001
            usage["cli_error"] = repr(exc)
        # fall through to mock

    if mode == "api":
        try:
            return _call_api(skill, prompt, system, expect_json, usage)
        except Exception as exc:  # noqa: BLE001
            usage["api_error"] = repr(exc)
        # fall through to mock

    usage.update(backend="mock", note="deterministic offline fallback")
    return mock_for_skill(skill, mock_context or {}), usage


def _call_api(skill, prompt, system, expect_json, usage) -> tuple[Any, dict]:
    """Reserved Version-2 path (spec §9). Uses the Anthropic SDK if installed."""
    import anthropic  # type: ignore

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model=os.environ.get("RECREP_MODEL", "claude-opus-4-7"),
        max_tokens=8000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    usage.update(
        backend="anthropic-api",
        prompt=getattr(msg.usage, "input_tokens", None),
        completion=getattr(msg.usage, "output_tokens", None),
    )
    return (_extract_json(text) if expect_json else text), usage
