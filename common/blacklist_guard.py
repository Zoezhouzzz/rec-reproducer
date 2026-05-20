"""Blacklist enforcement (spec §0.1 — CRITICAL).

The whole point of this system is to reproduce papers PURELY from the paper text.
This guard:
  * loads blacklist.yaml,
  * injects the constraint into every system prompt,
  * scans generated text/code for blacklisted URLs / import paths,
  * lets the orchestrator mark a step `tainted` and re-run it.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .io_utils import repo_root

try:  # optional dependency; we degrade to a tiny parser if missing
    import yaml  # type: ignore

    _HAVE_YAML = True
except Exception:  # pragma: no cover
    _HAVE_YAML = False


def _mini_yaml(text: str) -> dict:
    """Parse the very small subset of YAML used by blacklist.yaml/config.yaml.

    Supports: `key: value`, nested `key:` blocks (2-space indent), and `- item`
    lists. Good enough for our config files; real YAML used when PyYAML present.
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    last_key: list[tuple[int, str, dict]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        line = raw.strip()
        while stack and indent <= stack[-1][0] and len(stack) > 1:
            stack.pop()
        container = stack[-1][1]
        if line.startswith("- "):
            val = line[2:].strip().strip('"').strip("'")
            if last_key:
                _, k, parent = last_key[-1]
                parent.setdefault(k, [])
                if isinstance(parent[k], list):
                    parent[k].append(val)
            continue
        if ":" in line:
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if val == "":
                child: dict[str, Any] = {}
                container[key] = child
                stack.append((indent, child))
                last_key.append((indent, key, container))
            else:
                if val.lower() in ("true", "false"):
                    container[key] = val.lower() == "true"
                else:
                    try:
                        container[key] = int(val)
                    except ValueError:
                        try:
                            container[key] = float(val)
                        except ValueError:
                            container[key] = val
    return root


def load_yaml(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    if _HAVE_YAML:
        return yaml.safe_load(text) or {}
    return _mini_yaml(text)


def load_blacklist(paper_id: str | None = None, path: str | Path | None = None) -> dict:
    if path is not None:
        path = Path(path)
    elif paper_id:
        # Primary location: papers/{paper_id}/blacklist.yaml (spec §1).
        # Fall back to the repo-root file for backward compatibility.
        per_paper = repo_root() / "papers" / paper_id / "blacklist.yaml"
        path = per_paper if per_paper.exists() else repo_root() / "blacklist.yaml"
    else:
        path = repo_root() / "blacklist.yaml"
    if not path.exists():
        return {"paper_id": paper_id, "blacklisted_repos": [], "blacklisted_keywords": [],
                "blocked_actions": []}
    bl = load_yaml(path)
    bl.setdefault("blacklisted_repos", [])
    bl.setdefault("blacklisted_keywords", [])
    bl.setdefault("blocked_actions", [])
    return bl


def inject_into_system_prompt(system_prompt: str, blacklist: dict) -> str:
    """Replace `{blacklist_urls}` placeholder and append a hard constraint."""
    urls = blacklist.get("blacklisted_repos", []) + blacklist.get(
        "blacklisted_keywords", []
    )
    joined = ", ".join(urls) if urls else "(none)"
    sp = system_prompt.replace("{blacklist_urls}", joined)
    sp += (
        "\n\n## BLACKLIST (HARD CONSTRAINT)\n"
        f"You MUST NOT clone/fetch/curl/wget or reference any of: {joined}\n"
        "Reproduce purely from the paper text. If your output resembles or cites "
        "these, regenerate from scratch."
    )
    return sp


def scan_text(text: str, blacklist: dict) -> list[dict]:
    """Return a list of violations found in arbitrary text/code."""
    violations: list[dict] = []
    needles = blacklist.get("blacklisted_repos", []) + blacklist.get(
        "blacklisted_keywords", []
    )
    low = text.lower()
    for needle in needles:
        if needle and needle.lower() in low:
            violations.append({"type": "blacklisted_reference", "match": needle})
    # generic clone/fetch of any github repo is suspicious in this system
    for m in re.finditer(
        r"(git\s+clone|wget|curl)\s+\S*github\.com/\S+", text, re.IGNORECASE
    ):
        violations.append({"type": "code_fetch", "match": m.group(0)[:120]})
    return violations


def scan_dir(directory: str | Path, blacklist: dict) -> list[dict]:
    """Scan every text-ish file under `directory` for violations."""
    directory = Path(directory)
    out: list[dict] = []
    exts = {".py", ".md", ".txt", ".yaml", ".yml", ".sh", ".cfg", ".json"}
    for fp in directory.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in exts:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for v in scan_text(txt, blacklist):
                v["file"] = str(fp.relative_to(directory))
                out.append(v)
    return out
