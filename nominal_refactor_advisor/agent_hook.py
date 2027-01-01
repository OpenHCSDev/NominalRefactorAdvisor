"""Claude Code ``PreToolUse`` stdin JSON hook and settings installer (``nra-hook``)."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily
from python_introspect.program_graph import ProgramGraph

HOOK_COMMAND = "nra-hook"
SETTINGS = Path.home() / ".claude" / "settings.json"
TOOL_MATCHER = "Read|Edit|Write|MultiEdit|Grep|Bash"
_SHELL_READERS: frozenset[str] = frozenset(
    {"cat", "head", "tail", "sed", "less", "awk", "nl"}
)
_SHELL_SEARCHERS: frozenset[str] = frozenset({"grep", "rg", "ag", "ack"})
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")


def _display_rel_py(raw_path: str, cwd: Path) -> str:
    if not raw_path or not raw_path.endswith(".py"):
        return ""
    cand = Path(raw_path)
    resolved = cand.resolve() if cand.is_absolute() else (cwd / cand).resolve()
    if any(
        part in ("site-packages", "__pycache__", ".venv", "venv", "build", "dist")
        for part in resolved.parts
    ):
        return ""
    if resolved.is_relative_to(cwd.resolve()):
        return str(resolved.relative_to(cwd.resolve()))
    return raw_path


def _extract_grep_symbol(pattern: str) -> tuple[str, str]:
    cleaned = pattern.strip()
    if not cleaned:
        return ("", "")
    for prefix, kind in (("class ", "class"), ("def ", "def"), ("async def ", "def")):
        if cleaned.startswith(prefix):
            rest = re.split(
                r"[^A-Za-z0-9_.]", cleaned[len(prefix) :].strip(), maxsplit=1
            )[0]
            if _IDENT_RE.match(rest):
                return (kind, rest)
    stripped = re.sub(r"^\\b|\\b$|\^|\$", "", cleaned)
    if _IDENT_RE.match(stripped) and len(stripped) >= 3:
        kind = "class" if stripped[0].isupper() and "." not in stripped else "symbol"
        return (kind, stripped)
    return ("", "")


class HookToolHandler(DeclaredFamily, affix="HookHandler"):
    """Nominal family of Claude Code PreToolUse advice handlers."""

    matched_tools: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def handler_for(cls, tool_name: str) -> type[HookToolHandler] | None:
        for member in cls.members_with(cls):
            if tool_name in member.matched_tools:
                return member
        return None

    @classmethod
    def build_hint(
        cls, tool_input: Mapping[str, object], cwd: Path
    ) -> tuple[str, str] | None:
        del tool_input, cwd
        return None


class ReadHookHandler(HookToolHandler):
    matched_tools = frozenset({"Read"})

    @classmethod
    def build_hint(
        cls, tool_input: Mapping[str, object], cwd: Path
    ) -> tuple[str, str] | None:
        raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
        rel = _display_rel_py(raw_path, cwd)
        if not rel:
            return None
        return (
            f"read:{rel}",
            f"NRA tip: run `nra query file-context {rel}` for cached imports, inbound reachers, classes, and MROs without full-file reads.",
        )


class EditHookHandler(HookToolHandler):
    matched_tools = frozenset({"Edit", "Write", "MultiEdit"})

    @classmethod
    def build_hint(
        cls, tool_input: Mapping[str, object], cwd: Path
    ) -> tuple[str, str] | None:
        raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
        rel = _display_rel_py(raw_path, cwd)
        if not rel:
            return None
        return (
            f"edit:{rel}",
            f"NRA tip: for multi-site renames, moves, or collapses on `{rel}`, prefer C3-proved `nra codemod --help` / `nra fix {rel}` over manual edits.",
        )


class GrepHookHandler(HookToolHandler):
    matched_tools = frozenset({"Grep"})

    @classmethod
    def build_hint(
        cls, tool_input: Mapping[str, object], cwd: Path
    ) -> tuple[str, str] | None:
        del cwd
        kind, sym = _extract_grep_symbol(str(tool_input.get("pattern") or ""))
        if not sym:
            return None
        if kind == "class":
            return (
                f"grep:{sym}",
                f"NRA tip: `nra query mro {sym}` and `nra query symbol {sym} --source` resolve C3 MRO, subclasses, and callers directly.",
            )
        return (
            f"grep:{sym}",
            f"NRA tip: `nra query symbol {sym} --source` or `nra query field {sym}` resolves AST definitions and callers faster than text grep.",
        )


class BashHookHandler(HookToolHandler):
    matched_tools = frozenset({"Bash"})

    @classmethod
    def build_hint(
        cls, tool_input: Mapping[str, object], cwd: Path
    ) -> tuple[str, str] | None:
        cmd = str(tool_input.get("command") or "").strip()
        if not cmd or "nra " in f" {cmd} ":
            return None
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            return None
        if not tokens:
            return None
        prog = Path(tokens[0]).name
        if prog in _SHELL_READERS:
            for tok in tokens[1:]:
                rel = _display_rel_py(tok, cwd)
                if rel:
                    return (
                        f"read:{rel}",
                        f"NRA tip: `nra query file-context {rel}` gives instant structural context for `{rel}`.",
                    )
        if prog in _SHELL_SEARCHERS:
            non_flags = [t for t in tokens[1:] if not t.startswith("-")]
            if non_flags:
                kind, sym = _extract_grep_symbol(non_flags[0])
                if sym:
                    verb = "mro" if kind == "class" else "symbol"
                    extra = "" if verb == "mro" else " --source"
                    return (
                        f"grep:{sym}",
                        f"NRA tip: `nra query {verb} {sym}{extra}` queries the cached AST ProgramGraph instead of text `{prog}`.",
                    )
        return None


def _session_memory_path(session_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id or "no-session")
    mem = ProgramGraph.default_cache_dir() / "hook-sessions" / f"{safe}.txt"
    mem.parent.mkdir(parents=True, exist_ok=True)
    if not mem.exists():
        mem.touch()
    return mem


def staleness_note() -> str:
    try:
        raw_url = (
            metadata.distribution("nominal-refactor-advisor").read_text(
                "direct_url.json"
            )
            or "{}"
        )
        origin = json.loads(raw_url)
    except (metadata.PackageNotFoundError, json.JSONDecodeError, OSError):
        return ""
    vcs = origin.get("vcs_info")
    if not isinstance(vcs, Mapping):
        return ""
    installed = str(vcs.get("commit_id") or "")
    revision = str(vcs.get("requested_revision") or "")
    url = str(origin.get("url") or "")
    if not installed or not revision or not url:
        return ""
    try:
        listed = subprocess.run(
            ("git", "ls-remote", url, revision),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return ""
    latest = listed[0] if listed else installed
    if latest == installed:
        return ""
    return (
        f" Installed NRA {installed[:8]} is behind {revision} {latest[:8]}: "
        "newer verbs and gates exist; reinstall to get them."
    )


def answer_hook_payload(payload: Mapping[str, object], memory: Path) -> str:
    tool_name = str(payload.get("tool_name") or "")
    handler_cls = HookToolHandler.handler_for(tool_name)
    if handler_cls is None:
        return ""
    raw_input = payload.get("tool_input")
    tool_input = raw_input if isinstance(raw_input, Mapping) else {}
    cwd = Path(str(payload.get("cwd") or ".")).resolve()
    hint = handler_cls.build_hint(tool_input, cwd)
    if hint is None:
        return ""
    dedup_key, advice_text = hint
    seen = frozenset(memory.read_text(encoding="utf-8").splitlines())
    if dedup_key in seen:
        return ""
    with memory.open("a", encoding="utf-8") as handle:
        handle.write(f"{dedup_key}\n")
        if "@staleness" not in seen:
            handle.write("@staleness\n")
            advice_text += staleness_note()
    event_name = str(payload.get("hook_event_name") or "PreToolUse")
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": advice_text,
            }
        }
    )


def install(settings: Path, command: str) -> str:
    settings.parent.mkdir(parents=True, exist_ok=True)
    if not settings.exists():
        settings.touch()
    current = json.loads(settings.read_text(encoding="utf-8") or "{}")
    entries = current.setdefault("hooks", {}).setdefault("PreToolUse", [])
    kept = [
        entry
        for entry in entries
        if not any(
            str(hook.get("command", "")).split()[:1]
            and Path(str(hook.get("command", "")).split()[0]).name == HOOK_COMMAND
            for hook in entry.get("hooks", [])
        )
    ]
    kept.append(
        {"matcher": TOOL_MATCHER, "hooks": [{"type": "command", "command": command}]}
    )
    current["hooks"]["PreToolUse"] = kept
    settings.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    replaced = len(entries) - (len(kept) - 1)
    suffix = f", replacing {replaced} earlier NRA entry" if replaced else ""
    return f"registered `{command}` for {TOOL_MATCHER} in {settings}{suffix}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=HOOK_COMMAND,
        description="Emit session-deduplicated NRA structural guidance on Claude Code PreToolUse events.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="answer",
        choices=("answer", "install"),
        help="answer: read one PreToolUse event on stdin (default); install: register in ~/.claude/settings.json",
    )
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.action == "install":
        resolved_cmd = shutil.which(HOOK_COMMAND) or str(Path(sys.argv[0]).resolve())
        print(install(args.settings, resolved_cmd))
        return 0
    raw_stdin = sys.stdin.read().strip()
    if not raw_stdin:
        return 0
    payload = json.loads(raw_stdin)
    if not isinstance(payload, Mapping):
        return 0
    session_id = str(payload.get("session_id") or "")
    output = answer_hook_payload(payload, _session_memory_path(session_id))
    if output:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
