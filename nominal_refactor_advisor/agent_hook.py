"""`nra-hook`: when an agent reads, greps or edits Python, put the NRA command for it in view.

Tristan (#model 29972): every session working on Python should be reminded of NRA at the
moment it reaches for `Read`, `grep` or `Edit`, and NRA ships the reminder itself. Claude Code
runs `nra-hook` before each tool call with the call as JSON on stdin; for a Python target it
answers one line of `additionalContext` naming the commands from the shared task table
(`agent_tasks`, the rows `nra --help` prints), with the file or the grepped name filled in.
It never refuses a call, and says each target once per session.

`nra-hook install` registers it in `~/.claude/settings.json` (replacing an earlier `nra-hook`
entry, so it is idempotent). Another runtime runs `nra-hook` from its own tool-call hook with
the same JSON on stdin.

Once per session the line also says when the installed NRA is behind the main it was installed
from, read from the install's `direct_url.json` and `git ls-remote`.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from importlib import metadata
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.agent_tasks import (
    CLASS_SHAPE,
    EXISTING_OWNER,
    FIELD_ACCESSES,
    FILE_CONTEXT,
    FIND_SYMBOL,
    MERGE_GATE,
    AgentTask,
)
from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir

HOOK_COMMAND = "nra-hook"
SETTINGS = Path.home() / ".claude" / "settings.json"
TOOL_MATCHER = "Read|Edit|Write|MultiEdit|Grep|Bash"
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?")
_PATTERN_KEYWORDS = frozenset({"def", "class", "import", "from", "self", "cls", "async", "return"})
_SHELL_READERS = frozenset({"cat", "head", "tail", "sed", "less", "awk", "nl"})
_SHELL_SEARCHERS = frozenset({"grep", "rg", "ag", "ack"})
_CODEMOD = AgentTask(
    "Rename, move, extract or rebase across every site, proved first",
    "nra codemod --help",
)


@dataclass(frozen=True)
class Hint:
    """What one tool call is about to touch, and the NRA commands that answer it."""

    target: str
    tasks: tuple[tuple[AgentTask, str], ...]

    def line(self) -> str:
        commands = "; ".join(f"{task.question} `{command}`" for task, command in self.tasks)
        return f"NRA (static, cached, sub-second) for `{self.target}`: {commands}."


class ToolUse(ABC):
    """A tool an agent uses on source, and how its input names a Python target."""

    tools: ClassVar[frozenset[str]]

    @staticmethod
    @abstractmethod
    def hint(tool_input: Mapping[str, object]) -> Hint | None: ...

    @staticmethod
    def of(tool_name: str) -> type[ToolUse] | None:
        return next((use for use in ToolUse.__subclasses__() if tool_name in use.tools), None)


def _python_file(value: object) -> str:
    text = str(value or "")
    return text if text.endswith(".py") else ""


def _read_hint(path: str) -> Hint:
    return Hint(
        path,
        (
            (FILE_CONTEXT, FILE_CONTEXT.command.replace("path/to/file.py", path)),
            (FIND_SYMBOL, FIND_SYMBOL.command),
            (CLASS_SHAPE, CLASS_SHAPE.command),
        ),
    )


def _search_hint(pattern: str, where: str) -> Hint:
    names = [word for word in _IDENTIFIER.findall(pattern) if word not in _PATTERN_KEYWORDS]
    name = names[-1].rpartition(".")[2] if names else "NAME"
    return Hint(
        f"{pattern} in {where}",
        (
            (FIND_SYMBOL, FIND_SYMBOL.command.replace("Class.method", name)),
            (FIELD_ACCESSES, FIELD_ACCESSES.command.replace("name", name, 1)),
            (EXISTING_OWNER, EXISTING_OWNER.command),
        ),
    )


class ReadUse(ToolUse):
    tools = frozenset({"Read"})

    @staticmethod
    def hint(tool_input: Mapping[str, object]) -> Hint | None:
        path = _python_file(tool_input.get("file_path"))
        return _read_hint(path) if path else None


class EditUse(ToolUse):
    tools = frozenset({"Edit", "Write", "MultiEdit"})

    @staticmethod
    def hint(tool_input: Mapping[str, object]) -> Hint | None:
        path = _python_file(tool_input.get("file_path"))
        if not path:
            return None
        return Hint(
            path,
            (
                (FILE_CONTEXT, FILE_CONTEXT.command.replace("path/to/file.py", path)),
                (_CODEMOD, _CODEMOD.command),
                (MERGE_GATE, MERGE_GATE.command.replace("PATHS", path)),
            ),
        )


class GrepUse(ToolUse):
    tools = frozenset({"Grep"})

    @staticmethod
    def hint(tool_input: Mapping[str, object]) -> Hint | None:
        where = " ".join(
            str(tool_input.get(key) or "") for key in ("path", "glob", "type")
        ).strip()
        if ".py" not in where and str(tool_input.get("type") or "") != "py":
            return None
        return _search_hint(str(tool_input.get("pattern") or ""), where)


class BashUse(ToolUse):
    tools = frozenset({"Bash"})

    @staticmethod
    def hint(tool_input: Mapping[str, object]) -> Hint | None:
        for segment in re.split(r"\|\||&&|[|;]", str(tool_input.get("command") or "")):
            try:
                words = shlex.split(segment)
            except ValueError:
                continue
            if not words:
                continue
            program = Path(words[0]).name
            arguments = _ShellArguments.of(words[1:])
            if program in _SHELL_SEARCHERS and arguments.operands[1:]:
                pattern, *paths = arguments.operands
                files = [path for path in paths if path.endswith(".py")]
                if files:
                    return _search_hint(pattern, " ".join(files))
            if program in _SHELL_READERS:
                files = [path for path in arguments.operands if path.endswith(".py")]
                if files:
                    return _read_hint(files[0])
        return None


@dataclass(frozen=True)
class _ShellArguments:
    """A command's operands: its words minus flags and the targets of `>`/`>>` redirects, so
    `cat > new.py <<EOF` writes a file rather than reading one."""

    operands: tuple[str, ...]

    @classmethod
    def of(cls, words: Sequence[str]) -> _ShellArguments:
        operands: list[str] = []
        redirected = False
        for word in words:
            if word in (">", ">>"):
                redirected = True
            elif redirected or word.startswith((">", "-")):
                redirected = False
            else:
                operands.append(word)
        return cls(tuple(operands))


@dataclass(frozen=True)
class SessionMemory:
    """The targets a session was already told about, so each is said once."""

    path: Path

    @classmethod
    def of(cls, session_id: str) -> SessionMemory:
        """The session's memory, created empty the first time the session calls the hook."""
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id or "no-session")
        memory = cls(default_query_index_cache_dir().parent / "hook-sessions" / f"{safe}.txt")
        memory.path.parent.mkdir(parents=True, exist_ok=True)
        memory.path.touch()
        return memory

    def seen(self) -> frozenset[str]:
        return frozenset(self.path.read_text().splitlines())

    def remember(self, key: str) -> None:
        with self.path.open("a") as handle:
            handle.write(f"{key}\n")


def staleness_note() -> str:
    """`installed NRA abc1234 is behind main def5678` when it is, else ""."""

    origin = json.loads(
        metadata.distribution("nominal-refactor-advisor").read_text("direct_url.json") or "{}"
    )
    installed = origin.get("vcs_info", {}).get("commit_id", "")
    revision = origin.get("vcs_info", {}).get("requested_revision", "")
    if not installed or not revision:
        return ""
    listed = subprocess.run(
        ("git", "ls-remote", origin["url"], revision),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    ).stdout.split()
    latest = listed[0] if listed else installed
    if latest == installed:
        return ""
    return (
        f" Installed NRA {installed[:8]} is behind {revision} {latest[:8]}: newer verbs and gates "
        "exist; reinstall to get them."
    )


@dataclass(frozen=True)
class HookEvent:
    """The part of a Claude Code tool-hook event the hook reads; other keys are ignored."""

    tool_name: str = ""
    tool_input: Mapping[str, object] = field(default_factory=dict)
    session_id: str = ""
    hook_event_name: str = "PreToolUse"

    @classmethod
    def decode(cls, payload: Mapping[str, object]) -> HookEvent:
        declared = {member.name for member in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in declared})  # type: ignore[arg-type]


def answer(event: HookEvent, memory: SessionMemory) -> str:
    """The hook's stdout for one tool call: one `additionalContext` line, or nothing."""

    use = ToolUse.of(event.tool_name)
    if use is None:
        return ""
    hint = use.hint(event.tool_input)
    seen = memory.seen()
    if hint is None or hint.target in seen:
        return ""
    memory.remember(hint.target)
    text = hint.line()
    if "@staleness" not in seen:
        memory.remember("@staleness")
        text += staleness_note()
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": event.hook_event_name,
                "additionalContext": text,
            }
        }
    )


def install(settings: Path, command: str) -> str:
    """Register `command` as a PreToolUse hook for the source tools, replacing an earlier one."""

    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.touch()
    current = json.loads(settings.read_text() or "{}")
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
    kept.append({"matcher": TOOL_MATCHER, "hooks": [{"type": "command", "command": command}]})
    current["hooks"]["PreToolUse"] = kept
    settings.write_text(json.dumps(current, indent=2) + "\n")
    replaced = len(entries) - (len(kept) - 1)
    return f"registered `{command}` for {TOOL_MATCHER} in {settings}" + (
        f", replacing {replaced} earlier NRA entry" if replaced else ""
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=HOOK_COMMAND,
        description="Put the NRA command in view when an agent reads, greps or edits Python",
    )
    parser.add_argument(
        "action", nargs="?", default="answer", choices=("answer", "install"),
        help="answer: read one hook event on stdin (default); install: register in settings",
    )
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    args = parser.parse_args(argv)
    if args.action == "install":
        executable = shutil.which(HOOK_COMMAND) or str(Path(sys.argv[0]).absolute())
        print(install(args.settings, executable))
        return 0
    event = HookEvent.decode(json.loads(sys.stdin.read() or "{}"))
    output = answer(event, SessionMemory.of(event.session_id))
    if output:
        print(output)
    return 0
