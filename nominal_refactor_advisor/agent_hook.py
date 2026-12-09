"""`nra-hook`: when an agent reads, greps or edits Python, put the NRA command for it in view.

Tristan (#model 29972): every session working on Python should be reminded of NRA at the
moment it reaches for `Read`, `grep` or `Edit`, and NRA ships the reminder itself. Claude Code
runs `nra-hook` before each tool call with the call as JSON on stdin; for a Python target it
answers one line of `additionalContext` naming the commands from the shared task table
(`agent_tasks`, the rows `nra --help` prints), with the file or the grepped name filled in,
and says each target once per session.

Two calls it refuses. A text search whose pattern is nothing but Python names (`X`, `def X`,
`class X`, `a.b`, alternations of them) over Python sources: a `.py` path, include, glob or type,
a directory holding a package, a git grep over a tree holding one, or a pipeline whose earlier
stage reads Python (`find ... -name '*.py' | xargs grep X`). And paging a Python file with
`sed -n 'a,bp'`. Tristan (#model 31016-31028): agents read the hint, ignored it and grepped again;
grep sees characters, not the MRO, overrides, inherited callers or receivers. So the refusal runs
the `nra query` itself and carries its answer. A pattern with quotes in it searches a string
literal or comment and goes through.

`nra-hook install` registers it in `~/.claude/settings.json` (replacing an earlier `nra-hook`
entry, so it is idempotent). Another runtime runs `nra-hook` from its own tool-call hook with
the same JSON on stdin.

Once per session the line also says when the installed NRA is behind the main it was installed
from, read from the install's `direct_url.json` and `git ls-remote`.
"""

from __future__ import annotations

import argparse
import functools
import keyword
import os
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
_SHELL_OPERATORS = frozenset({"|", "||", "&&", ";", "&", "|&"})
_PIPES = frozenset({"|", "|&"})
_PIPELINE_READERS = frozenset({"cat", "find", "fd", "xargs", "head", "tail", "sed", "git", "ls"}) | _SHELL_SEARCHERS
_SEARCH_FILTERS = frozenset({"--include", "-g", "--glob", "-t", "--type"})
_SED_PAGE = re.compile(r"\d+(?:,\d+)?p")
_ANSWER_LINES = 40
_ANSWER_SECONDS = 8
_NOT_SOURCE = frozenset({"node_modules", "__pycache__", "venv", "site-packages", "build", "dist"})
_VALUE_FLAGS = frozenset(
    {"-t", "--type", "-A", "-B", "-C", "-m", "--max-count", "-g", "--glob", "--include",
     "--exclude", "--exclude-dir", "-T", "-f"}
)
_REGEX_SPACE = re.compile(r"\\s[*+]?|\\w[*+]|\.\*")
_REGEX_GROUPING = re.compile(r"\\b|\\[()]|[()^$]")
_DECLARATION_WORDS = frozenset({"def", "class", "async"})
_DOTTED_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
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

    def decision(self, text: str) -> dict[str, str]:
        """The hook's verdict on the call: let it through with `text` in view."""
        return {"additionalContext": text}

    def already_said(self, seen: frozenset[str]) -> bool:
        """Advice is said once per session per target."""
        return self.target in seen

    def combined(self, later: Hint) -> Hint:
        """One command line's verdict from two of its hints: the first advice stands unless the
        later one refuses."""
        return later.overriding(self)

    def overriding(self, earlier: Hint) -> Hint:
        return earlier


@dataclass(frozen=True)
class IdentifierSearch(Hint):
    """A text search for Python names over Python sources: refused every time, with the
    `nra query` that answers it, because a hint was read and walked past."""

    names: tuple[str, ...] = ()
    cwd: Path = Path(".")

    def line(self) -> str:
        bare = [name.rpartition(".")[2] for name in self.names]
        classes = [name for name in bare if name[:1].isupper()]
        members = [name for name in bare if not name[:1].isupper()]
        commands = [f"`nra query symbol {' '.join(bare)} --source` (where, callers, source)"]
        if classes:
            commands.append(f"`nra query mro {' '.join(classes)}` (MRO, overrides, subclasses)")
        if members:
            commands.append(f"`nra query calls {','.join(members)}` (call sites)")
            commands.append(f"`nra query field {members[0]}` (reads and writes)")
        asked = sorted(set(bare), key=len, reverse=True)[:2]
        return (
            f"Refused: text search for Python names {', '.join(self.names)} in {self.target}. "
            "Grep sees characters, not the MRO, overrides, inherited callers or receivers. "
            f"NRA (static, cached, sub-second): {'; '.join(commands)}. "
            "Searching a string literal or a comment? Put its quotes in the pattern.\n"
            + _nra_answer(("query", "symbol", *asked), self.cwd)
        )

    def decision(self, text: str) -> dict[str, str]:
        return {"permissionDecision": "deny", "permissionDecisionReason": text}

    def already_said(self, seen: frozenset[str]) -> bool:
        """A refusal is never a repeat: every identifier search is refused."""
        return False

    def combined(self, later: Hint) -> Hint:
        return self

    def overriding(self, earlier: Hint) -> Hint:
        return self


@dataclass(frozen=True)
class PagedRead(IdentifierSearch):
    """`sed -n 'a,bp' x.py`: paging Python source by line numbers, the fallback agents reach for
    once grep is refused. Refused with the file's structure from NRA in hand."""

    def line(self) -> str:
        return (
            f"Refused: paging {self.target} with sed. NRA (static, cached, sub-second): "
            f"`nra query symbol NAME --source` for one declaration's exact source; "
            f"`nra query file-context {self.target}` for every class, its MRO and peers. "
            "To see exact lines before an edit, use the Read tool with offset and limit.\n"
            + _nra_answer(("query", "file-context", self.target), self.cwd)
        )


def _nra_answer(arguments: Sequence[str], cwd: Path) -> str:
    """The first lines of what `nra ARGUMENTS` prints in `cwd`, so a refusal arrives with its
    answer; empty when NRA cannot answer within a few seconds."""
    nra = Path(sys.argv[0]).with_name("nra")
    executable = str(nra) if nra.exists() else shutil.which("nra")
    if executable is None:
        return ""
    try:
        printed = subprocess.run(
            (executable, *arguments),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_ANSWER_SECONDS,
            check=False,
        ).stdout
    except subprocess.TimeoutExpired:
        return f"(`nra {' '.join(arguments)}` took over {_ANSWER_SECONDS}s; run it yourself.)"
    lines = printed.splitlines()
    shown = "\n".join(lines[:_ANSWER_LINES])
    more = f"\n... {len(lines) - _ANSWER_LINES} more lines" if len(lines) > _ANSWER_LINES else ""
    return f"`nra {' '.join(arguments)}`:\n{shown}{more}"


def _searched_names(pattern: str) -> tuple[str, ...]:
    """The Python names a pattern made only of names searches for (`X`, `def X`, `a.b`,
    alternations, regex anchors and groups around them), else ()."""
    unescaped = pattern.replace("\\|", "|").replace("\\.", ".")
    text = _REGEX_GROUPING.sub("", _REGEX_SPACE.sub(" ", unescaped))
    names: list[str] = []
    for alternative in text.split("|"):
        words = [word for word in alternative.split()]
        name_words = words[1:] if words[:1] and words[0] in _DECLARATION_WORDS else words
        name_words = name_words[1:] if name_words[:1] == ["def"] else name_words
        if len(name_words) != 1:
            return ()
        name = name_words[0]
        if not _DOTTED_NAME.fullmatch(name) or keyword.iskeyword(name):
            return ()
        names.append(name)
    return tuple(names)


class ToolUse(ABC):
    """A tool an agent uses on source, and how its input names a Python target."""

    tools: ClassVar[frozenset[str]]

    @staticmethod
    @abstractmethod
    def hint(tool_input: Mapping[str, object], cwd: Path) -> Hint | None: ...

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


def _search_hint(pattern: str, where: str, cwd: Path) -> Hint:
    searched = _searched_names(pattern)
    if searched:
        return IdentifierSearch(where, (), searched, cwd)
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
    def hint(tool_input: Mapping[str, object], cwd: Path) -> Hint | None:
        path = _python_file(tool_input.get("file_path"))
        return _read_hint(path) if path else None


class EditUse(ToolUse):
    tools = frozenset({"Edit", "Write", "MultiEdit"})

    @staticmethod
    def hint(tool_input: Mapping[str, object], cwd: Path) -> Hint | None:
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


@dataclass(frozen=True)
class GrepInput:
    """The Grep tool's arguments the hook reads; other keys are ignored."""

    pattern: str = ""
    path: str = ""
    glob: str = ""
    type: str = ""

    @classmethod
    def decode(cls, tool_input: Mapping[str, object]) -> GrepInput:
        declared = {member.name for member in fields(cls)}
        return cls(**{key: str(value or "") for key, value in tool_input.items() if key in declared})

    def where(self) -> str:
        return " ".join(part for part in (self.path, self.glob, self.type) if part) or "."

    def over_python(self, cwd: Path) -> bool:
        """A `.py` path or glob, the Python type, or no filter over a directory holding a package."""
        if ".py" in self.where() or self.type == "py":
            return True
        return not (self.glob or self.type) and _holds_package(cwd / (self.path or "."))


class GrepUse(ToolUse):
    tools = frozenset({"Grep"})

    @staticmethod
    def hint(tool_input: Mapping[str, object], cwd: Path) -> Hint | None:
        grep = GrepInput.decode(tool_input)
        return _search_hint(grep.pattern, grep.where(), cwd) if grep.over_python(cwd) else None


class BashUse(ToolUse):
    tools = frozenset({"Bash"})

    @staticmethod
    def hint(tool_input: Mapping[str, object], cwd: Path) -> Hint | None:
        hints: list[Hint] = []
        for pipeline in _shell_pipelines(str(tool_input.get("command") or "")):
            upstream_python = False
            for raw in pipeline:
                words = _unwrapped(raw)
                program = words[0]
                arguments = _ShellArguments.of(words[1:])
                if program in _SHELL_SEARCHERS | {"git grep"} and arguments.operands:
                    pattern, *paths = arguments.operands
                    python = _searches_python(words[1:], pattern, paths, cwd, git=program == "git grep")
                    if python or (upstream_python and not paths):
                        source = "the repository" if program == "git grep" else "the pipeline's input"
                        hints.append(_search_hint(pattern, " ".join(paths) or source, cwd))
                files = [path for path in arguments.operands if path.endswith(".py")]
                if files and _pages_by_line(words):
                    hints.append(PagedRead(files[0], (), (), cwd))
                elif program in _SHELL_READERS and files:
                    hints.append(_read_hint(files[0]))
                upstream_python = upstream_python or (
                    Path(raw[0]).name in _PIPELINE_READERS
                    and any(word.endswith(".py") for word in raw[1:])
                )
        return functools.reduce(Hint.combined, hints) if hints else None


def _pages_by_line(words: Sequence[str]) -> bool:
    """`sed -n 'a,bp'`: printing a file by line numbers."""
    return words[0] == "sed" and any(_SED_PAGE.fullmatch(word) for word in words[1:])


def _shell_pipelines(command: str) -> list[list[list[str]]]:
    """The pipelines of a shell line, each a list of simple commands, split on operators outside
    quotes, so a `|` inside a quoted grep pattern stays in the pattern. An unparsable line has
    none."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    pipelines: list[list[list[str]]] = [[[]]]
    try:
        for token in lexer:
            if token in _PIPES:
                pipelines[-1].append([])
            elif token in _SHELL_OPERATORS:
                pipelines.append([[]])
            else:
                pipelines[-1][-1].append(token)
    except ValueError:
        return []
    return [[words for words in pipeline if words] for pipeline in pipelines if any(pipeline)]


def _unwrapped(words: Sequence[str]) -> list[str]:
    """A command with `xargs [flags]` and `git [-C dir] grep` unwrapped to the search it runs,
    the program reduced to its name (`git grep` for git's)."""
    rest = [Path(words[0]).name, *words[1:]]
    if rest[0] == "xargs":
        tail = rest[1:]
        for _ in range(len(tail)):
            if not tail[:1] or not tail[0].startswith("-"):
                break
            tail = tail[2:] if tail[0] in ("-I", "-n", "-P", "-d", "-L", "-s") else tail[1:]
        rest = _unwrapped(tail) if tail else rest
    if rest[0] == "git":
        tail = rest[1:]
        for _ in range(len(tail)):
            if tail[:1] not in (["-C"], ["-c"]):
                break
            tail = tail[2:]
        rest = ["git grep", *tail[1:]] if tail[:1] == ["grep"] else rest
    return rest


def _searches_python(
    arguments: Sequence[str], pattern: str, paths: Sequence[str], cwd: Path, *, git: bool
) -> bool:
    """Whether a search runs over Python sources: a `.py` path, include, glob or type; or, with no
    filter narrowing it to other files, a searched directory (a git grep's whole tree) holding a
    package."""
    words = list(arguments)
    filters = [
        word.partition("=")[2] or following
        for word, following in zip(words, [*words[1:], ""])
        if word.partition("=")[0] in _SEARCH_FILTERS or word.startswith("-t") and len(word) > 2
    ]
    named = [word for word in [*paths, *filters] if word != pattern]
    if any(word.endswith(".py") or word in ("py", "-tpy") for word in named):
        return True
    if filters:
        return False
    roots = paths if paths else (["."] if git else [])
    return any(_holds_package(cwd / root) for root in roots)


def _holds_package(directory: Path) -> bool:
    """Whether a directory has an `__init__.py` at or below it, skipping environments and VCS
    metadata; a file or a missing path holds none."""
    if not directory.is_dir():
        return False
    for _root, dirs, files in os.walk(directory):
        if "__init__.py" in files:
            return True
        dirs[:] = [name for name in dirs if not name.startswith(".") and name not in _NOT_SOURCE]
    return False


@dataclass(frozen=True)
class _ShellArguments:
    """A command's operands: its words minus flags and the targets of `>`/`>>` redirects, so
    `cat > new.py <<EOF` writes a file rather than reading one."""

    operands: tuple[str, ...]

    @classmethod
    def of(cls, words: Sequence[str]) -> _ShellArguments:
        operands: list[str] = []
        skip_next = False
        for word in words:
            if skip_next:
                skip_next = False
            elif word in (">", ">>") or word in _VALUE_FLAGS:
                skip_next = True
            elif not word.startswith((">", "-")):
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
    cwd: str = ""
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
    hint = use.hint(event.tool_input, Path(event.cwd or "."))
    seen = memory.seen()
    if hint is None or hint.already_said(seen):
        return ""
    memory.remember(hint.target)
    text = hint.line()
    if "@staleness" not in seen:
        memory.remember("@staleness")
        text += staleness_note()
    return json.dumps(
        {"hookSpecificOutput": {"hookEventName": event.hook_event_name, **hint.decision(text)}}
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
