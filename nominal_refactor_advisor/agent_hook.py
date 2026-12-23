from __future__ import annotations
from typing import ClassVar
import argparse
import json
import re
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from importlib import metadata
from pathlib import Path
from nominal_refactor_advisor.agent_tasks import AgentTask
from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
HOOK_COMMAND = 'nra-hook'
SETTINGS = Path.home() / '.claude' / 'settings.json'
TOOL_MATCHER = 'Read|Edit|Write|MultiEdit|Grep|Bash'
_IDENTIFIER = re.compile('[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*)?')
_PATTERN_KEYWORDS = frozenset({'def', 'class', 'import', 'from', 'self', 'cls', 'async', 'return'})
_SHELL_READERS = frozenset({'cat', 'head', 'tail', 'sed', 'less', 'awk', 'nl'})
_SHELL_SEARCHERS = frozenset({'grep', 'rg', 'ag', 'ack'})
_SHELL_OPERATORS = frozenset({'|', '||', '&&', ';', '&', '|&'})
_PIPES = frozenset({'|', '|&'})
_PIPELINE_READERS = frozenset({'cat', 'find', 'fd', 'xargs', 'head', 'tail', 'sed', 'git', 'ls'}) | _SHELL_SEARCHERS
_SEARCH_FILTERS = frozenset({'--include', '-g', '--glob', '-t', '--type'})
_SED_PAGE = re.compile('\\d+(?:,\\d+)?p')
_ANSWER_LINES = 40
_ANSWER_SECONDS = 8
_NOT_SOURCE = frozenset({'node_modules', '__pycache__', 'venv', 'site-packages', 'build', 'dist'})
_VALUE_FLAGS = frozenset({'-t', '--type', '-A', '-B', '-C', '-m', '--max-count', '-g', '--glob', '--include', '--exclude', '--exclude-dir', '-T', '-f'})
_REGEX_SPACE = re.compile('\\\\s[*+]?|\\\\w[*+]|\\.\\*')
_REGEX_GROUPING = re.compile('\\\\b|\\\\[()]|[()^$]')
_DECLARATION_WORDS = frozenset({'def', 'class', 'async'})
_DOTTED_NAME = re.compile('[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*)*')
_CODEMOD = AgentTask('Rename, move, extract or rebase across every site, proved first', 'nra codemod --help')

class ToolUse(ABC):
    tools: ClassVar[frozenset[str]]
    @staticmethod
    @abstractmethod
    def hint(tool_input, cwd): return None
    @staticmethod
    def of(tool_name): return next((use for use in ToolUse.__subclasses__() if tool_name in use.tools), None)

@dataclass(frozen=True)
class SessionMemory:
    path: Path
    @classmethod
    def of(cls, session_id: str) -> SessionMemory:
        safe = re.sub('[^A-Za-z0-9_.-]', '_', session_id or 'no-session')
        memory = cls(default_query_index_cache_dir().parent / 'hook-sessions' / f'{safe}.txt')
        memory.path.parent.mkdir(parents=True, exist_ok=True)
        memory.path.touch()
        return memory
    def seen(self) -> frozenset[str]: return frozenset(self.path.read_text().splitlines())
    def remember(self, key: str) -> None:
        with self.path.open('a') as handle: handle.write(f'{key}\n')

def staleness_note() -> str:
    origin = json.loads(metadata.distribution('nominal-refactor-advisor').read_text('direct_url.json') or '{}')
    if not (installed := origin.get('vcs_info', {}).get('commit_id', '')) or not (revision := origin.get('vcs_info', {}).get('requested_revision', '')): return ''
    listed = subprocess.run(('git', 'ls-remote', origin['url'], revision), capture_output=True, text=True, timeout=5, check=False).stdout.split()
    return '' if (latest := (listed[0] if listed else installed)) == installed else f' Installed NRA {installed[:8]} is behind {revision} {latest[:8]}: newer verbs and gates exist; reinstall to get them.'

@dataclass(frozen=True)
class HookEvent:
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
    if (use := ToolUse.of(event.tool_name)) is None: return ''
    hint = use.hint(event.tool_input, Path(event.cwd or '.'))
    seen = memory.seen()
    if hint is None or hint.already_said(seen): return ''
    memory.remember(hint.target)
    text = hint.line()
    if '@staleness' not in seen:
        memory.remember('@staleness')
        text += staleness_note()
    return json.dumps({'hookSpecificOutput': {'hookEventName': event.hook_event_name, **hint.decision(text)}})

def install(settings: Path, command: str) -> str:
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.touch()
    current = json.loads(settings.read_text() or '{}')
    entries = current.setdefault('hooks', {}).setdefault('PreToolUse', [])
    kept = [entry for entry in entries if not any((str(hook.get('command', '')).split()[:1] and Path(str(hook.get('command', '')).split()[0]).name == HOOK_COMMAND for hook in entry.get('hooks', [])))]
    kept.append({'matcher': TOOL_MATCHER, 'hooks': [{'type': 'command', 'command': command}]})
    current['hooks']['PreToolUse'] = kept
    settings.write_text(json.dumps(current, indent=2) + '\n')
    replaced = len(entries) - (len(kept) - 1)
    return f'registered `{command}` for {TOOL_MATCHER} in {settings}' + (f', replacing {replaced} earlier NRA entry' if replaced else '')

def main(argv: Sequence[str] | None=None) -> int:
    parser = argparse.ArgumentParser(prog=HOOK_COMMAND, description='Put the NRA command in view when an agent reads, greps or edits Python')
    parser.add_argument('action', nargs='?', default='answer', choices=('answer', 'install'), help='answer: read one hook event on stdin (default); install: register in settings')
    parser.add_argument('--settings', type=Path, default=SETTINGS)
    if (args := parser.parse_args(argv)).action == 'install':
        print(install(args.settings, shutil.which(HOOK_COMMAND) or str(Path(sys.argv[0]).absolute())))
        return 0
    if (output := answer((event := HookEvent.decode(json.loads(sys.stdin.read() or '{}'))), SessionMemory.of(event.session_id))): print(output)
    return 0
