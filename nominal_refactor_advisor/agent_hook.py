from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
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
from nominal_refactor_advisor.agent_tasks import CLASS_SHAPE, EXISTING_OWNER, FIELD_ACCESSES, FILE_CONTEXT, FIND_SYMBOL, MERGE_GATE, AgentTask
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
Hint = declare_record('Hint', [('target', 'str'), ('tasks', 'tuple[tuple[AgentTask, str], ...]')], namespace={'line': lambda self: f"NRA (static, cached, sub-second) for `{self.target}`: {'; '.join((f'{task.question} `{command}`' for task, command in self.tasks))}.", 'decision': lambda self, text: {'additionalContext': text}, 'already_said': lambda self, seen: self.target in seen, 'combined': lambda self, later: later.overriding(self), 'overriding': lambda self, earlier: earlier})

@dataclass(frozen=True)
class IdentifierSearch(Hint):
    names: tuple[str, ...] = ()
    cwd: Path = Path('.')
    def line(self) -> str:
        bare = [name.rpartition('.')[2] for name in self.names]
        classes = [name for name in bare if name[:1].isupper()]
        members = [name for name in bare if not name[:1].isupper()]
        commands = [f"`nra query symbol {' '.join(bare)} --source` (where, callers, source)"]
        if classes: commands.append(f"`nra query mro {' '.join(classes)}` (MRO, overrides, subclasses)")
        if members:
            commands.append(f"`nra query calls {','.join(members)}` (call sites)")
            commands.append(f'`nra query field {members[0]}` (reads and writes)')
        return f"Refused: text search for Python names {', '.join(self.names)} in {self.target}. Grep sees characters, not the MRO, overrides, inherited callers or receivers. NRA (static, cached, sub-second): {'; '.join(commands)}. Searching a string literal or a comment? Put its quotes in the pattern.\n" + _nra_answer(('query', 'symbol', *sorted(set(bare), key=len, reverse=True)[:2]), self.cwd)
    def decision(self, text: str) -> dict[str, str]: return {'permissionDecision': 'deny', 'permissionDecisionReason': text}
    def already_said(self, seen: frozenset[str]) -> bool: return False
    def combined(self, later: Hint) -> Hint: return self
    def overriding(self, earlier: Hint) -> Hint: return self

PagedRead = declare_record('PagedRead', _bases=(IdentifierSearch,), namespace={'line': lambda self: f"Refused: paging {self.target} with sed. NRA (static, cached, sub-second): `nra query symbol NAME --source` for one declaration's exact source; `nra query file-context {self.target}` for every class, its MRO and peers. To see exact lines before an edit, use the Read tool with offset and limit.\n" + _nra_answer(('query', 'file-context', self.target), self.cwd)})

def _nra_answer(arguments: Sequence[str], cwd: Path) -> str:
    if (executable := (str(nra) if (nra := Path(sys.argv[0]).with_name('nra')).exists() else shutil.which('nra'))) is None: return ''
    try: printed = subprocess.run((executable, *arguments), cwd=cwd, capture_output=True, text=True, timeout=_ANSWER_SECONDS, check=False).stdout
    except subprocess.TimeoutExpired: return f"(`nra {' '.join(arguments)}` took over {_ANSWER_SECONDS}s; run it yourself.)"
    lines = printed.splitlines()
    return f"`nra {' '.join(arguments)}`:\n{'\n'.join(lines[:_ANSWER_LINES])}{(f'\n... {len(lines) - _ANSWER_LINES} more lines' if len(lines) > _ANSWER_LINES else '')}"

def _searched_names(pattern: str) -> tuple[str, ...]:
    text = _REGEX_GROUPING.sub('', _REGEX_SPACE.sub(' ', pattern.replace('\\|', '|').replace('\\.', '.')))
    names: list[str] = []
    for alternative in text.split('|'):
        words = [word for word in alternative.split()]
        name_words = words[1:] if words[:1] and words[0] in _DECLARATION_WORDS else words
        if len((name_words := (name_words[1:] if name_words[:1] == ['def'] else name_words))) != 1 or not _DOTTED_NAME.fullmatch((name := name_words[0])) or keyword.iskeyword(name): return ()
        names.append(name)
    return tuple(names)

ToolUse = declare_member('ToolUse', (ABC,), _annotations={'tools': 'ClassVar[frozenset[str]]'}, hint=staticmethod(abstractmethod(lambda tool_input, cwd: None)), of=staticmethod(lambda tool_name: next((use for use in ToolUse.__subclasses__() if tool_name in use.tools), None)))

def _python_file(value: object) -> str: return text if (text := str(value or '')).endswith('.py') else ''
def _read_hint(path: str) -> Hint: return Hint(path, ((FILE_CONTEXT, FILE_CONTEXT.command.replace('path/to/file.py', path)), (FIND_SYMBOL, FIND_SYMBOL.command), (CLASS_SHAPE, CLASS_SHAPE.command)))

def _search_hint(pattern: str, where: str, cwd: Path) -> Hint:
    if (searched := _searched_names(pattern)): return IdentifierSearch(where, (), searched, cwd)
    names = [word for word in _IDENTIFIER.findall(pattern) if word not in _PATTERN_KEYWORDS]
    name = names[-1].rpartition('.')[2] if names else 'NAME'
    return Hint(f'{pattern} in {where}', ((FIND_SYMBOL, FIND_SYMBOL.command.replace('Class.method', name)), (FIELD_ACCESSES, FIELD_ACCESSES.command.replace('name', name, 1)), (EXISTING_OWNER, EXISTING_OWNER.command)))

ReadUse = declare_member('ReadUse', (ToolUse,), tools=frozenset({'Read'}), hint=staticmethod(lambda tool_input, cwd: _read_hint(path) if (path := _python_file(tool_input.get('file_path'))) else None))
EditUse = declare_member('EditUse', (ToolUse,), tools=frozenset({'Edit', 'Write', 'MultiEdit'}), hint=staticmethod(lambda tool_input, cwd: None if not (path := _python_file(tool_input.get('file_path'))) else Hint(path, ((FILE_CONTEXT, FILE_CONTEXT.command.replace('path/to/file.py', path)), (_CODEMOD, _CODEMOD.command), (MERGE_GATE, MERGE_GATE.command.replace('PATHS', path))))))

@dataclass(frozen=True)
class GrepInput:
    pattern: str = ''
    path: str = ''
    glob: str = ''
    type: str = ''
    @classmethod
    def decode(cls, tool_input: Mapping[str, object]) -> GrepInput:
        declared = {member.name for member in fields(cls)}
        return cls(**{key: str(value or '') for key, value in tool_input.items() if key in declared})
    def where(self) -> str: return ' '.join((part for part in (self.path, self.glob, self.type) if part)) or '.'
    def over_python(self, cwd: Path) -> bool: return True if '.py' in self.where() or self.type == 'py' else not (self.glob or self.type) and _holds_package(cwd / (self.path or '.'))

GrepUse = declare_member('GrepUse', (ToolUse,), tools=frozenset({'Grep'}), hint=staticmethod(lambda tool_input, cwd: _search_hint(grep.pattern, grep.where(), cwd) if (grep := GrepInput.decode(tool_input)).over_python(cwd) else None))

class BashUse(ToolUse):
    tools = frozenset({'Bash'})
    @staticmethod
    def hint(tool_input: Mapping[str, object], cwd: Path) -> Hint | None:
        hints: list[Hint] = []
        for pipeline in _shell_pipelines(str(tool_input.get('command') or '')):
            upstream_python = False
            for raw in pipeline:
                words = _unwrapped(raw)
                program = words[0]
                arguments = _ShellArguments.of(words[1:])
                if program in _SHELL_SEARCHERS | {'git grep'} and arguments.operands:
                    pattern, *paths = arguments.operands
                    if _searches_python(words[1:], pattern, paths, cwd, git=program == 'git grep') or (upstream_python and (not paths)):
                        hints.append(_search_hint(pattern, ' '.join(paths) or ('the repository' if program == 'git grep' else "the pipeline's input"), cwd))
                if (files := [path for path in arguments.operands if path.endswith('.py')]) and (words[0] == 'sed' and any((_SED_PAGE.fullmatch(word) for word in words[1:]))):
                    hints.append(PagedRead(files[0], (), (), cwd))
                elif program in _SHELL_READERS and files: hints.append(_read_hint(files[0]))
                upstream_python = upstream_python or (Path(raw[0]).name in _PIPELINE_READERS and any((word.endswith('.py') for word in raw[1:])))
        return functools.reduce(Hint.combined, hints) if hints else None

def _shell_pipelines(command: str) -> list[list[list[str]]]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    pipelines: list[list[list[str]]] = [[[]]]
    try:
        for token in lexer:
            if token in _PIPES: pipelines[-1].append([])
            elif token in _SHELL_OPERATORS: pipelines.append([[]])
            else: pipelines[-1][-1].append(token)
    except ValueError: return []
    return [[words for words in pipeline if words] for pipeline in pipelines if any(pipeline)]

def _unwrapped(words: Sequence[str]) -> list[str]:
    if (rest := [Path(words[0]).name, *words[1:]])[0] == 'xargs':
        tail = rest[1:]
        for _ in range(len(tail)):
            if not tail[:1] or not tail[0].startswith('-'): break
            tail = tail[2:] if tail[0] in ('-I', '-n', '-P', '-d', '-L', '-s') else tail[1:]
        rest = _unwrapped(tail) if tail else rest
    if rest[0] == 'git':
        tail = rest[1:]
        for _ in range(len(tail)):
            if tail[:1] not in (['-C'], ['-c']): break
            tail = tail[2:]
        rest = ['git grep', *tail[1:]] if tail[:1] == ['grep'] else rest
    return rest

def _searches_python(arguments: Sequence[str], pattern: str, paths: Sequence[str], cwd: Path, *, git: bool) -> bool:
    words = list(arguments)
    filters = [word.partition('=')[2] or following for word, following in zip(words, [*words[1:], '']) if word.partition('=')[0] in _SEARCH_FILTERS or (word.startswith('-t') and len(word) > 2)]
    return True if any((word.endswith('.py') or word in ('py', '-tpy') for word in [word for word in [*paths, *filters] if word != pattern])) else False if filters else any((_holds_package(cwd / root) for root in (paths if paths else ['.'] if git else [])))

def _holds_package(directory: Path) -> bool:
    if not directory.is_dir(): return False
    for _root, dirs, files in os.walk(directory):
        if '__init__.py' in files: return True
        dirs[:] = [name for name in dirs if not name.startswith('.') and name not in _NOT_SOURCE]
    return False

@dataclass(frozen=True)
class _ShellArguments:
    operands: tuple[str, ...]
    @classmethod
    def of(cls, words: Sequence[str]) -> _ShellArguments:
        operands: list[str] = []
        skip_next = False
        for word in words:
            if skip_next: skip_next = False
            elif word in ('>', '>>') or word in _VALUE_FLAGS: skip_next = True
            elif not word.startswith(('>', '-')): operands.append(word)
        return cls(tuple(operands))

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
