from __future__ import annotations
from collections.abc import Callable
from collections.abc import Iterator
from nominal_refactor_advisor.stratum_contract import StratumGraph
import importlib
import inspect
import subprocess
import sys
import tomllib
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.scan_cache import ScanCache
from functools import partial
TABLE = '[tool.nominal-refactor-advisor.family-root]'
BLACK_DEFAULT_LINE_LENGTH = 88

@ScanCache.cached
def _nearest_pyproject_for_parent(parent: Path) -> Path | None:
    resolved = parent.resolve()
    for directory in (resolved, *resolved.parents):
        if (candidate := (directory / 'pyproject.toml')).is_file(): return candidate
    return None

@ScanCache.cached
def _enclosing_repo_root_for_parent(parent: Path) -> Path | None:
    resolved = parent.resolve()
    for directory in (resolved, *resolved.parents):
        if (directory / 'pyproject.toml').is_file() or ((directory / '.git').exists() and (repository := subprocess.run(['git', '-C', str(directory), 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=False)).returncode == 0 and (Path(repository.stdout.rstrip('\n')).resolve() == directory)):
            return directory
    return None

@ScanCache.cached
def _pyproject_table(pyproject: Path) -> dict[str, object]: return tomllib.loads(pyproject.read_text())

@dataclass(frozen=True, kw_only=True)
class ValueCarrier(ABC):
    def member(self, attribute, class_name, value, source): return self._fn_member(self, attribute, class_name, value, source)
    _state: tuple[object, ...] = ()
    _fn_member: object = None
AssignedValue = partial(ValueCarrier, _fn_member=lambda self, attribute, class_name, value, source: ([], [f'{attribute} = {source}']))
def _derivedvalue_member(self, attribute, class_name, value, source): return ([], []) if self._state[0](class_name) == value else ([f'{attribute}={source}'], [])
def DerivedValue(derived: Callable[[str], object]) -> ValueCarrier: return ValueCarrier(_state=(derived,), _fn_member=_derivedvalue_member)

@dataclass(frozen=True)
class ForbiddenImportEdge:
    source_prefix: str
    target_prefix: str
    def applies_to(self, module_name: str) -> bool: return _module_matches_prefix(module_name, self.source_prefix)
    def forbids(self, module_name: str) -> bool: return _module_matches_prefix(module_name, self.target_prefix)
    @classmethod
    def from_table_entry(cls, pyproject: Path, entry: object) -> tuple[ForbiddenImportEdge, ...]:
        match entry:
            case {'from': str(source), 'to': str(target)} if source and target: return (cls(source, target),)
            case {'from': str(source), 'to': list(targets)} if source and targets:
                parsed: list[ForbiddenImportEdge] = []
                for target in targets:
                    if not isinstance(target, str) or not target: raise ValueError(f'{pyproject}: forbidden-imports target must be a non-empty string; got {target!r}')
                    parsed.append(cls(source, target))
                return tuple(parsed)
        raise ValueError(f'{pyproject}: each forbidden-imports entry requires non-empty `from` and `to`; got {entry!r}')

def _module_matches_prefix(module_name: str, prefix: str) -> bool: return module_name == prefix or module_name.startswith(f'{prefix}.')
@dataclass(frozen=True)
class DerivedSpelling:
    family: str
    rule: Callable[[str], object]
    affix: str
    spelling: str
    def of(self, name, affix): return str(self.rule(name.removesuffix(affix)))

@dataclass(frozen=True)
class DeclaredRoot:
    module: str
    name: str
    value: str
    decoder: str
    carrier: ValueCarrier
    line_length: int
    @classmethod
    def declared_for(cls, path: Path) -> DeclaredRoot:
        pyproject = NeedsInput.require_some(cls.nearest_pyproject(path), f'handback: {path}: declare a family root: no pyproject.toml above it to hold {TABLE}', NeededInput.SOURCE_CHANGE)
        match (declared := tomllib.loads(pyproject.read_text())):
            case {'tool': {'nominal-refactor-advisor': {'family-root': dict(table)}}}: return cls.decoded(pyproject, table, cls.line_length_of(declared))
        raise NeedsInput(f'handback: {pyproject}: declare a family root in {TABLE}', NeededInput.SOURCE_CHANGE)
    @staticmethod
    def nearest_pyproject(path: Path) -> Path | None: return _nearest_pyproject_for_parent(path.parent) if ScanCache.active() is not None and path.is_absolute() else next((directory / 'pyproject.toml' for directory in path.resolve().parents if (directory / 'pyproject.toml').is_file()), None)
    @staticmethod
    def project_name(repo_root: Path) -> str:
        if not (pyproject := (repo_root / 'pyproject.toml')).is_file(): return ''
        match tomllib.loads(pyproject.read_text(encoding='utf-8')):
            case {'project': {'name': name}}: return str(name)
        return ''
    @staticmethod
    def enclosing_repo_root(path: Path) -> Path | None: return _enclosing_repo_root_for_parent(path.parent if path.suffix else path)
    @staticmethod
    @cache
    def source_bases(repo_root: Path) -> tuple[Path, ...]:
        trees = [repo_root]
        if (gitmodules := (repo_root / '.gitmodules')).is_file():
            trees.extend((repo_root / value.strip() for key, _, value in (line.partition('=') for line in gitmodules.read_text().splitlines()) if key.strip() == 'path'))
        if (pyproject := (repo_root / 'pyproject.toml')).is_file():
            match tomllib.loads(pyproject.read_text()):
                case {'tool': {'uv': {'sources': dict(sources)}}}: trees.extend((repo_root / source['path'] for source in sources.values() if isinstance(source, dict) and isinstance(source.get('path'), str)))
        return tuple((base for tree in trees for base in (tree, tree / 'src') if base.is_dir()))
    @staticmethod
    def module_file(repo_root: Path, module_name: str) -> Path | None:
        if not (parts := tuple((part for part in module_name.split('.') if part))): return None
        for base in DeclaredRoot.source_bases(repo_root):
            if (pkg_init := base.joinpath(*parts, '__init__.py')).is_file(): return pkg_init
            if (mod_file := base.joinpath(*parts[:-1], f'{parts[-1]}.py')).is_file(): return mod_file
        return None
    @classmethod
    def line_length_for(cls, path: Path) -> int: return BLACK_DEFAULT_LINE_LENGTH if (pyproject := cls.nearest_pyproject(path)) is None else cls.line_length_of(_pyproject_table(pyproject) if ScanCache.active() is not None else tomllib.loads(pyproject.read_text()))
    @classmethod
    def durable_bases_for(cls, path: Path) -> frozenset[str]: return cls.declared_names_for(path, 'durable-bases')
    @classmethod
    def composition_roots_for(cls, path: Path) -> frozenset[str]: return cls.declared_names_for(path, 'composition-roots')
    @classmethod
    def keyword_binders_for(cls, path: Path) -> frozenset[str]: return cls.declared_names_for(path, 'keyword-binders')
    @classmethod
    def public_modules_for(cls, path: Path) -> frozenset[str]: return cls.declared_names_for(path, 'public-modules')
    @classmethod
    def stratum_graph_for(cls, path: Path) -> StratumGraph:
        if (pyproject := cls.nearest_pyproject((lookup_path := (path / '__init__.py' if path.is_dir() else path)))) is None: return StratumGraph.empty()
        table_data = _pyproject_table(pyproject) if ScanCache.active() is not None else tomllib.loads(pyproject.read_text())
        forbidden = cls.forbidden_imports_for(lookup_path)
        match table_data:
            case {'tool': {'nominal-refactor-advisor': {'strata': strata_table}}} if strata_table: return StratumGraph.from_toml_table(pyproject, strata_table, forbidden_imports=forbidden)
        return StratumGraph.empty(forbidden_imports=forbidden)
    @classmethod
    def forbidden_imports_for(cls, path: Path) -> tuple[ForbiddenImportEdge, ...]:
        if (pyproject := cls.nearest_pyproject(path)) is None: return ()
        match (_pyproject_table(pyproject) if ScanCache.active() is not None else tomllib.loads(pyproject.read_text())):
            case {'tool': {'nominal-refactor-advisor': {'forbidden-imports': list(entries)}}}: return tuple((edge for entry in entries for edge in ForbiddenImportEdge.from_table_entry(pyproject, entry)))
        return ()
    @classmethod
    def declared_names_for(cls, path: Path, key: str) -> frozenset[str]:
        if (pyproject := cls.nearest_pyproject(path)) is None: return frozenset()
        match (_pyproject_table(pyproject) if ScanCache.active() is not None else tomllib.loads(pyproject.read_text())):
            case {'tool': {'nominal-refactor-advisor': dict(table)}}:
                if isinstance((names := table.get(key)), list): return frozenset((str(name).replace(':', '.') for name in names))
        return frozenset()
    @classmethod
    def derived_spellings_for(cls, path: Path) -> tuple[DerivedSpelling, ...]: return () if (pyproject := cls.nearest_pyproject(path)) is None else _derived_spellings_of(pyproject)
    @classmethod
    def first_party_for(cls, path: Path) -> frozenset[str]: return frozenset() if (pyproject := cls.nearest_pyproject(path)) is None else _first_party_of(pyproject)
    @staticmethod
    def line_length_of(declared: dict[str, object]) -> int:
        match declared:
            case {'tool': {'ruff': {'line-length': int(length)}}}: return length
            case {'tool': {'black': {'line-length': int(length)}}}: return length
        return BLACK_DEFAULT_LINE_LENGTH
    @classmethod
    def decoded(cls, pyproject: Path, table: dict[str, object], line_length: int) -> DeclaredRoot:
        match table:
            case {'root': str(root), 'value': str(value), 'decoder': str(decoder), **rest} if set(rest) <= {'derived-value'}:
                module, name = cls.reference(pyproject, root)
                if '.' in name: raise ValueError(f'{pyproject}: {TABLE} root {root!r} must be a top-level class')
                cls.require_root(pyproject, root, value, decoder)
                return cls(module, name, value, decoder, cls.carrier_of(pyproject, rest.get('derived-value')), line_length)
        raise ValueError(f'{pyproject}: {TABLE} takes root, value and decoder strings and an optional derived-value; found {sorted(table)}')
    @classmethod
    def carrier_of(cls, pyproject: Path, derived: object) -> ValueCarrier:
        match derived:
            case None: return AssignedValue()
            case str(reference):
                if not callable((found := cls.imported(pyproject, 'derived-value', reference))): raise ValueError(f'{pyproject}: {TABLE} derived-value {reference!r} is not callable')
                return DerivedValue(found)
        raise ValueError(f'{pyproject}: {TABLE} derived-value must be a string')
    @classmethod
    def require_root(cls, pyproject: Path, reference: str, value: str, decoder: str) -> None:
        if not isinstance((root := cls.imported(pyproject, 'root', reference)), type): raise ValueError(f'{pyproject}: {TABLE} root {reference!r} is not a class')
        if not any((value in vars(declaring) or value in inspect.get_annotations(declaring) for declaring in (*root.__mro__, *type(root).__mro__))):
            raise ValueError(f'{pyproject}: {TABLE} value {value!r} is not declared on {reference}')
        if not isinstance(next((vars(declaring)[decoder] for declaring in root.__mro__ if decoder in vars(declaring)), None), classmethod):
            raise ValueError(f'{pyproject}: {TABLE} decoder {decoder!r} is not a classmethod of {reference}')
    @classmethod
    def imported(cls, pyproject: Path, key: str, reference: str) -> object:
        module, qualname = cls.reference(pyproject, reference)
        try:
            found: object = importlib.import_module(module)
            for part in qualname.split('.'): found = getattr(found, part)
        except (ImportError, AttributeError) as missing: raise ValueError(f'{pyproject}: {TABLE} {key} {reference!r} is not importable here: {missing}') from None
        return found
    @staticmethod
    def reference(pyproject: Path, reference: str) -> tuple[str, str]:
        module, separator, qualname = reference.partition(':')
        if not (module and separator and qualname): raise ValueError(f'{pyproject}: {TABLE} expects module:qualname, got {reference!r}')
        return (module, qualname)

@contextmanager
def _repository_importable(pyproject: Path) -> Iterator[None]:
    if not (repo_root := pyproject.parent).is_dir(): raise FileNotFoundError(f'Repository root directory not found: {repo_root}')
    src_root = repo_root / 'src'
    roots = [str(src_root), str(repo_root)] if src_root.is_dir() else [str(repo_root)]
    sys.path[:0] = roots
    try: yield
    finally:
        del sys.path[:len(roots)]
DERIVED_SPELLINGS = 'derived-spellings'

@cache
def _derived_spellings_of(pyproject: Path) -> tuple[DerivedSpelling, ...]:
    match tomllib.loads(pyproject.read_text()):
        case {'tool': {'nominal-refactor-advisor': {'derived-spellings': list(entries)}}}: return tuple((_derived_spelling(pyproject, entry) for entry in entries))
    return ()

def _derived_spelling(pyproject: Path, entry: object) -> DerivedSpelling:
    match entry:
        case {'family': str(family), 'rule': str(rule), 'affix': str(affix), 'spelling': str(spelling)}:
            with _repository_importable(pyproject): found = DeclaredRoot.imported(pyproject, DERIVED_SPELLINGS, rule)
            if not callable(found): raise ValueError(f'{pyproject}: {DERIVED_SPELLINGS} rule {rule!r} is not callable')
            module, name = DeclaredRoot.reference(pyproject, family)
            return DerivedSpelling(f'{module}.{name}', found, affix, spelling)
    raise ValueError(f'{pyproject}: each {DERIVED_SPELLINGS} entry takes family, rule, affix and spelling strings; found {entry!r}')

@cache
def _first_party_of(pyproject: Path) -> frozenset[str]:
    ruff = tomllib.loads(pyproject.read_text()).get('tool', {}).get('ruff', {})
    names = set({**ruff.get('isort', {}), **ruff.get('lint', {}).get('isort', {})}.get('known-first-party', ()))
    for source_dir in ruff.get('src', ['.']):
        if (directory := (pyproject.parent / source_dir)).is_dir():
            for entry in directory.iterdir():
                if not entry.name.startswith('.'):
                    if entry.is_dir() and entry.name.isidentifier(): names.add(entry.name)
                    elif entry.suffix == '.py' and entry.stem.isidentifier(): names.add(entry.stem)
    return frozenset(names)
