from __future__ import annotations
import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import SourceTextSpanReplacement, TextFileCarryEnd, TextFileChange, TextFileEdit
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from functools import partial

@dataclass(frozen=True)
class _ModuleSiblingData(ABC):
    _LOCATION_NAMES: ClassVar[tuple[str, ...]] = ('__file__', '__package__')
    stays: Mapping[str, str]
    _state: tuple[object, ...] = ()
    _fn_carry: object = None
    @property
    def following(self) -> frozenset[str]: return frozenset((name for name in self._LOCATION_NAMES if name not in self.stays))
    @staticmethod
    def package_keeps_value(import_graph: SourceModuleImportGraph, source_path: str, destination_path: str) -> bool:
        if (source_file := import_graph.source_file_for_path(source_path)) is None: raise ValueError(f'Source module identity is unavailable for {source_path!r}')
        source_identity = source_file.module_path_identity
        if (destination_file := import_graph.source_file_for_path(destination_path)) is not None: destination_identity = destination_file.module_path_identity
        else:
            if not (destination := Path(destination_path)).resolve().is_relative_to((import_root := source_identity.declared_import_root).resolve()): return False
            destination_identity = source_identity.from_import_root(destination, import_root)
        return source_identity.package_name == destination_identity.package_name
    def carry(self, context: CodemodSelectorContext, operation: RefactorRecipeOperation) -> tuple[TextFileChange, ...]: return self._fn_carry(self, context, operation)
    def detail(self, name: str) -> str: return f'{name} ({self.stays[name]})' if name in self.stays else name
    @classmethod
    def of(cls, context: CodemodSelectorContext, source_path: str, destination_path: str) -> _ModuleSiblingData:
        source_dir = Path(source_path).parent
        destination_dir = Path(destination_path).parent
        parsed = context.parsed_module_for_source_path(source_path)
        module = parsed.module
        stays: dict[str, str] = {}
        try: reads = sibling_file_reads_reads(parsed)
        except _UnrecognizedFileRead as read:
            reads = ()
            stays['__file__'] = f'it reads `__file__` as {read}, not as a file beside the module'
        if (located := frozenset((node for read in reads for node in read.package_reads))) and (not _TopPackageRead.keeps_value(context.module_import_graph, source_path, destination_path)):
            stays['__file__'] = stays['__package__'] = "it reads its top package's directory, and the destination is in another top package"
        if not cls.package_keeps_value(context.module_import_graph, source_path, destination_path) and any((isinstance(node, ast.Name) and node.id == '__package__' and (node not in located) for node in ast.walk(module))):
            stays['__package__'] = 'it reads `__package__`, which names another package at the destination'
        if not (names := frozenset((name for read in reads for name in read.sibling_names))):
            if not located: stays.setdefault('__file__', 'it reads `__file__` without naming a file beside the module')
            return _NoSiblingCarry(stays)
        for other_path, other_module in context.module_nodes_by_file_path.items():
            if other_path != source_path and Path(other_path).parent == source_dir and (shared := sorted(names & spelled(other_module))):
                return _NoSiblingCarry({**stays, '__file__': f'{other_path!r} also names {shared!r}'})
        files: list[tuple[Path, Path]] = []
        for name in sorted(names):
            if not (sibling := (source_dir / name)).exists(): return _NoSiblingCarry({**stays, '__file__': f'{sibling.as_posix()!r} does not exist'})
            if (destination_dir / name).exists(): return _NoSiblingCarry({**stays, '__file__': f'{(destination_dir / name).as_posix()!r} already exists'})
            members = sorted((path for path in sibling.rglob('*') if path.is_file() and '__pycache__' not in path.parts)) if sibling.is_dir() else [sibling]
            if (code := next((member for member in members if member.as_posix() in context.sources_by_file_path), None)):
                return _NoSiblingCarry({**stays, '__file__': f'{code.as_posix()!r}, beside it under {name!r}, is Python source'})
            files.extend(((member, destination_dir / member.relative_to(source_dir)) for member in members))
        try: texts = tuple(((source.as_posix(), destination.as_posix(), source.read_text(encoding='utf-8')) for source, destination in files))
        except UnicodeDecodeError as error: return _NoSiblingCarry({**stays, '__file__': f'a file it reads is not UTF-8 text ({error.reason})'})
        return _CarriedSiblingData(stays, texts)
_NoSiblingCarry = partial(_ModuleSiblingData, _fn_carry=lambda self, context, operation: ())
def __carriedsiblingdata_carry(self, context, operation): return (*(change for source, destination, text in self._state[0] for change in TextFileCarryEnd.carry(operation, source_path=source, destination_path=destination, text=text)), *path_edits(context, operation, tuple(((source, destination) for source, destination, _text in self._state[0]))))
def _CarriedSiblingData(stays, files: tuple[tuple[str, str, str], ...]) -> _ModuleSiblingData: return _ModuleSiblingData(stays=stays, _state=(files,), _fn_carry=__carriedsiblingdata_carry)
@dataclass(frozen=True, kw_only=True)
class _LocationRead(ABC):
    @property
    def sibling_names(self): return self._fn_sibling_names(self) if self._fn_sibling_names is not None else frozenset()
    _state: tuple[object, ...] = ()
    _fn_sibling_names: object = None
    @property
    def package_reads(self): return frozenset()
def _SiblingRead(name: str) -> _LocationRead: return _LocationRead(_state=(name,), _fn_sibling_names=lambda self: frozenset((self._state[0],)))

@dataclass(frozen=True)
class _TopPackageRead(_LocationRead):
    package: ast.Name
    @property
    def package_reads(self) -> frozenset[ast.Name]: return frozenset((self.package,))
    @staticmethod
    def keeps_value(import_graph: SourceModuleImportGraph, source_path: str, destination_path: str) -> bool:
        if (name := import_graph.module_name_for_file_path(source_path)) is None: raise ValueError(f'Source module identity is unavailable for {source_path!r}')
        source = Path(source_path)
        if not (destination := Path(destination_path)).is_relative_to((root := source.parents[name.count('.') + (source.name == '__init__.py')])): return False
        def directory(path: Path) -> Path: return path.parents[max(len(path.relative_to(root).parent.parts) - 1, 0)]
        return directory(source) == directory(destination)

class _UnrecognizedFileRead(ValueError): pass

class _PathFileReadStep(Family, ABC, root=True, affix='ReadStep'):
    @classmethod
    @abstractmethod
    def decode_parent_chain(cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead | None: raise NotImplementedError
    @classmethod
    def decode_step(cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead | None:
        try: member = cls.decode(step.attr)
        except LookupError: return None
        return member.decode_parent_chain(step, parents)

class _WithNameReadStep(_PathFileReadStep, name='with_name'):
    @classmethod
    def decode_parent_chain(cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead | None:
        match parents.get(step):
            case ast.Call(func=callee, args=[ast.Constant(value=str() as sibling_name)]) if callee is step: return _SiblingRead(sibling_name)
        return None

class _ParentReadStep(_PathFileReadStep, name='parent'):
    @classmethod
    def decode_parent_chain(cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead | None:
        match parents.get(step):
            case ast.BinOp(left=lhs, op=ast.Div(), right=ast.Constant(value=str() as sibling_name)) if lhs is step: return _SiblingRead(sibling_name)
        return None

class _ResolveReadStep(_PathFileReadStep, name='resolve'):
    @classmethod
    def decode_parent_chain(cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead | None:
        if (resolved := parents.get(step)) is None or (ancestors := parents.get(resolved)) is None: return None
        match (resolved, ancestors, parents.get(ancestors)):
            case [ast.Call(args=[], keywords=[]) as resolution, ast.Attribute(attr='parents') as directories, ast.Subscript(slice=ast.Call(func=ast.Attribute(value=ast.BoolOp(op=ast.Or(), values=[ast.Name(id='__package__') as package, ast.Constant(value='')]), attr='count'), args=[ast.Constant(value='.')], keywords=[])) as indexed] if resolution.func is step and indexed.value is directories:
                return _TopPackageRead(package)
        return None

def sibling_file_reads_reads(parsed: ParsedModule) -> tuple[_LocationRead, ...]:
    parents = parsed.syntax_index.parent_by_node
    return tuple((_read(node, parents) for node in ast.walk(parsed.module) if isinstance(node, ast.Name) and node.id == '__file__'))

def spelled(module: ast.Module) -> frozenset[str]: return frozenset((node.value for node in ast.walk(module) if isinstance(node, ast.Constant) and isinstance(node.value, str)))

def _read(node: ast.Name, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead:
    if not (isinstance((call := parents.get(node)), ast.Call) and isinstance(call.func, ast.Name) and (call.func.id == 'Path') and (call.args == [node]) and (not call.keywords)):
        raise _UnrecognizedFileRead(ast.unparse(call or node))
    if isinstance((step := parents.get(call)), ast.Attribute) and (decoded := _PathFileReadStep.decode_step(step, parents)) is not None: return decoded
    raise _UnrecognizedFileRead(ast.unparse(step or call))
project_manifests_file_name: str = 'pyproject.toml'

def project_manifests_governing(file_paths: Iterable[str]) -> tuple[Path, ...]:
    manifests: set[Path] = set()
    for directory in {Path(file_path).parent for file_path in file_paths}:
        for candidate in (directory, *directory.parents):
            if (manifest := (candidate / project_manifests_file_name)).is_file():
                manifests.add(manifest)
                break
    return tuple(sorted(manifests))
@dataclass(frozen=True)
class DataFilePathLiterals(ParsedModuleFact):
    literal: ClassVar[re.Pattern[str]] = re.compile('(?:[\\w.-]+/)+[\\w.-]+\\.(?:json|toml|ya?ml|cfg|ini|txt)')
    paths: frozenset[str]
    @classmethod
    def derive(cls, parsed_module): return cls(frozenset()) if not cls.literal.search(parsed_module.source) else cls(frozenset((node.value for node in parsed_module.fact(ModuleNodeIndex).string_constants if isinstance(node.value, str) and cls.literal.fullmatch(node.value))))

def path_edits(context: CodemodSelectorContext, operation: RefactorRecipeOperation, moves: tuple[tuple[str, str], ...]) -> tuple[TextFileEdit, ...]:
    snapshot = context.execution_snapshot()
    literals = frozenset().union(*(module.fact(DataFilePathLiterals).paths for module in snapshot.parsed_modules))
    edits: list[TextFileEdit] = []
    for manifest in project_manifests_governing(snapshot.sources_by_file_path):
        root = manifest.parent
        renames = tuple(((Path(source).relative_to(root).as_posix(), Path(destination).relative_to(root).as_posix()) for source, destination in moves if Path(source).is_relative_to(root) and Path(destination).is_relative_to(root)))
        for data in sorted({root / literal for literal in literals}):
            edits.extend((TextFileEdit(operation_type=type(operation), file_path=file_path, source=text, replacements=replacements, rationale=operation.rationale_text(f'{file_path!r} names a carried file by its project path.')) for file_path, text in snapshot.text_file(data).sources(data.as_posix()).items() if (replacements := tuple((SourceTextSpanReplacement.from_offsets(start_offset=match.start(), end_offset=match.end(), replacement_source=new) for old, new in renames for match in re.finditer(f'(?<![\\w./-]){re.escape(old)}(?![\\w./-])', text))))))
    return tuple(edits)
