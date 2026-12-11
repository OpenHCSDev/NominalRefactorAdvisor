"""Sibling data-file carry analysis for module moves."""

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
from nominal_refactor_advisor.codemod_source_edits import (
    SourceTextSpanReplacement,
    TextFileCarryEnd,
    TextFileChange,
    TextFileEdit,
)
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex


@dataclass(frozen=True)
class _ModuleSiblingData(ABC):
    """What a module reads about where it sits: files beside it through `__file__`, its
    top package's directory, and `__package__` as a value. A move that takes the whole
    module keeps a name following the code only while every read of it keeps its value
    there: a file beside the module is carried along, the top package's directory is
    the same from any module inside it, and `__package__` is unchanged when the resolved
    package bindings agree. Package-value preservation also applies to partial moves;
    carrying files still requires a whole-module move. Other names retain their reason
    for needing input."""

    _LOCATION_NAMES: ClassVar[tuple[str, ...]] = ("__file__", "__package__")

    stays: Mapping[str, str]
    """Each location name whose reads change at the destination, with why."""

    @property
    def following(self) -> frozenset[str]:
        """The module-context names whose meaning this data lets follow the code."""
        return frozenset(name for name in self._LOCATION_NAMES if name not in self.stays)

    @staticmethod
    def package_keeps_value(
        import_graph: SourceModuleImportGraph, source_path: str, destination_path: str
    ) -> bool:
        """Compare Python's package binding under the supplied module identities."""
        source_file = import_graph.source_file_for_path(source_path)
        if source_file is None:
            raise ValueError(f"Source module identity is unavailable for {source_path!r}")
        source_identity = source_file.module_path_identity
        destination_file = import_graph.source_file_for_path(destination_path)
        if destination_file is not None:
            destination_identity = destination_file.module_path_identity
        else:
            destination = Path(destination_path)
            import_root = source_identity.declared_import_root
            if not destination.resolve().is_relative_to(import_root.resolve()):
                return False
            destination_identity = source_identity.from_import_root(destination, import_root)
        return source_identity.package_name == destination_identity.package_name

    @abstractmethod
    def carry(
        self, context: CodemodSelectorContext, operation: RefactorRecipeOperation
    ) -> tuple[TextFileChange, ...]: ...

    def detail(self, name: str) -> str:
        """How a module-context name that stays behind reads in the refusal."""
        if name in self.stays:
            return f"{name} ({self.stays[name]})"
        return name

    @classmethod
    def of(
        cls, context: CodemodSelectorContext, source_path: str, destination_path: str
    ) -> _ModuleSiblingData:
        """Files are carried only when every `__file__` read is `Path(__file__).with_name(NAME)`,
        `Path(__file__).parent / NAME` for a literal NAME, or the top package's directory
        `Path(__file__).resolve().parents[(__package__ or "").count(".")]`; each NAME exists
        beside the source, no other indexed module beside it spells that NAME, none of the
        files under it is a Python source the scan indexes, and nothing of that name stands
        beside the destination yet."""

        source_dir = Path(source_path).parent
        destination_dir = Path(destination_path).parent
        parsed = context.parsed_module_for_source_path(source_path)
        module = parsed.module
        stays: dict[str, str] = {}
        try:
            reads = _SiblingFileReads.reads(parsed)
        except _UnrecognizedFileRead as read:
            reads = ()
            stays["__file__"] = f"it reads `__file__` as {read}, not as a file beside the module"
        located = frozenset(node for read in reads for node in read.package_reads)
        if located and not _TopPackageRead.keeps_value(
            context.module_import_graph, source_path, destination_path
        ):
            stays["__file__"] = stays["__package__"] = (
                "it reads its top package's directory, and the destination is in another top package"
            )
        if not cls.package_keeps_value(
            context.module_import_graph, source_path, destination_path
        ) and any(
            isinstance(node, ast.Name) and node.id == "__package__" and node not in located
            for node in ast.walk(module)
        ):
            stays["__package__"] = "it reads `__package__`, which names another package at the destination"
        names = frozenset(name for read in reads for name in read.sibling_names)
        if not names:
            if not located:
                stays.setdefault("__file__", "it reads `__file__` without naming a file beside the module")
            return _NoSiblingCarry(stays)
        # A neighbour reaches the file only by spelling its name.
        for other_path, other_module in context.module_nodes_by_file_path.items():
            if other_path != source_path and Path(other_path).parent == source_dir:
                if shared := sorted(names & _SiblingFileReads.spelled(other_module)):
                    return _NoSiblingCarry({**stays, "__file__": f"{other_path!r} also names {shared!r}"})
        files: list[tuple[Path, Path]] = []
        for name in sorted(names):
            sibling = source_dir / name
            if not sibling.exists():
                return _NoSiblingCarry({**stays, "__file__": f"{sibling.as_posix()!r} does not exist"})
            if (destination_dir / name).exists():
                return _NoSiblingCarry(
                    {**stays, "__file__": f"{(destination_dir / name).as_posix()!r} already exists"}
                )
            members = (
                sorted(path for path in sibling.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
                if sibling.is_dir()
                else [sibling]
            )
            # A carried file is data beside the module; a Python source the scan indexes is code,
            # and carrying it as text would move a module (a package's own __init__.py) as data.
            if code := next((member for member in members if member.as_posix() in context.sources_by_file_path), None):
                return _NoSiblingCarry(
                    {**stays, "__file__": f"{code.as_posix()!r}, beside it under {name!r}, is Python source"}
                )
            files.extend((member, destination_dir / member.relative_to(source_dir)) for member in members)
        try:
            texts = tuple(
                (source.as_posix(), destination.as_posix(), source.read_text(encoding="utf-8"))
                for source, destination in files
            )
        except UnicodeDecodeError as error:
            return _NoSiblingCarry({**stays, "__file__": f"a file it reads is not UTF-8 text ({error.reason})"})
        return _CarriedSiblingData(stays, texts)


@dataclass(frozen=True)
class _NoSiblingCarry(_ModuleSiblingData):
    """No file beside the module moves with it."""

    def carry(
        self, context: CodemodSelectorContext, operation: RefactorRecipeOperation
    ) -> tuple[TextFileChange, ...]:
        del context, operation
        return ()


@dataclass(frozen=True)
class _CarriedSiblingData(_ModuleSiblingData):
    files: tuple[tuple[str, str, str], ...]

    def carry(
        self, context: CodemodSelectorContext, operation: RefactorRecipeOperation
    ) -> tuple[TextFileChange, ...]:
        """Each file moves, and every data file the indexed code reads that spells
        a moved file's project path follows it."""

        return (
            *(
                change
                for source, destination, text in self.files
                for change in TextFileCarryEnd.carry(
                    operation, source_path=source, destination_path=destination, text=text
                )
            ),
            *_CodeReadDataFiles.path_edits(
                context,
                operation,
                tuple((source, destination) for source, destination, _text in self.files),
            ),
        )


class _LocationRead(ABC):
    """One read of where a module sits through `__file__`."""

    @property
    def sibling_names(self) -> frozenset[str]:
        """The files beside the module this read names."""
        return frozenset()

    @property
    def package_reads(self) -> frozenset[ast.Name]:
        """The `__package__` reads this read accounts for."""
        return frozenset()


@dataclass(frozen=True)
class _SiblingRead(_LocationRead):
    """`Path(__file__).with_name(NAME)` or `Path(__file__).parent / NAME`."""

    name: str

    @property
    def sibling_names(self) -> frozenset[str]:
        return frozenset((self.name,))


@dataclass(frozen=True)
class _TopPackageRead(_LocationRead):
    """`Path(__file__).resolve().parents[(__package__ or "").count(".")]`: the directory of
    the module's top package, the same from every module inside it."""

    package: ast.Name

    @property
    def package_reads(self) -> frozenset[ast.Name]:
        return frozenset((self.package,))

    @staticmethod
    def keeps_value(
        import_graph: SourceModuleImportGraph, source_path: str, destination_path: str
    ) -> bool:
        """Whether the read names the same directory from the destination, whose
        package is where it sits under the import root the source sits under."""
        name = import_graph.module_name_for_file_path(source_path)
        if name is None:
            raise ValueError(f"Source module identity is unavailable for {source_path!r}")
        source = Path(source_path)
        root = source.parents[name.count(".") + (source.name == "__init__.py")]
        destination = Path(destination_path)
        if not destination.is_relative_to(root):
            return False

        def directory(path: Path) -> Path:
            return path.parents[max(len(path.relative_to(root).parent.parts) - 1, 0)]

        return directory(source) == directory(destination)


class _UnrecognizedFileRead(ValueError):
    """A read of `__file__` other than naming a file beside the module."""


class _PathFileReadStep(Family, ABC, root=True, affix="ReadStep"):
    """One recognized `Path(__file__).<attr>` access pattern."""

    @classmethod
    @abstractmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        raise NotImplementedError

    @classmethod
    def decode_step(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        try:
            member = cls.decode(step.attr)
        except LookupError:
            return None
        return member.decode_parent_chain(step, parents)


class _WithNameReadStep(_PathFileReadStep, name="with_name"):
    @classmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        match parents.get(step):
            case ast.Call(
                func=callee,
                args=[ast.Constant(value=str() as sibling_name)],
            ) if callee is step:
                return _SiblingRead(sibling_name)
        return None


class _ParentReadStep(_PathFileReadStep, name="parent"):
    @classmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        match parents.get(step):
            case ast.BinOp(
                left=lhs,
                op=ast.Div(),
                right=ast.Constant(value=str() as sibling_name),
            ) if lhs is step:
                return _SiblingRead(sibling_name)
        return None


class _ResolveReadStep(_PathFileReadStep, name="resolve"):
    @classmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        resolved = parents.get(step)
        if resolved is None:
            return None
        ancestors = parents.get(resolved)
        if ancestors is None:
            return None
        match resolved, ancestors, parents.get(ancestors):
            case (
                ast.Call(args=[], keywords=[]) as resolution,
                ast.Attribute(attr="parents") as directories,
                ast.Subscript(
                    slice=ast.Call(
                        func=ast.Attribute(
                            value=ast.BoolOp(
                                op=ast.Or(),
                                values=[ast.Name(id="__package__") as package, ast.Constant(value="")],
                            ),
                            attr="count",
                        ),
                        args=[ast.Constant(value=".")],
                        keywords=[],
                    )
                ) as indexed,
            ) if resolution.func is step and indexed.value is directories:
                return _TopPackageRead(package)
        return None


class _SiblingFileReads:
    """How a module reads where it sits through `__file__`."""

    @staticmethod
    def reads(parsed: ParsedModule) -> tuple[_LocationRead, ...]:
        parents = parsed.syntax_index.parent_by_node
        return tuple(
            _SiblingFileReads._read(node, parents)
            for node in ast.walk(parsed.module)
            if isinstance(node, ast.Name) and node.id == "__file__"
        )

    @staticmethod
    def spelled(module: ast.Module) -> frozenset[str]:
        """Every string constant the module spells, any one of which may name a file."""
        return frozenset(
            node.value
            for node in ast.walk(module)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )

    @staticmethod
    def _read(node: ast.Name, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead:
        call = parents.get(node)
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "Path"
            and call.args == [node]
            and not call.keywords
        ):
            raise _UnrecognizedFileRead(ast.unparse(call or node))
        step = parents.get(call)
        if isinstance(step, ast.Attribute):
            decoded = _PathFileReadStep.decode_step(step, parents)
            if decoded is not None:
                return decoded
        raise _UnrecognizedFileRead(ast.unparse(step or call))


class _ProjectManifests:
    """The `pyproject.toml` governing each indexed source: the nearest one in
    the source's directory or above it."""

    file_name: ClassVar[str] = "pyproject.toml"

    @classmethod
    def governing(cls, file_paths: Iterable[str]) -> tuple[Path, ...]:
        manifests: set[Path] = set()
        for directory in {Path(file_path).parent for file_path in file_paths}:
            for candidate in (directory, *directory.parents):
                manifest = candidate / cls.file_name
                if manifest.is_file():
                    manifests.add(manifest)
                    break
        return tuple(sorted(manifests))


@dataclass(frozen=True)
class DataFilePathLiterals(ParsedModuleFact):
    """The string constants of one module that spell a data file's path, such as
    `"stack/native/repository-inputs.json"`. A fact of the parse, read from its
    `ModuleNodeIndex`, so an unchanged module is read once per plan."""

    literal: ClassVar[re.Pattern[str]] = re.compile(
        r"(?:[\w.-]+/)+[\w.-]+\.(?:json|toml|ya?ml|cfg|ini|txt)"
    )
    paths: frozenset[str]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> DataFilePathLiterals:
        if not cls.literal.search(parsed_module.source):
            return cls(frozenset())
        return cls(
            frozenset(
                node.value
                for node in parsed_module.fact(ModuleNodeIndex).string_constants
                if isinstance(node.value, str) and cls.literal.fullmatch(node.value)
            )
        )


class _CodeReadDataFiles:
    """Data files the indexed code reads by a literal path under its project root,
    such as `root / "stack/native/repository-inputs.json"`. The program consumes
    them, so a project path spelled inside one is a declaration that must stay
    true; prose and records no code reads keep what they said. Each file is read
    as the plan's state has it, so a later stage's carry edits an earlier stage's
    rewrite, not the file on disk."""

    @classmethod
    def path_edits(
        cls,
        context: CodemodSelectorContext,
        operation: RefactorRecipeOperation,
        moves: tuple[tuple[str, str], ...],
    ) -> tuple[TextFileEdit, ...]:
        snapshot = context.execution_snapshot()
        literals = frozenset().union(
            *(module.fact(DataFilePathLiterals).paths for module in snapshot.parsed_modules)
        )
        edits: list[TextFileEdit] = []
        for manifest in _ProjectManifests.governing(snapshot.sources_by_file_path):
            root = manifest.parent
            renames = tuple(
                (Path(source).relative_to(root).as_posix(), Path(destination).relative_to(root).as_posix())
                for source, destination in moves
                if Path(source).is_relative_to(root) and Path(destination).is_relative_to(root)
            )
            for data in sorted({root / literal for literal in literals}):
                for file_path, text in snapshot.text_file(data).sources(data.as_posix()).items():
                    replacements = tuple(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=match.start(), end_offset=match.end(), replacement_source=new
                        )
                        for old, new in renames
                        for match in re.finditer(rf"(?<![\w./-]){re.escape(old)}(?![\w./-])", text)
                    )
                    if replacements:
                        edits.append(
                            TextFileEdit(
                                operation_type=type(operation),
                                file_path=file_path,
                                source=text,
                                replacements=replacements,
                                rationale=operation.rationale_text(
                                    f"{file_path!r} names a carried file by its project path."
                                ),
                            )
                        )
        return tuple(edits)
