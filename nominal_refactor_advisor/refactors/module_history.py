"""Replay recorded provider-module moves onto callers without loading either app."""

from __future__ import annotations

from nominal_refactor_advisor.codemod_composed_imports import ModuleTree

import ast
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from pathlib import Path, PurePosixPath
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet, SourceModule
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.public_exports import (
    CompactPublicNameExposure,
    module_public_export_contract,
)
from nominal_refactor_advisor.audit.repository import Repository
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    ClassNamedDiscriminatorMixin,
    CodemodPayloadRecord,
    DiscriminatedPayloadRecord,
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, TextFileChange
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.module_move import (
    _ModuleIdentityStrings,
    entry_point_group_spans,
)
from nominal_refactor_advisor.refactors.module_move_redirects import (
    FilesReachingModule,
    ModuleNameRedirect,
    WholeModuleNameRedirect,
)
from nominal_refactor_advisor.refactors.module_move_sibling_data import (
    project_manifests_governing,
)
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME


@dataclass(frozen=True)
class _GitPythonRevision:
    """Python package identities and source at one immutable Git revision."""

    repository: Repository
    revision: str

    @cached_property
    def paths(self) -> frozenset[str]:
        return self.repository.python_paths(self.revision, ".")

    @cached_property
    def root(self) -> Path:
        return Repository.virtual_source_root(self.repository.path, self.revision)

    @cache
    def module_path_for_import_name(self, import_name: str) -> str | None:
        suffix = import_name.replace(".", "/")
        module_tail = f"{suffix}.py"
        package_tail = f"{suffix}/{PACKAGE_INIT_FILE_NAME}"
        matches = tuple(
            relative
            for relative in self.paths
            if (
                relative in (module_tail, package_tail)
                or relative.endswith(f"/{module_tail}")
                or relative.endswith(f"/{package_tail}")
            )
            and self.identity(relative).import_name == import_name
        )
        return matches[0] if len(matches) == 1 else None

    @cache
    def identity(self, relative: str) -> PythonModulePathIdentity:
        directory = PurePosixPath(relative).parent
        while str(directory / PACKAGE_INIT_FILE_NAME) in self.paths:
            directory = directory.parent
        return PythonModulePathIdentity.from_import_root(
            self.root / relative, self.root / directory
        )

    def module(self, relative: str) -> ParsedModule:
        return SourceModule.from_path_identity(
            self.identity(relative), self.repository.source(self.revision, relative)
        ).parse()


_NAMESPACE_DEPENDENT_NAMES: frozenset[str] = frozenset({
    "__name__",
    "__package__",
    "__file__",
    "__spec__",
    "__path__",
})


def _synthesizes_dynamic_exports(module: ParsedModule, explicit_names: frozenset[str]) -> bool:
    """True when a module synthesizes public exports dynamically at module scope."""
    if "__getattr__" in explicit_names:
        return True
    if module_public_export_contract(module).exposure_for("_") is CompactPublicNameExposure.UNRESOLVED:
        return True
    return module.fact(ModuleNodeIndex).module_scope_loads("globals") > 0


def _has_namespace_dependent_exports(before: ParsedModule, after: ParsedModule) -> bool:
    """True when moving the module can change what dynamic exports it synthesizes."""
    index = before.fact(ModuleNodeIndex)
    if any(index.names(name) for name in _NAMESPACE_DEPENDENT_NAMES):
        return True
    package_changed = before.module_name.rpartition(".")[0] != after.module_name.rpartition(".")[0]
    if package_changed and any(statement.level > 0 for statement in index.import_froms()):
        return True
    return False


@dataclass(frozen=True)
class _MovedProviderBindings(Mapping[str, str]):
    """An actual required binding must still exist at its recorded destination."""

    source_names: frozenset[str]
    destination_names: frozenset[str]
    destination: str
    preserves_dynamic_exports: bool = False

    def __iter__(self) -> Iterator[str]:
        return iter(self.source_names)

    def __len__(self) -> int:
        return len(self.source_names)

    def _admits_dynamic_name(self, name: str) -> bool:
        if not self.preserves_dynamic_exports:
            return False
        return name.isidentifier() and not name.startswith("_")

    def __getitem__(self, name: str) -> str:
        if name in self.source_names:
            if name not in self.destination_names:
                raise ValueError(f"Recorded move loses provider bindings: {name}")
            return self.destination
        if self._admits_dynamic_name(name):
            return self.destination
        raise KeyError(name)


@dataclass(frozen=True)
class _HistoryImportBoundary(ModuleNameRedirect):
    """An existing caller keeps its import at the same execution boundary."""

    @staticmethod
    def _sorted_block_import_ids(
        source: str, file_path: str, parsed: ParsedModule
    ) -> frozenset[tuple[int, int]]:
        return frozenset()

    def requires_original_binding(self, name: str) -> bool:
        """Selected declaration imports alone belong to this redirect."""
        return name in self.destinations

    def has_original_binding(
        self, name: str, source_names: frozenset[str], context: CodemodSelectorContext,
    ) -> bool:
        """Resolve an explicit, recorded, or indexed package-child binding."""
        if name in source_names:
            return True
        if name in self.destinations:
            return True
        original = context.parsed_module_for_source_path(self.source_path)
        if Path(original.file_path).name != PACKAGE_INIT_FILE_NAME:
            return False
        graph = context.module_import_graph
        source_name = self.source_module_name(graph)
        return graph.unique_source_file_for_module_name(f"{source_name}.{name}") is not None

    def _validate_consumer_edits(
        self, context: CodemodSelectorContext, *, excluded_paths: frozenset[str]
    ) -> None:
        super()._validate_consumer_edits(context, excluded_paths=excluded_paths)
        import_graph = context.module_import_graph
        source_name = self.source_module_name(import_graph)
        original = context.parsed_module_for_source_path(self.source_path)
        source_names = ModuleSymbolTable(
            file_path=original.file_path, source=original.source, module=original.module
        ).explicit_names
        for source, parsed in FilesReachingModule(context, source_name):
            if source.file_path in excluded_paths:
                continue
            for statement in parsed.fact(ModuleNodeIndex).import_froms():
                if source.module_path_identity.resolve_import_from_module(
                    imported_module=statement.module, level=statement.level
                ) != source_name:
                    continue
                for alias in statement.names:
                    if alias.name == "*":
                        raise ValueError("Historical star imports need an explicit import-order proof")
                    if not self.requires_original_binding(alias.name):
                        continue
                    if not self.has_original_binding(alias.name, source_names, context):
                        raise ValueError(
                            f"Historical import {source_name}.{alias.name} has no recorded provider binding"
                        )


@dataclass(frozen=True)
class _HistoryModuleRedirect(_HistoryImportBoundary, WholeModuleNameRedirect):
    """A recorded whole-module move retains its original execution boundary."""

    def requires_original_binding(self, name: str) -> bool:
        """Every imported name changes owner in a whole-module move."""
        return True


class _CallerManifestScope:
    """Only manifests governing physical caller sources belong to this replay."""

    caller_root: str

    def caller_modules(self, context: CodemodSelectorContext) -> tuple[ParsedModule, ...]:
        return tuple(module for module in context.execution_snapshot().parsed_modules
                     if Path(module.file_path).is_relative_to(Path(self.caller_root)))

    def project_manifests(self, context: CodemodSelectorContext) -> tuple[Path, ...]:
        return tuple(path for path in project_manifests_governing(
            module.file_path for module in self.caller_modules(context)
        ) if path.is_relative_to(Path(self.caller_root)))


@dataclass(frozen=True, kw_only=True)
class _EntryPointGroupStrings(_CallerManifestScope, _ModuleIdentityStrings):
    caller_root: str

    def manifest_string_spans(self, source: str) -> tuple[tuple[int, int], ...]:
        spans = tuple(entry_point_group_spans(source))
        groups = tomllib.loads(source).get("project", {}).get("entry-points", {})
        if self.source_module_name in groups and not any(
            source[start:end] == self.source_module_name for start, end in spans
        ):
            raise ValueError("Entry-point group spelling needs an explicit TOML key proof")
        return tuple((start, end) for start, end in spans
                     if source[start:end] == self.source_module_name)


@dataclass(frozen=True)
class _DeclaredEntryPointGroup:
    provider: str
    value: str
    shape: tuple[str, ...]

    @classmethod
    def collect(cls, module: ParsedModule) -> tuple[_DeclaredEntryPointGroup, ...]:
        declarations = []
        for node in module.module.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for statement in node.body:
                match statement:
                    case ast.AnnAssign(target=ast.Name(id="entry_point_group"), value=ast.Constant(value=str(value))):
                        annotation = ast.dump(statement.annotation)
                    case ast.Assign(targets=[ast.Name(id="entry_point_group")], value=ast.Constant(value=str(value))):
                        annotation = ""
                    case _:
                        continue
                declarations.append(cls(node.name, value, (
                    annotation,
                    *(ast.dump(part) for part in (*node.bases, *node.keywords,
                        *node.decorator_list, *(part for part in node.body if part is not statement))),
                )))
        return tuple(declarations)


@dataclass(frozen=True)
class _RecordedImportCutover(ABC):
    before: ParsedModule

    @property
    @abstractmethod
    def provider_modules(self) -> tuple[ParsedModule, ...]: ...

    @property
    @abstractmethod
    def destination_module_names(self) -> frozenset[str]: ...

    @property
    @abstractmethod
    def redirect(self) -> ModuleNameRedirect: ...

    def consumer_edits(
        self, context: CodemodSourceSnapshot, providers: frozenset[str]
    ) -> tuple[NominalSourceEdit, ...]:
        return self.redirect.consumer_edits(context, excluded_paths=providers)

    def entry_point_groups(self, caller_root: str) -> tuple[_EntryPointGroupStrings, ...]:
        return ()


@dataclass(frozen=True)
class _RecordedModuleMove(_RecordedImportCutover):
    after: ParsedModule

    @property
    def provider_modules(self) -> tuple[ParsedModule, ...]:
        return self.before, self.after

    @property
    def destination_module_names(self) -> frozenset[str]:
        return frozenset((self.after.module_name,))

    @staticmethod
    def bindings(module: ParsedModule) -> frozenset[str]:
        table = ModuleSymbolTable(
            file_path=module.file_path, source=module.source, module=module.module
        )
        return table.explicit_names

    @cached_property
    def redirect(self) -> _HistoryModuleRedirect:
        names = self.bindings(self.before)
        preserves_dynamic = (
            self.before.source == self.after.source
            and _synthesizes_dynamic_exports(self.before, names)
            and not _has_namespace_dependent_exports(self.before, self.after)
        )
        return _HistoryModuleRedirect(
            source_path=self.before.file_path,
            destinations=_MovedProviderBindings(
                names,
                self.bindings(self.after),
                self.after.file_path,
                preserves_dynamic_exports=preserves_dynamic,
            ),
            reader_path=self.after.file_path,
            reader_bindings=names,
            home=self.after.module_name,
        )


    def entry_point_groups(self, caller_root: str) -> tuple[_EntryPointGroupStrings, ...]:
        targets = {group.provider: group for group in _DeclaredEntryPointGroup.collect(self.after)}
        groups = {}
        for original in _DeclaredEntryPointGroup.collect(self.before):
            target = targets.get(original.provider)
            if original.value != self.before.module_name:
                continue
            if target is None or target.value != self.after.module_name or target.shape != original.shape:
                raise ValueError(f"Entry-point provider {original.provider!r} changed beyond its group identity")
            groups[original.value] = _EntryPointGroupStrings(
                source_path=self.before.file_path, source_module_name=original.value,
                owners={}, successor_path=self.after.file_path, caller_root=caller_root,
            )
        return tuple(groups.values())


@dataclass(frozen=True, kw_only=True)
class RecordedModuleImportsOperation(_CallerManifestScope, RepositorySourceReprovedOperation):
    """Rewrite callers through recorded modules, never editing historical providers.

    Records declare the intended import cutover. Binding availability and caller
    rewrites are checked here; arbitrary provider execution equivalence is not.
    """

    caller_root: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        caller = Path(self.caller_root).resolve()
        if not caller.is_dir():
            raise ValueError(f"Caller root is not a directory: {caller}")
        object.__setattr__(self, "caller_root", str(caller))

    @abstractmethod
    def recorded_moves(
        self, callers: tuple[ParsedModule, ...], metadata: tuple[str, ...] = ()
    ) -> tuple[_RecordedImportCutover, ...]:
        """The immutable provider pairs declared by this operation."""
        raise NotImplementedError

    def validate_moves(self, moves: tuple[_RecordedImportCutover, ...]) -> None:
        old_names = frozenset(move.before.module_name for move in moves)
        new_names = frozenset(name for move in moves for name in move.destination_module_names)
        if old_names & new_names:
            raise ValueError("Recorded module moves overlap old and new namespaces")
        if len(old_names) != len(moves) or len(new_names) != len(moves):
            raise ValueError("Recorded module moves have ambiguous package identities")

    def replay_proof(self, context: CodemodSelectorContext) -> tuple[tuple[_RecordedImportCutover, ...], CodemodSourceSnapshot, frozenset[str]]:
        def derive():
            snapshot = context.execution_snapshot()
            callers = self.caller_modules(context)
            metadata = tuple(snapshot.text_file(path).required_text(path)
                             for path in self.project_manifests(context))
            moves = self.recorded_moves(callers, metadata)
            self.validate_moves(moves)
            provider_modules = tuple(module for move in moves for module in move.provider_modules)
            proof = CodemodSourceSnapshot.from_modules(
                ParsedModuleSet((*callers, *provider_modules))
            ).with_text_files(snapshot.text_files)
            return moves, proof, frozenset(module.file_path for module in provider_modules)
        return context.retained_operation_derivation((self, type(self).replay_proof), derive)

    def source_edits_from_snapshot(
        self, context: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        moves, proof, providers = self.replay_proof(context)
        return tuple(edit for move in moves for edit in move.consumer_edits(proof, providers))

    def text_file_changes(self, context: CodemodSelectorContext) -> tuple[TextFileChange, ...]:
        moves, proof, _providers = self.replay_proof(context)
        return self.required_reproof(lambda: tuple(
            edit for move in moves
            for group in move.entry_point_groups(self.caller_root)
            for edit in group.manifest_edits(proof, self)
        ))


@dataclass(frozen=True, kw_only=True)
class ReplayGitModuleImportsOperation(RecordedModuleImportsOperation):
    """Repair caller imports from Git-recorded moves; provider sources are read-only.

    References resolve to immutable commits at construction, so applying a saved
    plan cannot silently follow a branch that changed after planning. Package
    identities come from the recorded package files, not the current checkout.
    """

    provider_repository: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    source_revision: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    target_revision: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        super().__post_init__()
        repository = Repository(Path(self.provider_repository).resolve())
        object.__setattr__(self, "provider_repository", str(repository.path))
        object.__setattr__(self, "source_revision", repository.revision(self.source_revision))
        object.__setattr__(self, "target_revision", repository.revision(self.target_revision))

    def recorded_moves(self, callers: tuple[ParsedModule, ...], metadata: tuple[str, ...] = ()) -> tuple[_RecordedModuleMove, ...]:
        repository = Repository(Path(self.provider_repository))
        before = _GitPythonRevision(repository, self.source_revision)
        after = _GitPythonRevision(repository, self.target_revision)
        caller_sources = (*metadata, *(module.source for module in callers))
        moves = tuple(
            _RecordedModuleMove(before.module(old), after.module(new))
            for change in repository.changes(self.source_revision, self.target_revision)
            for old, new in change.moved()
            if repository.python(old) and repository.python(new)
            and before.identity(old).import_name != after.identity(new).import_name
            and any(
                before.identity(old).import_name.rpartition(".")[2] in source
                for source in caller_sources
            )
        )
        return moves


@dataclass(frozen=True)
class GitModuleSource(CodemodPayloadRecord):
    """A tracked module at one immutable commit, including its package identity."""

    repository: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    revision: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    path: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        repository = Repository(Path(self.repository).resolve())
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or not repository.python(self.path):
            raise ValueError(f"Expected a repository-relative Python module: {self.path!r}")
        revision = repository.revision(self.revision)
        if str(path) not in repository.python_paths(revision, "."):
            raise ValueError(f"Git revision {revision} does not track module {self.path!r}")
        object.__setattr__(self, "repository", str(repository.path))
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "path", str(path))

    @sheddable_lru_cache(maxsize=128)
    def parsed_module(self) -> ParsedModule:
        return _GitPythonRevision(Repository(Path(self.repository)), self.revision).module(self.path)

    @sheddable_lru_cache(maxsize=128)
    def binding_table(self) -> ModuleSymbolTable:
        return ModuleSymbolTable.from_parsed_module(self.parsed_module())

    def import_root_relative(self) -> Path:
        """The import root within a materialized copy of this Git tree."""

        revision = _GitPythonRevision(Repository(Path(self.repository)), self.revision)
        return revision.identity(self.path).declared_import_root.relative_to(revision.root)


@dataclass(frozen=True)
class RecordedGitModuleMove(CodemodPayloadRecord):
    """An explicitly declared cutover; repositories need not share Git history."""

    before: GitModuleSource = codemod_payload_field(PayloadRecordValueCodec(GitModuleSource))
    after: GitModuleSource = codemod_payload_field(PayloadRecordValueCodec(GitModuleSource))

    def recorded_move(self) -> _RecordedModuleMove:
        return _RecordedModuleMove(self.before.parsed_module(), self.after.parsed_module())


@dataclass(frozen=True, kw_only=True)
class ReconcileGitModuleImportsOperation(RecordedModuleImportsOperation):
    """Repair later callers of explicit historical module cutovers.

    This supports deletion in one repository and addition in another, including
    callers inside the original provider tree. The records name intended moves;
    matching names alone never discovers or authorizes a cutover.
    """

    moves: tuple[RecordedGitModuleMove, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(RecordedGitModuleMove)
    )

    def recorded_moves(
        self, callers: tuple[ParsedModule, ...], metadata: tuple[str, ...] = ()
    ) -> tuple[_RecordedModuleMove, ...]:
        if not self.moves:
            raise ValueError("Import reconciliation requires an explicit recorded module move")
        return tuple(move.recorded_move() for move in self.moves)


@dataclass(frozen=True)
class GitModuleBindingSource(
    ClassNamedDiscriminatorMixin,
    DiscriminatedPayloadRecord,
    metaclass=AutoRegisterMeta,
):
    """An immutable module and the named binding whose source is checked."""

    __registry__: ClassVar[dict[str, type[GitModuleBindingSource]]] = {}
    registry_key_suffix: ClassVar[str] = "Source"
    discriminator_field_name: ClassVar[str] = "binding"
    discriminator_label: ClassVar[str] = "Git module binding"

    module: GitModuleSource = codemod_payload_field(PayloadRecordValueCodec(GitModuleSource))
    name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        table = self.module.binding_table()
        if self.name not in table.declared_names:
            raise ValueError(f"Recorded declaration {self.name!r} is not owned by {self.module.path!r}")
        self.require_bindings(table.binding_statements(self.name))

    @abstractmethod
    def require_bindings(self, bindings: tuple[ast.stmt, ...]) -> None: ...


@dataclass(frozen=True)
class GitDeclarationSource(GitModuleBindingSource):
    """One declaration owned by an immutable Git module, not an imported alias."""

    def require_bindings(self, bindings: tuple[ast.stmt, ...]) -> None:
        if len(bindings) != 1:
            raise ValueError(f"Recorded declaration {self.module.path}:{self.name} is ambiguous")


@dataclass(frozen=True)
class GitClassDecorationBindingSource(GitModuleBindingSource):
    """A class definition followed by explicit unary self-decoration bindings.

    This records the source chain, not decorator semantics. A generated-binding
    endpoint must still observe its pinned generator and final class identity.
    """

    def require_bindings(self, bindings: tuple[ast.stmt, ...]) -> None:
        match bindings:
            case (ast.ClassDef(name=declared_name), *decorations) if declared_name == self.name and decorations:
                for statement in decorations:
                    match statement:
                        case ast.Assign(
                            targets=[ast.Name(id=target)],
                            value=ast.Call(args=[ast.Name(id=source)], keywords=[]),
                        ) if target == source == self.name:
                            continue
                        case _:
                            raise ValueError(
                                f"Recorded class binding {self.name!r} is not a unary self-decoration chain"
                            )
            case _:
                raise ValueError(
                    f"Recorded class binding {self.name!r} needs one class definition and explicit self-decoration"
                )


@dataclass(frozen=True)
class RecordedGitDeclarationMove(CodemodPayloadRecord):
    """An explicit same-name declaration cutover between recorded providers."""

    before: GitDeclarationSource = codemod_payload_field(PayloadRecordValueCodec(GitDeclarationSource))
    after: GitDeclarationSource = codemod_payload_field(PayloadRecordValueCodec(GitDeclarationSource))

    def __post_init__(self) -> None:
        if self.before.name != self.after.name:
            raise ValueError("Recorded import cutovers require the same declaration name")


@dataclass(frozen=True)
class RecordedGitBindingCutover:
    """One already-proved named binding cutover, shared by history witnesses."""

    before: GitModuleSource
    after: GitModuleSource
    name: str


@dataclass(frozen=True)
class _RecordedBindingCutover(_RecordedImportCutover):
    declarations: tuple[RecordedGitBindingCutover, ...]

    @cached_property
    def provider_modules(self) -> tuple[ParsedModule, ...]:
        return (self.before, *(move.after.parsed_module() for move in self.declarations))

    @property
    def destination_module_names(self) -> frozenset[str]:
        return frozenset(module.module_name for module in self.provider_modules[1:])

    @cached_property
    def redirect(self) -> _HistoryImportBoundary:
        return _HistoryImportBoundary(
            source_path=self.before.file_path,
            destinations={
                move.name: module.file_path
                for move, module in zip(self.declarations, self.provider_modules[1:], strict=True)
            },
        )


@dataclass(frozen=True, kw_only=True)
class RecordedBindingImportsOperation(RecordedModuleImportsOperation):
    """Shared selective import surgery after each witness proves its bindings."""

    @abstractmethod
    def binding_cutovers(self) -> tuple[RecordedGitBindingCutover, ...]:
        raise NotImplementedError

    def recorded_moves(
        self, callers: tuple[ParsedModule, ...], metadata: tuple[str, ...] = ()
    ) -> tuple[_RecordedBindingCutover, ...]:
        moves = self.binding_cutovers()
        if not moves:
            raise ValueError("Binding reconciliation requires explicit recorded cutovers")
        grouped: dict[GitModuleSource, list[RecordedGitBindingCutover]] = {}
        selected: set[tuple[GitModuleSource, str]] = set()
        for move in moves:
            key = (move.before, move.name)
            if key in selected:
                raise ValueError(f"Recorded binding {move.name!r} has multiple cutovers")
            selected.add(key)
            grouped.setdefault(move.before, []).append(move)
        return tuple(
            _RecordedBindingCutover(before.parsed_module(), tuple(declarations))
            for before, declarations in grouped.items()
        )

    def validate_moves(self, moves: tuple[_RecordedImportCutover, ...]) -> None:
        old_names = frozenset(move.before.module_name for move in moves)
        if len(old_names) != len(moves):
            raise ValueError("Recorded declaration sources have ambiguous package identities")
        destinations: dict[str, tuple[str, str]] = {}
        for move in moves:
            for module in move.provider_modules[1:]:
                if module.module_name in old_names:
                    raise ValueError("Recorded declaration cutovers overlap old and new namespaces")
                identity = (module.file_path, module.source)
                previous = destinations.setdefault(module.module_name, identity)
                if previous != identity:
                    raise ValueError("Recorded declaration destinations have ambiguous package identities or revisions")


@dataclass(frozen=True, kw_only=True)
class _DirectGitBindingImportsOperation(RecordedBindingImportsOperation):
    """Shared binding_cutovers projection for direct Git binding move records."""

    moves: tuple[RecordedGitDeclarationMove | RecordedGitReexportMove, ...]

    def binding_cutovers(self) -> tuple[RecordedGitBindingCutover, ...]:
        return tuple(
            RecordedGitBindingCutover(move.before.module, move.after.module, move.before.name)
            for move in self.moves
        )


def discover_historical_declaration_moves(
    snapshot: CodemodSourceSnapshot,
    *,
    repository: Path,
    before_revision: str,
    after_revision: str = "HEAD",
) -> tuple[RecordedGitDeclarationMove, ...]:
    """Inventory imported names missing from their current provider module, confirm
    they were declared at `before_revision`, and emit unambiguous 1-to-1 moves to
    their current declaring module in `after_revision`."""

    repo_root = repository.resolve()
    repo = Repository(repo_root)
    before_tree = _GitPythonRevision(repo, before_revision)
    after_tree = _GitPythonRevision(repo, after_revision)
    current_tree = ModuleTree(snapshot.parsed_modules)

    unresolved_pairs: set[tuple[str, str]] = set()
    for parsed in snapshot.parsed_modules:
        for item in current_tree.unresolved(parsed):
            unresolved_pairs.add((item.module, item.name))
    if not unresolved_pairs:
        return ()

    current_owners: dict[str, list[str]] = {}
    for parsed in snapshot.parsed_modules:
        module_path = parsed.path.resolve()
        try:
            rel_path = module_path.relative_to(repo_root).as_posix()
        except ValueError:
            continue
        if after_tree.module_path_for_import_name(parsed.module_name) != rel_path:
            continue
        for declared_name in ModuleSymbolTable.from_parsed_module(parsed).declared_names:
            current_owners.setdefault(declared_name, []).append(rel_path)

    discovered: list[RecordedGitDeclarationMove] = []
    for old_module_name, name in sorted(unresolved_pairs):
        owners = current_owners.get(name, ())
        if len(owners) != 1:
            continue
        before_path = before_tree.module_path_for_import_name(old_module_name)
        if before_path is None or before_path == owners[0]:
            continue
        before_module = GitModuleSource(
            repository=str(repo_root),
            revision=before_revision,
            path=before_path,
        )
        if name not in before_module.binding_table().declared_names:
            continue
        after_module = GitModuleSource(
            repository=str(repo_root),
            revision=after_revision,
            path=owners[0],
        )
        if name not in after_module.binding_table().declared_names:
            continue
        discovered.append(
            RecordedGitDeclarationMove(
                before=GitDeclarationSource(module=before_module, name=name),
                after=GitDeclarationSource(module=after_module, name=name),
            )
        )
    return tuple(discovered)


@dataclass(frozen=True, kw_only=True)
class ReconcileGitDeclarationImportsOperation(_DirectGitBindingImportsOperation):
    """Reconcile source declarations; generated or imported names remain invalid."""

    moves: tuple[RecordedGitDeclarationMove, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(RecordedGitDeclarationMove)
    )

    @classmethod
    def from_unresolved_imports(
        cls,
        snapshot: CodemodSourceSnapshot,
        *,
        caller_root: str,
        repository: Path,
        before_revision: str,
        after_revision: str = "HEAD",
    ) -> ReconcileGitDeclarationImportsOperation:
        return cls(
            caller_root=caller_root,
            moves=discover_historical_declaration_moves(
                snapshot,
                repository=repository,
                before_revision=before_revision,
                after_revision=after_revision,
            )
        )


def _reexport_import_step(
    module: GitModuleSource,
    name: str,
    revision: _GitPythonRevision,
) -> tuple[GitModuleSource, str]:
    table = module.binding_table()
    if table.binding_statements(name):
        raise ValueError(f"Recorded re-export {module.path}:{name} has non-import bindings")
    parsed = module.parsed_module()
    body_ids = frozenset(id(stmt) for stmt in parsed.module.body)
    matches = tuple(
        (statement, alias.name)
        for statement in parsed.fact(ModuleNodeIndex).import_froms()
        if id(statement) in body_ids
        for alias in statement.names
        if alias.name != "*" and (alias.asname or alias.name) == name
    )
    if len(matches) != 1:
        raise ValueError(f"Recorded re-export {module.path}:{name} needs one explicit top-level from-import")
    statement, imported_name = matches[0]
    target_module_name = parsed.module_path_identity.resolve_import_from_module(
        imported_module=statement.module,
        level=statement.level,
    )
    if target_module_name is None:
        raise ValueError(f"Recorded re-export {module.path}:{name} has an unresolved relative import")
    target_path = revision.module_path_for_import_name(target_module_name)
    if target_path is None:
        raise ValueError(
            f"Recorded re-export target {target_module_name!r} is not uniquely tracked in {module.revision}"
        )
    return (
        GitModuleSource(repository=module.repository, revision=module.revision, path=target_path),
        imported_name,
    )


@dataclass(frozen=True)
class GitReexportSource(CodemodPayloadRecord):
    """An immutable re-export binding proved by following its from-import chain to a declaration."""

    module: GitModuleSource = codemod_payload_field(PayloadRecordValueCodec(GitModuleSource))
    name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        if self.name in self.module.binding_table().declared_names:
            raise ValueError(
                f"Recorded re-export {self.name!r} is declared directly by {self.module.path!r}; "
                "use GitDeclarationSource"
            )
        _ = self.resolved_declaration

    @cached_property
    def resolved_declaration(self) -> GitDeclarationSource:
        revision = _GitPythonRevision(Repository(Path(self.module.repository)), self.module.revision)
        visited: set[tuple[str, str]] = set()
        current_module = self.module
        current_name = self.name
        while True:
            key = (current_module.path, current_name)
            if key in visited:
                raise ValueError(f"Recorded re-export {self.module.path}:{self.name} has a cyclic import chain")
            visited.add(key)
            current_module, current_name = _reexport_import_step(current_module, current_name, revision)
            if current_name in current_module.binding_table().declared_names:
                return GitDeclarationSource(module=current_module, name=current_name)


@dataclass(frozen=True)
class RecordedGitReexportMove(CodemodPayloadRecord):
    """An explicit cutover from a proved immutable re-export to its destination declaration."""

    before: GitReexportSource = codemod_payload_field(PayloadRecordValueCodec(GitReexportSource))
    after: GitDeclarationSource = codemod_payload_field(PayloadRecordValueCodec(GitDeclarationSource))

    def __post_init__(self) -> None:
        if self.before.name != self.after.name:
            raise ValueError("Recorded import cutovers require the same binding name")


@dataclass(frozen=True, kw_only=True)
class ReconcileGitReexportImportsOperation(_DirectGitBindingImportsOperation):
    """Reconcile callers of proved immutable re-exports without relaxing GitDeclarationSource."""

    moves: tuple[RecordedGitReexportMove, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(RecordedGitReexportMove)
    )
