"""Reconcile observed generated exports without weakening declaration history."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import hashlib
import inspect
import subprocess
from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from nominal_refactor_advisor import generated_binding_probe
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.audit.repository import Repository
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadValueCodec,
    ObjectPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.generated_binding_probe import (
    BindingProbeInputs,
    BindingProbeRequest,
    ClassFrameProjection,
    FrameProjection,
    LoadedSourceFrameProjection,
    FactoryReturnProbeRequest,
    LoadedSourceProbeRequest,
    GeneratedBindingObservation,
    GeneratedBindingProbeRequest,
    ImportedModuleSource,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.json_reports import JsonObject, JsonValue
from nominal_refactor_advisor.refactors.module_history import (
    GitDeclarationSource,
    GitModuleBindingSource,
    GitModuleSource,
    RecordedBindingImportsOperation,
    RecordedGitBindingCutover,
)
from nominal_refactor_advisor.runtime_install import RuntimeBuildSettings
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


@dataclass(frozen=True)
class GitGeneratorFunction(CodemodPayloadRecord):
    """A function scope under an owned module declaration at an immutable commit."""

    module: GitModuleSource
    qualname: str

    def __post_init__(self) -> None:
        functions = tuple(
            ".".join(scope.names)
            for scope in self.module.parsed_module().syntax_index.scopes
            if scope.owner_node_index in scope.function_node_indices
        )
        if functions.count(self.qualname) != 1:
            raise ValueError(f"Recorded generator scope {self.qualname!r} is not uniquely declared")
        GitDeclarationSource(self.module, self.qualname.partition(".")[0])


@dataclass(frozen=True)
class GitBindingInitializer(CodemodPayloadRecord):
    """An explicit startup call rooted in an immutable owned declaration."""

    declaration: GitDeclarationSource
    qualname: str

    def __post_init__(self) -> None:
        if self.qualname.partition(".")[0] != self.declaration.name:
            raise ValueError("Initializer must be rooted in its owned source declaration")


def _imported_source(source: GitModuleSource, path: Path, calls: tuple[str, ...] = ()) -> ImportedModuleSource:
    module = source.parsed_module()
    return ImportedModuleSource(
        module.module_name, str(path), hashlib.sha256(module.source.encode()).hexdigest(), calls
    )


@dataclass(frozen=True, kw_only=True)
class GitBindingWitnessFamily(CodemodPayloadRecord):
    generator: GitGeneratorFunction
    support_modules: tuple[GitModuleSource, ...] = ()
    initializers: tuple[GitBindingInitializer, ...] = ()

    def additional_modules(self) -> tuple[GitModuleSource, ...]:
        return ()

    def sources(self, namespace: GitModuleSource, producer: GitModuleSource) -> tuple[GitModuleSource, ...]:
        return (
            namespace, self.generator.module, producer, *self.additional_modules(),
            *self.support_modules, *(item.declaration.module for item in self.initializers),
        )

    @abstractmethod
    def request(self, inputs: BindingProbeInputs, paths: Mapping[GitModuleSource, Path], producer: GitModuleSource) -> BindingProbeRequest: ...


@dataclass(frozen=True)
class FrameProjectionCodec[ProjectionT: FrameProjection](PayloadValueCodec[ProjectionT]):
    """A standard-library projection owns this boundary's string fields."""

    record_type: type[ProjectionT]

    def read(self, payload: Mapping[str, JsonValue], field_name: str) -> ProjectionT:
        value = ObjectPayloadValueCodec().read(payload, field_name)
        names = tuple(item.name for item in fields(self.record_type))
        if set(value) != set(names):
            raise ValueError("Frame projection fields differ from their declaration")
        constructor = cast(Callable[..., ProjectionT], self.record_type)
        return constructor(**{
            name: RequiredStringPayloadValueCodec().read(value, name) for name in names
        })

    def serialize(self, value: object) -> JsonValue:
        if not isinstance(value, self.record_type):
            raise TypeError("Expected the declared frame projection")
        return JsonObject({
            item.name: RequiredStringPayloadValueCodec().serialize(getattr(value, item.name))
            for item in fields(self.record_type)
        })


@dataclass(frozen=True, kw_only=True)
class GitGeneratedBindingFamily(GitBindingWitnessFamily):
    """Class exports observed with a producer and registration owner in one frame."""

    registration_owner: GitDeclarationSource
    projection: ClassFrameProjection = codemod_payload_field(FrameProjectionCodec(ClassFrameProjection))

    def additional_modules(self) -> tuple[GitModuleSource, ...]:
        return (self.registration_owner.module,)

    def request(self, inputs: BindingProbeInputs, paths: Mapping[GitModuleSource, Path], producer: GitModuleSource) -> BindingProbeRequest:
        owner = _imported_source(self.registration_owner.module, paths[self.registration_owner.module])
        origin = _imported_source(producer, paths[producer])
        return GeneratedBindingProbeRequest(
            **asdict(inputs),
            **asdict(self.projection),
            registration_module=owner.module_name, registration_name=self.registration_owner.name,
            registration_source=owner.source, registration_sha256=owner.sha256,
            producer_module=origin.module_name, producer_source=origin.source, producer_sha256=origin.sha256,
        )


@dataclass(frozen=True, kw_only=True)
class GitFactoryReturnBindingFamily(GitBindingWitnessFamily):
    """Function exports whose objects are observed returns of the owned factory.

    Returned functions must use nested code compiled from that immutable factory
    and its real module globals; an arbitrary imported function is not a witness.
    """

    def request(self, inputs: BindingProbeInputs, paths: Mapping[GitModuleSource, Path], producer: GitModuleSource) -> BindingProbeRequest:
        return FactoryReturnProbeRequest(**asdict(inputs))


@dataclass(frozen=True)
class RecordedFunctionSource(CodemodPayloadRecord):
    """A persisted function input captured by content, independently of Git."""

    path: str
    sha256: str
    name: str

    def __post_init__(self) -> None:
        path = Path(self.path).resolve()
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != self.sha256:
            raise ValueError("Recorded function source differs from its captured content")
        bindings = ModuleSymbolTable.from_source(str(path), source.decode("utf-8")).binding_statements(self.name)
        if len(bindings) != 1 or not isinstance(bindings[0], FunctionDefinition):
            raise ValueError("Captured function must have one owned source declaration, not an alias")
        object.__setattr__(self, "path", str(path))


@dataclass(frozen=True, kw_only=True)
class GitLoadedSourceBindingFamily(GitBindingWitnessFamily):
    """Lazy exports observed while the pinned loader executes captured source.

    The directory factory supplies storage under a private user-data home. The
    observer executes the ordinary lazy import, never a registration request.
    """

    source: RecordedFunctionSource
    directory_factory: GitBindingInitializer
    projection: LoadedSourceFrameProjection = codemod_payload_field(FrameProjectionCodec(LoadedSourceFrameProjection))

    def additional_modules(self) -> tuple[GitModuleSource, ...]:
        return (self.directory_factory.declaration.module,)

    def request(self, inputs: BindingProbeInputs, paths: Mapping[GitModuleSource, Path], producer: GitModuleSource) -> BindingProbeRequest:
        directory = _imported_source(
            self.directory_factory.declaration.module,
            paths[self.directory_factory.declaration.module],
        )
        return LoadedSourceProbeRequest(
            **asdict(inputs), **asdict(self.projection),
            source_file=self.source.path, source_sha256=self.source.sha256,
            source_name=self.source.name,
            directory_module=directory.module_name,
            directory_factory=self.directory_factory.qualname,
            directory_source=directory.source, directory_sha256=directory.sha256,
        )


@dataclass(frozen=True)
class GitGeneratedBindingRuntime(CodemodPayloadRecord):
    """An explicit application interpreter and private immutable-source workspace."""

    python_executable: str
    workspace: str
    timeout_seconds: int = 120

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("Generated binding observation needs a positive process timeout")
        if not Path(self.python_executable).is_file():
            raise ValueError("Generated binding observation needs an existing Python executable")

    def require_private_workspace(self, roots: tuple[str, ...]) -> None:
        workspace = Path(self.workspace).resolve()
        for root in roots:
            if workspace.is_relative_to(Path(root).resolve()):
                raise ValueError("Generated binding workspace must be outside caller/provider trees")

    @cached_property
    def observations_by_family(self) -> dict[
        tuple[GitModuleSource, GitBindingWitnessFamily, GitModuleSource], tuple[GeneratedBindingObservation, ...]
    ]:
        return {}

    def observe(self, namespace: GitModuleSource, family: GitBindingWitnessFamily, producer: GitModuleSource) -> tuple[GeneratedBindingObservation, ...]:
        key = (namespace, family, producer)
        if key not in self.observations_by_family:
            self.observations_by_family[key] = self.observe_uncached(namespace, family, producer)
        return self.observations_by_family[key]

    def observe_uncached(self, namespace: GitModuleSource, family: GitBindingWitnessFamily, producer: GitModuleSource) -> tuple[GeneratedBindingObservation, ...]:
        sources = family.sources(namespace, producer)
        self.require_private_workspace(tuple(source.repository for source in sources))
        workspace = Path(self.workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="generated-bindings-", dir=workspace) as temporary:
            root = Path(temporary)
            trees: dict[str, tuple[str, Path]] = {}
            import_roots: dict[str, None] = {}
            materialized: dict[GitModuleSource, Path] = {}
            for source in sources:
                previous = trees.get(source.repository)
                if previous is None:
                    tree = root / str(len(trees))
                    tree.mkdir()
                    Repository(Path(source.repository)).extract(source.revision, tree)
                    trees[source.repository] = (source.revision, tree)
                else:
                    revision, tree = previous
                    if revision != source.revision:
                        raise ValueError("One binding witness cannot load two revisions of a repository")
                import_roots[str(tree / source.import_root_relative())] = None
                materialized[source] = tree / source.path
            support = tuple(
                _imported_source(source, materialized[source]).argument()
                for source in family.support_modules
            ) + tuple(
                _imported_source(item.declaration.module, materialized[item.declaration.module], (item.qualname,)).argument()
                for item in family.initializers
            )
            target = _imported_source(namespace, materialized[namespace])
            generator = _imported_source(family.generator.module, materialized[family.generator.module])
            request = family.request(BindingProbeInputs(
                module_name=target.module_name, module_source=target.source, module_sha256=target.sha256,
                generator_module=generator.module_name, generator_qualname=family.generator.qualname,
                generator_source=generator.source, generator_sha256=generator.sha256,
                output_path=str(root / "observed-exports.csv"),
                import_roots=tuple(import_roots), support_sources=support,
            ), materialized, producer)
            command = (self.python_executable, "-B", inspect.getfile(generated_binding_probe), *request.arguments())
            try:
                RuntimeBuildSettings(command_timeout=self.timeout_seconds).run(command, cwd=root)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raise NeedsInput(
                    f"Generated binding observation needs a runnable recorded environment: {error}",
                    NeededInput.PROOF,
                ) from error
            return GeneratedBindingObservation.read(Path(request.output_path))


class GitObservedBindingSource(CodemodPayloadRecord):
    name: str
    family: GitBindingWitnessFamily

    @property
    @abstractmethod
    def module(self) -> GitModuleSource: ...

    @property
    @abstractmethod
    def producer_name(self) -> str: ...

    @property
    @abstractmethod
    def producer_module(self) -> GitModuleSource: ...

    def require_binding(self, runtime: GitGeneratedBindingRuntime) -> None:
        matches = tuple(
            observation for observation in runtime.observe(self.module, self.family, self.producer_module)
            if observation.name == self.name and observation.producer_name == self.producer_name
        )
        if len(matches) != 1:
            raise NeedsInput(
                f"Recorded generator does not prove export {self.name!r} from producer {self.producer_name!r}",
                NeededInput.PROOF,
            )


GitGeneratedClassBindingSource = declare_record('GitGeneratedClassBindingSource', [('published_namespace', 'GitModuleSource'), ('producer', 'GitModuleBindingSource'), ('family', 'GitGeneratedBindingFamily'), ('name', 'str')], _bases=(GitObservedBindingSource,), kw_only=True, namespace={'module': AliasProperty[GitModuleSource]('published_namespace'), 'producer_module': AliasProperty[GitModuleSource]('producer.module'), 'producer_name': AliasProperty[str]('producer.name')})


class NamespaceGeneratorBindingMixin(GitObservedBindingSource):
    """Published namespace and generator identity of an observed binding."""

    namespace: GitModuleSource

    module = AliasProperty[GitModuleSource]('namespace')

    producer_name = AliasProperty[str]('family.generator.qualname')

    producer_module = AliasProperty[GitModuleSource]('family.generator.module')


GitFactoryReturnBindingSource = declare_record('GitFactoryReturnBindingSource', [('namespace', 'GitModuleSource'), ('family', 'GitFactoryReturnBindingFamily'), ('name', 'str')], _bases=(NamespaceGeneratorBindingMixin,))


@dataclass(frozen=True)
class GitLoadedSourceBindingSource(NamespaceGeneratorBindingMixin):
    namespace: GitModuleSource
    family: GitLoadedSourceBindingFamily
    name: str

    def __post_init__(self) -> None:
        if self.name != self.family.source.name:
            raise ValueError("Loaded source witness must select its captured function")


class RecordedObservedBindingMove(CodemodPayloadRecord):
    before: GitObservedBindingSource
    after: GitObservedBindingSource

    def __post_init__(self) -> None:
        if self.before.name != self.after.name:
            raise ValueError("Generated binding reconciliation requires the same export name")

    def binding_cutover(self, runtime: GitGeneratedBindingRuntime) -> RecordedGitBindingCutover:
        self.before.require_binding(runtime)
        self.after.require_binding(runtime)
        return RecordedGitBindingCutover(self.before.module, self.after.module, self.before.name)


RecordedGitGeneratedClassMove = declare_record('RecordedGitGeneratedClassMove', [('before', 'GitGeneratedClassBindingSource'), ('after', 'GitGeneratedClassBindingSource')], _bases=(RecordedObservedBindingMove,))


RecordedGitFactoryReturnMove = declare_record('RecordedGitFactoryReturnMove', [('before', 'GitFactoryReturnBindingSource'), ('after', 'GitFactoryReturnBindingSource')], _bases=(RecordedObservedBindingMove,))


RecordedGitLoadedSourceMove = declare_record('RecordedGitLoadedSourceMove', [('before', 'GitLoadedSourceBindingSource'), ('after', 'GitLoadedSourceBindingSource')], _bases=(RecordedObservedBindingMove,))


@dataclass(frozen=True, kw_only=True)
class ObservedBindingImportsOperation(RecordedBindingImportsOperation):
    @property
    @abstractmethod
    def moves(self) -> tuple[RecordedObservedBindingMove, ...]: ...

    runtime: GitGeneratedBindingRuntime

    def __post_init__(self) -> None:
        super().__post_init__()
        self.runtime.require_private_workspace((self.caller_root,))

    def binding_cutovers(self) -> tuple[RecordedGitBindingCutover, ...]:
        return tuple(move.binding_cutover(self.runtime) for move in self.moves)


ReconcileGitGeneratedClassImportsOperation = declare_record('ReconcileGitGeneratedClassImportsOperation', [('moves', 'tuple[RecordedGitGeneratedClassMove, ...]', ())], _bases=(ObservedBindingImportsOperation,), kw_only=True)


ReconcileGitFactoryReturnImportsOperation = declare_record('ReconcileGitFactoryReturnImportsOperation', [('moves', 'tuple[RecordedGitFactoryReturnMove, ...]', ())], _bases=(ObservedBindingImportsOperation,), kw_only=True)


ReconcileGitLoadedSourceImportsOperation = declare_record('ReconcileGitLoadedSourceImportsOperation', [('moves', 'tuple[RecordedGitLoadedSourceMove, ...]', ())], _bases=(ObservedBindingImportsOperation,), kw_only=True)
