from __future__ import annotations
from nominal_refactor_advisor.codemod_payload import PayloadObject, PayloadValue
from nominal_refactor_advisor.refactors.module_history import GitModuleBindingSource
from nominal_refactor_advisor.refactors.module_history import GitDeclarationSource, GitModuleSource, RecordedBindingImportsOperation, RecordedGitBindingCutover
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
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord, PayloadValueCodec, ObjectPayloadValueCodec, RequiredStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.generated_binding_probe import (
    BindingProbeInputs,
    BindingProbeRequest,
    ClassFrameProjection,
    LoadedSourceFrameProjection,
    FactoryReturnProbeRequest,
    LoadedSourceProbeRequest,
    GeneratedBindingObservation,
    GeneratedBindingProbeRequest,
    ImportedModuleSource,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.runtime_install import RuntimeBuildSettings
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from functools import partial

@dataclass(frozen=True)
class GitGeneratorFunction(CodemodPayloadRecord):
    module: GitModuleSource
    qualname: str

    def __post_init__(self) -> None:
        if tuple(('.'.join(scope.names) for scope in self.module.parsed_module().syntax_index.scopes if scope.owner_node_index in scope.function_node_indices)).count(self.qualname) != 1:
            raise ValueError(f'Recorded generator scope {self.qualname!r} is not uniquely declared')
        GitDeclarationSource(self.module, self.qualname.partition('.')[0])

@dataclass(frozen=True)
class GitBindingInitializer(CodemodPayloadRecord):
    declaration: GitDeclarationSource
    qualname: str

    def __post_init__(self) -> None:
        if self.qualname.partition('.')[0] != self.declaration.name:
            raise ValueError('Initializer must be rooted in its owned source declaration')

def _imported_source(source: GitModuleSource, path: Path, calls: tuple[str, ...]=()) -> ImportedModuleSource:
    return ImportedModuleSource((module := source.parsed_module()).module_name, str(path), hashlib.sha256(module.source.encode()).hexdigest(), calls)

@dataclass(frozen=True, kw_only=True)
class GitBindingWitnessFamily(CodemodPayloadRecord):
    generator: GitGeneratorFunction
    support_modules: tuple[GitModuleSource, ...] = ()
    initializers: tuple[GitBindingInitializer, ...] = ()
    _state: tuple[object, ...] = ()
    _fn_additional_modules: object = None
    _fn_request: object = None

    def additional_modules(self):
        if self._fn_additional_modules is not None:
            return self._fn_additional_modules(self)
        return ()

    def sources(self, namespace, producer):
        return (namespace, self.generator.module, producer, *self.additional_modules(), *self.support_modules, *(item.declaration.module for item in self.initializers))

    def request(self, inputs, paths, producer):
        if self._fn_request is not None:
            return self._fn_request(self, inputs, paths, producer)
        raise NotImplementedError

@dataclass(frozen=True)
class FrameProjectionCodec[ProjectionT: ClassFrameProjection | LoadedSourceFrameProjection](PayloadValueCodec[ProjectionT]):
    record_type: type[ProjectionT]

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> ProjectionT:
        value = ObjectPayloadValueCodec().read(payload, field_name)
        names = tuple((item.name for item in fields(self.record_type)))
        if set(value) != set(names):
            raise ValueError('Frame projection fields differ from their declaration')
        return cast(Callable[..., ProjectionT], self.record_type)(**{name: RequiredStringPayloadValueCodec().read(value, name) for name in names})

    def serialize(self, value: object) -> PayloadValue:
        if not isinstance(value, self.record_type):
            raise TypeError('Expected the declared frame projection')
        return PayloadObject({item.name: RequiredStringPayloadValueCodec().serialize(getattr(value, item.name)) for item in fields(self.record_type)})

@dataclass(frozen=True, kw_only=True)
class GitGeneratedBindingFamily(GitBindingWitnessFamily):
    registration_owner: GitDeclarationSource
    projection: ClassFrameProjection = codemod_payload_field(FrameProjectionCodec(ClassFrameProjection))

    def additional_modules(self) -> tuple[GitModuleSource, ...]:
        return (self.registration_owner.module,)

    def request(self, inputs: BindingProbeInputs, paths: Mapping[GitModuleSource, Path], producer: GitModuleSource) -> BindingProbeRequest:
        owner = _imported_source(self.registration_owner.module, paths[self.registration_owner.module])
        origin = _imported_source(producer, paths[producer])
        return GeneratedBindingProbeRequest(**asdict(inputs), **asdict(self.projection), registration_module=owner.module_name, registration_name=self.registration_owner.name, registration_source=owner.source, registration_sha256=owner.sha256, producer_module=origin.module_name, producer_source=origin.source, producer_sha256=origin.sha256)
GitFactoryReturnBindingFamily = partial(GitBindingWitnessFamily, _fn_request=lambda self, inputs, paths, producer: FactoryReturnProbeRequest(**asdict(inputs)))

@dataclass(frozen=True)
class RecordedFunctionSource(CodemodPayloadRecord):
    path: str
    sha256: str
    name: str

    def __post_init__(self) -> None:
        if hashlib.sha256((source := (path := Path(self.path).resolve()).read_bytes())).hexdigest() != self.sha256:
            raise ValueError('Recorded function source differs from its captured content')
        if len((bindings := ModuleSymbolTable.from_source(str(path), source.decode('utf-8')).binding_statements(self.name))) != 1 or not isinstance(bindings[0], FunctionDefinition):
            raise ValueError('Captured function must have one owned source declaration, not an alias')
        object.__setattr__(self, 'path', str(path))

def _gitloadedsourcebindingfamily_additional_modules(self) -> tuple[GitModuleSource, ...]:
    return (self._state[1].declaration.module,)

def _gitloadedsourcebindingfamily_request(self, inputs: BindingProbeInputs, paths: Mapping[GitModuleSource, Path], producer: GitModuleSource) -> BindingProbeRequest:
    directory = _imported_source(self._state[1].declaration.module, paths[self._state[1].declaration.module])
    return LoadedSourceProbeRequest(**asdict(inputs), **asdict(self._state[2]), source_file=self._state[0].path, source_sha256=self._state[0].sha256, source_name=self._state[0].name, directory_module=directory.module_name, directory_factory=self._state[1].qualname, directory_source=directory.source, directory_sha256=directory.sha256)

def GitLoadedSourceBindingFamily(*, generator, support_modules=(), initializers=(), source: RecordedFunctionSource, directory_factory: GitBindingInitializer, projection: LoadedSourceFrameProjection=codemod_payload_field(FrameProjectionCodec(LoadedSourceFrameProjection))) -> GitBindingWitnessFamily:
    return GitBindingWitnessFamily(generator=generator, support_modules=support_modules, initializers=initializers, _state=(source, directory_factory, projection), _fn_additional_modules=_gitloadedsourcebindingfamily_additional_modules, _fn_request=_gitloadedsourcebindingfamily_request)

@dataclass(frozen=True)
class GitGeneratedBindingRuntime(CodemodPayloadRecord):
    python_executable: str
    workspace: str
    timeout_seconds: int = 120

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError('Generated binding observation needs a positive process timeout')
        if not Path(self.python_executable).is_file():
            raise ValueError('Generated binding observation needs an existing Python executable')

    def require_private_workspace(self, roots: tuple[str, ...]) -> None:
        workspace = Path(self.workspace).resolve()
        for root in roots:
            if workspace.is_relative_to(Path(root).resolve()):
                raise ValueError('Generated binding workspace must be outside caller/provider trees')

    @cached_property
    def observations_by_family(self) -> dict[tuple[GitModuleSource, GitBindingWitnessFamily, GitModuleSource], tuple[GeneratedBindingObservation, ...]]:
        return {}

    def observe(self, namespace: GitModuleSource, family: GitBindingWitnessFamily, producer: GitModuleSource) -> tuple[GeneratedBindingObservation, ...]:
        if (key := (namespace, family, producer)) not in self.observations_by_family:
            self.observations_by_family[key] = self.observe_uncached(namespace, family, producer)
        return self.observations_by_family[key]

    def observe_uncached(self, namespace: GitModuleSource, family: GitBindingWitnessFamily, producer: GitModuleSource) -> tuple[GeneratedBindingObservation, ...]:
        sources = family.sources(namespace, producer)
        self.require_private_workspace(tuple((source.repository for source in sources)))
        workspace = Path(self.workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='generated-bindings-', dir=workspace) as temporary:
            root = Path(temporary)
            trees: dict[str, tuple[str, Path]] = {}
            import_roots: dict[str, None] = {}
            materialized: dict[GitModuleSource, Path] = {}
            for source in sources:
                if (previous := trees.get(source.repository)) is None:
                    tree = root / str(len(trees))
                    tree.mkdir()
                    Repository(Path(source.repository)).extract(source.revision, tree)
                    trees[source.repository] = (source.revision, tree)
                else:
                    revision, tree = previous
                    if revision != source.revision:
                        raise ValueError('One binding witness cannot load two revisions of a repository')
                import_roots[str(tree / source.import_root_relative())] = None
                materialized[source] = tree / source.path
            support = tuple((_imported_source(source, materialized[source]).argument() for source in family.support_modules)) + tuple((_imported_source(item.declaration.module, materialized[item.declaration.module], (item.qualname,)).argument() for item in family.initializers))
            target = _imported_source(namespace, materialized[namespace])
            generator = _imported_source(family.generator.module, materialized[family.generator.module])
            request = family.request(BindingProbeInputs(module_name=target.module_name, module_source=target.source, module_sha256=target.sha256, generator_module=generator.module_name, generator_qualname=family.generator.qualname, generator_source=generator.source, generator_sha256=generator.sha256, output_path=str(root / 'observed-exports.csv'), import_roots=tuple(import_roots), support_sources=support), materialized, producer)
            command = (self.python_executable, '-B', inspect.getfile(generated_binding_probe), *request.arguments())
            try:
                RuntimeBuildSettings(command_timeout=self.timeout_seconds).run(command, cwd=root)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raise NeedsInput(f'Generated binding observation needs a runnable recorded environment: {error}', NeededInput.PROOF) from error
            return GeneratedBindingObservation.read(Path(request.output_path))


@dataclass(frozen=True, kw_only=True)
class GitGeneratedClassBindingSource(CodemodPayloadRecord):
    published_namespace: GitModuleSource
    producer: GitModuleBindingSource
    family: GitGeneratedBindingFamily
    name: str
    module = AliasProperty[GitModuleSource]('published_namespace')
    producer_module = AliasProperty[GitModuleSource]('producer.module')
    producer_name = AliasProperty[str]('producer.name')

    def require_binding(self, runtime):
        return (
            NeedsInput.fail_if(len(tuple((observation for observation in runtime.observe(self.module, self.family, self.producer_module) if observation.name == self.name and observation.producer_name == self.producer_name))) != 1, f'Recorded generator does not prove export {self.name!r} from producer {self.producer_name!r}', NeededInput.PROOF),
            None,
        )[1]


@dataclass(frozen=True)
class GitFactoryReturnBindingSource(CodemodPayloadRecord):
    module = AliasProperty[GitModuleSource]('namespace')
    producer_name = AliasProperty[str]('family.generator.qualname')
    producer_module = AliasProperty[GitModuleSource]('family.generator.module')
    namespace: GitModuleSource
    family: GitBindingWitnessFamily
    name: str

    def require_binding(self, runtime):
        return (
            NeedsInput.fail_if(
                len(tuple((observation for observation in runtime.observe(self.module, self.family, self.producer_module) if observation.name == self.name and observation.producer_name == self.producer_name))) != 1,
                f'Recorded generator does not prove export {self.name!r} from producer {self.producer_name!r}',
                NeededInput.PROOF,
            ),
            None,
        )[1]

@dataclass(frozen=True)
class GitLoadedSourceBindingSource(CodemodPayloadRecord):
    module = AliasProperty[GitModuleSource]('namespace')
    producer_name = AliasProperty[str]('family.generator.qualname')
    producer_module = AliasProperty[GitModuleSource]('family.generator.module')
    namespace: GitModuleSource
    family: GitBindingWitnessFamily
    name: str

    def __post_init__(self) -> None:
        if self.name != self.family.source.name:
            raise ValueError('Loaded source witness must select its captured function')

    def require_binding(self, runtime):
        return (
            NeedsInput.fail_if(
                len(tuple((observation for observation in runtime.observe(self.module, self.family, self.producer_module) if observation.name == self.name and observation.producer_name == self.producer_name))) != 1,
                f'Recorded generator does not prove export {self.name!r} from producer {self.producer_name!r}',
                NeededInput.PROOF,
            ),
            None,
        )[1]

class RecordedObservedBindingMove(CodemodPayloadRecord):
    before: GitGeneratedClassBindingSource | GitFactoryReturnBindingSource | GitLoadedSourceBindingSource
    after: GitGeneratedClassBindingSource | GitFactoryReturnBindingSource | GitLoadedSourceBindingSource

    def __post_init__(self) -> None:
        if self.before.name != self.after.name:
            raise ValueError('Generated binding reconciliation requires the same export name')

    def binding_cutover(self, runtime: GitGeneratedBindingRuntime) -> RecordedGitBindingCutover:
        self.before.require_binding(runtime)
        self.after.require_binding(runtime)
        return RecordedGitBindingCutover(self.before.module, self.after.module, self.before.name)

@dataclass(frozen=True)
class RecordedGitGeneratedClassMove(RecordedObservedBindingMove):
    before: GitGeneratedClassBindingSource
    after: GitGeneratedClassBindingSource

@dataclass(frozen=True)
class RecordedGitFactoryReturnMove(RecordedObservedBindingMove):
    before: GitFactoryReturnBindingSource
    after: GitFactoryReturnBindingSource

@dataclass(frozen=True)
class RecordedGitLoadedSourceMove(RecordedObservedBindingMove):
    before: GitLoadedSourceBindingSource
    after: GitLoadedSourceBindingSource

@dataclass(frozen=True, kw_only=True)
class ObservedBindingImportsOperation(RecordedBindingImportsOperation):

    @property
    @abstractmethod
    def moves(self) -> tuple[RecordedObservedBindingMove, ...]:
        ...
    runtime: GitGeneratedBindingRuntime

    def __post_init__(self) -> None:
        super().__post_init__()
        self.runtime.require_private_workspace((self.caller_root,))

    def binding_cutovers(self) -> tuple[RecordedGitBindingCutover, ...]:
        return tuple((move.binding_cutover(self.runtime) for move in self.moves))

@dataclass(frozen=True, kw_only=True)
class ReconcileGitGeneratedClassImportsOperation(ObservedBindingImportsOperation):
    moves: tuple[RecordedGitGeneratedClassMove, ...] = ()

@dataclass(frozen=True, kw_only=True)
class ReconcileGitFactoryReturnImportsOperation(ObservedBindingImportsOperation):
    moves: tuple[RecordedGitFactoryReturnMove, ...] = ()

@dataclass(frozen=True, kw_only=True)
class ReconcileGitLoadedSourceImportsOperation(ObservedBindingImportsOperation):
    moves: tuple[RecordedGitLoadedSourceMove, ...] = ()
