"""Observe generated exports against immutable source in Python 3.12 or newer.

Executable by file path; importing NRA is deliberately unnecessary in the
selected application runtime. This is observation, not a provider sandbox.
"""

from __future__ import annotations

import argparse
import ast
import __future__
import csv
import hashlib
import importlib
import inspect
import json
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from functools import cached_property
from pathlib import Path
from types import CodeType, FrameType, FunctionType, ModuleType
from typing import cast


def require_source(module: ModuleType, source: str, sha256: str) -> None:
    """Check an actual imported module against the supplied immutable source."""

    path = Path(inspect.getfile(module)).resolve()
    if path != Path(source).resolve():
        raise ValueError(f"Module imported from a different source: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError("Imported module differs from its immutable Git source")


@dataclass(frozen=True)
class ImportedModuleSource:
    """An immutable dependency and explicitly selected zero-argument startup calls."""

    module_name: str
    source: str
    sha256: str
    calls: tuple[str, ...] = ()

    def argument(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_argument(cls, argument: str) -> ImportedModuleSource:
        return cls(**json.loads(argument))

    def load(self) -> None:
        module = importlib.import_module(self.module_name)
        require_source(module, self.source, self.sha256)
        for qualname in self.calls:
            target: object = module
            for name in qualname.split("."):
                target = getattr(target, name)
            if not callable(target):
                raise TypeError(f"Recorded initializer {qualname!r} is not callable")
            inspect.signature(target).bind()
            target()


@dataclass(frozen=True, kw_only=True)
class GenerationIdentity:
    """The published namespace and immutable generator shared by request and result."""

    module_name: str
    generator_qualname: str
    generator_sha256: str


@dataclass(frozen=True, kw_only=True)
class BindingProbeInputs(GenerationIdentity):
    module_source: str
    module_sha256: str
    generator_module: str
    generator_source: str
    output_path: str
    import_roots: tuple[str, ...] = field(metadata={"nargs": "+"})
    support_sources: tuple[str, ...] = field(metadata={"nargs": "*"})


@dataclass(frozen=True, kw_only=True)
class BindingProbeRequest(BindingProbeInputs, ABC):
    """A worker protocol member owning its observer and argument schema."""

    def arguments(self) -> tuple[str, ...]:
        arguments: list[str] = [type(self).__name__]
        for declaration in fields(self):
            value = getattr(self, declaration.name)
            arguments.append("--" + declaration.name.replace("_", "-"))
            if declaration.metadata.get("nargs"):
                arguments.extend(value)
            else:
                arguments.append(value)
        return tuple(arguments)

    @classmethod
    def from_arguments(cls) -> BindingProbeRequest:
        member = {member.__name__: member for member in cls.__subclasses__()}[sys.argv[1]]
        parser = argparse.ArgumentParser(description=__doc__)
        for declaration in fields(member):
            parser.add_argument(
                "--" + declaration.name.replace("_", "-"),
                required=True, **declaration.metadata,
            )
        values = vars(parser.parse_args(sys.argv[2:]))
        for declaration in fields(member):
            if declaration.metadata.get("nargs"):
                values[declaration.name] = tuple(values[declaration.name])
        return member(**values)

    @abstractmethod
    def execute(self) -> tuple[GeneratedBindingObservation, ...]: ...


@dataclass(frozen=True, kw_only=True)
class FrameProjection:
    """String fields selecting actual runtime objects at an observation boundary."""


@dataclass(frozen=True, kw_only=True)
class ClassFrameProjection(FrameProjection):
    """Names selecting producer, export and registration objects in one frame."""

    producer_local: str
    export_local: str
    registration_local: str


@dataclass(frozen=True, kw_only=True)
class GeneratedBindingProbeRequest(BindingProbeRequest, ClassFrameProjection):
    registration_module: str
    registration_name: str
    registration_source: str
    registration_sha256: str
    producer_module: str
    producer_source: str
    producer_sha256: str

    def execute(self) -> tuple[GeneratedBindingObservation, ...]:
        return GeneratedBindingProbe(self).run()


@dataclass(frozen=True, kw_only=True)
class FactoryReturnProbeRequest(BindingProbeRequest):
    def execute(self) -> tuple[GeneratedBindingObservation, ...]:
        return FactoryReturnProbe(request=self).run()


@dataclass(frozen=True, kw_only=True)
class LoadedSourceFrameProjection(FrameProjection):
    """The source, namespace, returned function and input-directory selections."""

    source_local: str
    namespace_local: str
    return_attribute: str
    directory_attribute: str


@dataclass(frozen=True, kw_only=True)
class LoadedSourceProbeRequest(BindingProbeRequest, LoadedSourceFrameProjection):
    """A declared function loaded from captured source into a lazy namespace."""

    source_file: str
    source_sha256: str
    source_name: str
    directory_module: str
    directory_factory: str
    directory_source: str
    directory_sha256: str

    def execute(self) -> tuple[GeneratedBindingObservation, ...]:
        return LoadedSourceProbe(request=self).run()


@dataclass(frozen=True, kw_only=True)
class GeneratedBindingObservation(GenerationIdentity):
    """A final namespace binding connected to its observed source producer."""

    name: str
    producer_name: str

    @classmethod
    def from_request(cls, request: BindingProbeInputs, name: str, producer: str) -> GeneratedBindingObservation:
        context = {item.name: getattr(request, item.name) for item in fields(GenerationIdentity)}
        return cls(**context, name=name, producer_name=producer)

    @classmethod
    def read(cls, path: Path) -> tuple[GeneratedBindingObservation, ...]:
        with path.open(newline="") as stream:
            return tuple(cls(**row) for row in csv.DictReader(stream))

    @classmethod
    def write(cls, path: Path, observations: tuple[GeneratedBindingObservation, ...]) -> None:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[item.name for item in fields(cls)])
            writer.writeheader()
            writer.writerows(asdict(item) for item in observations)


@dataclass
class BindingProbe[RequestT: BindingProbeRequest](ABC):
    request: RequestT
    generator_code: CodeType = field(init=False)

    @staticmethod
    def code_scopes(root: CodeType) -> tuple[CodeType, ...]:
        pending = [root]
        result = []
        while pending:
            code = pending.pop()
            result.append(code)
            pending.extend(value for value in code.co_consts if inspect.iscode(value))
        return tuple(result)

    def compiled_generator(self) -> CodeType:
        path = Path(self.request.generator_source).resolve()
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != self.request.generator_sha256:
            raise ValueError("Generator source differs from its immutable Git record")
        matches = tuple(
            code for code in self.code_scopes(compile(source, str(path), "exec", dont_inherit=True))
            if code.co_qualname.replace(".<locals>", "") == self.request.generator_qualname
        )
        if len(matches) != 1:
            raise ValueError("Generator scope has no unique code object")
        return matches[0]

    def observe(self, frame: FrameType, event: str, value: object) -> None:
        if event != "return" or frame.f_code != self.generator_code:
            return
        generator = sys.modules[self.request.generator_module]
        if frame.f_globals is not vars(generator):
            raise ValueError("Generator executed with a different module namespace")
        self.capture(frame, value)

    @abstractmethod
    def capture(self, frame: FrameType, value: object) -> None: ...

    def load_namespace(self) -> ModuleType:
        return importlib.import_module(self.request.module_name)

    def require_inputs(self) -> None:
        require_source(
            sys.modules[self.request.generator_module],
            self.request.generator_source, self.request.generator_sha256,
        )

    @abstractmethod
    def observations(self, module: ModuleType) -> tuple[GeneratedBindingObservation, ...]: ...

    @contextmanager
    def observed(self) -> Iterator[None]:
        sys.setprofile(self.observe)
        try:
            yield
        finally:
            sys.setprofile(None)

    def run(self) -> tuple[GeneratedBindingObservation, ...]:
        sys.path[:0] = self.request.import_roots
        importlib.invalidate_caches()
        self.generator_code = self.compiled_generator()
        if self.request.module_name in sys.modules or sys.getprofile() is not None:
            raise ValueError("Generation observation requires a fresh isolated runtime")
        with self.observed():
            for support in self.request.support_sources:
                ImportedModuleSource.from_argument(support).load()
            module = self.load_namespace()
        require_source(module, self.request.module_source, self.request.module_sha256)
        self.require_inputs()
        observations = self.observations(module)
        if not observations:
            raise ValueError("No final namespace exports have the recorded generation witness")
        return observations

@dataclass(frozen=True)
class _CapturedClassExport:
    producer: type
    exported: type
    registration: type

    def belongs_to(self, request: GeneratedBindingProbeRequest) -> bool:
        origin = vars(sys.modules[request.producer_module])
        return (
            self.producer.__module__ == request.producer_module
            and self.registration.__module__ == request.registration_module
            and self.registration.__qualname__ == request.registration_name
            and origin.get(self.producer.__name__) is self.producer
        )


@dataclass
class GeneratedBindingProbe(BindingProbe[GeneratedBindingProbeRequest]):
    captured: list[_CapturedClassExport] = field(default_factory=list)

    def capture(self, frame: FrameType, value: object) -> None:
        local = frame.f_locals
        producer: object = local[self.request.producer_local]
        exported: object = local[self.request.export_local]
        registration: object = local[self.request.registration_local]
        if not all(inspect.isclass(item) for item in (producer, exported, registration)):
            raise ValueError("Generator witness locals must identify actual class objects")
        self.captured.append(_CapturedClassExport(
            cast(type, producer), cast(type, exported), cast(type, registration)
        ))

    def load_namespace(self) -> ModuleType:
        importlib.import_module(self.request.registration_module)
        importlib.import_module(self.request.producer_module)
        return super().load_namespace()

    def require_inputs(self) -> None:
        super().require_inputs()
        require_source(
            sys.modules[self.request.registration_module],
            self.request.registration_source, self.request.registration_sha256,
        )
        require_source(
            sys.modules[self.request.producer_module],
            self.request.producer_source, self.request.producer_sha256,
        )

    def observations(self, module: ModuleType) -> tuple[GeneratedBindingObservation, ...]:
        captures: dict[int, _CapturedClassExport] = {}
        for capture in self.captured:
            if not capture.belongs_to(self.request):
                continue
            previous = captures.setdefault(id(capture.exported), capture)
            if previous.producer is not capture.producer:
                raise ValueError("One generated object has ambiguous source producers")
        return tuple(
            GeneratedBindingObservation.from_request(self.request, name, captures[id(value)].producer.__qualname__)
            for name, value in sorted(vars(module).items())
            if id(value) in captures
        )


@dataclass(kw_only=True)
class CapturedFunctionProbe[RequestT: BindingProbeRequest](BindingProbe[RequestT]):
    """Function exports retaining their actual published object identities."""

    captured: dict[int, FunctionType] = field(default_factory=dict)

    def observations(self, module: ModuleType) -> tuple[GeneratedBindingObservation, ...]:
        return tuple(
            GeneratedBindingObservation.from_request(self.request, name, self.request.generator_qualname)
            for name, value in sorted(vars(module).items())
            if id(value) in self.captured
        )


@dataclass(kw_only=True)
class FactoryReturnProbe(CapturedFunctionProbe[FactoryReturnProbeRequest]):
    @cached_property
    def nested_codes(self) -> frozenset[CodeType]:
        return frozenset(self.code_scopes(self.generator_code)[1:])

    def capture(self, frame: FrameType, value: object) -> None:
        if not inspect.isfunction(value):
            raise ValueError("Recorded factory must return a Python function")
        function = cast(FunctionType, value)
        if function.__code__ not in self.nested_codes or function.__globals__ is not frame.f_globals:
            raise ValueError("Factory return is not backed by its immutable nested source")
        self.captured[id(function)] = function


@dataclass(kw_only=True)
class LoadedSourceProbe(CapturedFunctionProbe[LoadedSourceProbeRequest]):
    """Observe actual source execution and the final published function identity.

    A private standard user-data environment supplies the captured input file.
    No registration request is replayed and no caller's persisted file is changed.
    The owned loader must compile its source with inherited future flags and
    execute it in the projected namespace. Its returned projection identifies
    the export; the final lazy publication must be that same function object.
    """

    executions: dict[int, tuple[dict[str, object], FunctionType]] = field(default_factory=dict)
    compiled_sources: dict[str, CodeType] = field(default_factory=dict)

    def _completed(self, code: CodeType, offset: int, value: object) -> None:
        if code.co_name != "<module>" and code != self.generator_code:
            return
        frame = sys._getframe(1)
        if frame.f_code is not code:
            raise ValueError("Completion callback did not identify its actual source frame")
        self.observe(frame, "return", value)

    @contextmanager
    def observed(self) -> Iterator[None]:
        """Observe normal returns, never exception unwinds posing as returns."""
        monitoring = sys.monitoring
        tool = monitoring.PROFILER_ID
        if monitoring.get_tool(tool) is not None:
            raise ValueError("Loaded-source observation needs a fresh monitoring tool")
        monitoring.use_tool_id(tool, "nra-loaded-source")
        try:
            monitoring.register_callback(tool, monitoring.events.PY_RETURN, self._completed)
            monitoring.set_events(tool, monitoring.events.PY_RETURN)
            yield
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.PY_RETURN, None)
            monitoring.free_tool_id(tool)

    @cached_property
    def source_bytes(self) -> bytes:
        source = Path(self.request.source_file).read_bytes()
        if hashlib.sha256(source).hexdigest() != self.request.source_sha256:
            raise ValueError("Loaded source differs from its captured content")
        tree = ast.parse(source)
        declarations = tuple(
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == self.request.source_name
        )
        if len(declarations) != 1:
            raise ValueError("Loaded source must declare the selected function exactly once")
        return source

    @cached_property
    def future_flags(self) -> int:
        mask = 0
        for name in __future__.all_feature_names:
            mask |= getattr(__future__, name).compiler_flag
        return self.generator_code.co_flags & mask

    def _loader_frame(self, frame: FrameType) -> FrameType | None:
        parent = frame.f_back
        while parent is not None:
            if parent.f_code == self.generator_code:
                generator = sys.modules[self.request.generator_module]
                if parent.f_globals is not vars(generator):
                    raise ValueError("Source loader executed in a different module namespace")
                return parent
            parent = parent.f_back
        return None

    def _matches_source_input(self, frame: FrameType) -> bool:
        source = frame.f_locals[self.request.source_local]
        return isinstance(source, str) and source.encode("utf-8") == self.source_bytes

    def _compiled_source(self, filename: str) -> CodeType:
        if filename not in self.compiled_sources:
            self.compiled_sources[filename] = compile(
                self.source_bytes, filename, "exec",
                flags=self.future_flags, dont_inherit=True,
            )
        return self.compiled_sources[filename]

    def observe(self, frame: FrameType, event: str, value: object) -> None:
        if frame.f_code == self.generator_code:
            if self._matches_source_input(frame):
                super().observe(frame, event, value)
            return
        if event != "return" or frame.f_code.co_name != "<module>":
            return
        loader = self._loader_frame(frame)
        if loader is None or not self._matches_source_input(loader):
            return
        if self.request.namespace_local not in loader.f_locals:
            return
        if frame.f_globals is not loader.f_locals[self.request.namespace_local]:
            return
        # Annotation eval can use these same globals. Only the complete pinned
        # compilation supplies source provenance; other frames supply none.
        if frame.f_code != self._compiled_source(frame.f_code.co_filename):
            return
        namespace = frame.f_globals
        function = namespace[self.request.source_name]
        if not inspect.isfunction(function):
            raise ValueError("Captured source did not produce a Python function")
        self.executions[id(namespace)] = (namespace, function)

    def capture(self, frame: FrameType, value: object) -> None:
        namespace = frame.f_locals[self.request.namespace_local]
        execution = self.executions.get(id(namespace))
        if execution is None or execution[0] is not namespace:
            raise ValueError("Loader namespace has no captured module execution")
        function = execution[1]
        if namespace[self.request.source_name] is not function:
            raise ValueError("Loader replaced the function after captured source execution")
        exported = getattr(value, self.request.return_attribute)
        if not inspect.isfunction(exported):
            raise ValueError("Loader's returned projection does not identify a Python function")
        self.captured[id(exported)] = exported

    def load_namespace(self) -> ModuleType:
        directory_module = importlib.import_module(self.request.directory_module)
        require_source(directory_module, self.request.directory_source, self.request.directory_sha256)
        factory: object = directory_module
        for name in self.request.directory_factory.split("."):
            factory = getattr(factory, name)
        if not callable(factory):
            raise ValueError("Recorded source directory factory is not callable")
        inspect.signature(factory).bind()
        directory = Path(getattr(factory(), self.request.directory_attribute)).resolve()
        home = Path(os.environ["HOME"]).resolve()
        if not directory.is_relative_to(home):
            raise ValueError("Source directory factory escaped the private input home")
        target = directory / Path(self.request.source_file).name
        directory.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(self.source_bytes)
        module = super().load_namespace()
        exported = getattr(module, self.request.source_name)
        if id(exported) not in self.captured:
            raise ValueError("Lazy namespace did not return the captured loader projection")
        return module

    def run(self) -> tuple[GeneratedBindingObservation, ...]:
        home = Path(self.request.output_path).resolve().parent / "input-home"
        home.mkdir()
        os.environ.update({
            "HOME": str(home),
            "XDG_DATA_HOME": str(home / ".local/share"),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_CACHE_HOME": str(home / ".cache"),
        })
        return super().run()


def main() -> None:
    source = Path(__file__).resolve()
    print(f"Observer: {sys.executable}; {sys.version}; source={source}; sha256={hashlib.sha256(source.read_bytes()).hexdigest()}", flush=True)
    request = BindingProbeRequest.from_arguments()
    GeneratedBindingObservation.write(Path(request.output_path), request.execute())


if __name__ == "__main__":
    main()
