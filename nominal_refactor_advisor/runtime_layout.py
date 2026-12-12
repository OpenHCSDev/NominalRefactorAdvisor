"""NRA's independent runtime paths and immutable build identity.

This module uses only the standard library so launchers and helper selection can
read the same identity without importing the analysis engine.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
from functools import cached_property
from importlib.metadata import Distribution, distributions
import json
from pathlib import Path
import sys
from typing import BinaryIO, ClassVar, Protocol, overload


@dataclass(frozen=True)
class RuntimeManifest:
    """The source and installed environment of one built runtime."""

    revision: str
    repository: str
    package: str
    wheel_sha256: str
    environment_sha256: str
    python_tag: str

    @classmethod
    def read(cls, path: Path) -> RuntimeManifest:
        # Python's keyword expansion and the generated constructor already reject
        # non-mappings, missing fields and unknown fields. Do not copy that schema.
        record = cls(**json.loads(path.read_text(encoding="utf-8")))
        for name, value in asdict(record).items():
            if not isinstance(value, str) or not value:
                raise ValueError(f"{path}: {name} must be a nonempty string")
        return record

    def write(self, path: Path) -> None:
        with path.open("x", encoding="utf-8") as output:
            output.write(self.to_json() + "\n")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@dataclass(frozen=True)
class RuntimeRef:
    """A pinned runtime directory, never the moving current symlink."""

    root: Path
    manifest_filename: ClassVar[str] = "nra-runtime.json"
    environment_filename: ClassVar[str] = "environment.json"

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", self.root.resolve(strict=True))

    @classmethod
    def running(cls) -> RuntimeRef:
        # A venv's executable may itself be a symlink to a shared base Python.
        # Its prefix, not that executable's realpath, owns the installed package.
        return cls(Path(sys.prefix).resolve())

    @property
    def python(self) -> Path:
        return self.script("python")

    @staticmethod
    def script_path(name: str) -> Path:
        if Path(name).parts != (name,) or name == "..":
            raise ValueError(f"Expected a script name, got {name!r}")
        return Path("bin") / name

    def script(self, name: str) -> Path:
        return self.root / self.script_path(name)

    @property
    def manifest_path(self) -> Path:
        return self.root / self.manifest_filename

    @property
    def environment_path(self) -> Path:
        return self.root / self.environment_filename

    @cached_property
    def manifest(self) -> RuntimeManifest:
        return RuntimeManifest.read(self.manifest_path)

    @cached_property
    def distribution(self) -> Distribution:
        """Read this runtime's installed metadata, not the caller's environment."""
        sites = tuple((self.root / "lib").glob("python*/site-packages"))
        candidates = tuple(
            item for item in distributions(path=[str(site) for site in sites])
            if item.metadata["Name"] == self.manifest.package
        )
        if len(candidates) != 1:
            raise ValueError(f"{self.root}: expected one {self.manifest.package} distribution")
        return candidates[0]

    @property
    def skills(self) -> Path:
        return self.root / "skills"

    @staticmethod
    def locate_skills(package: Distribution) -> Path:
        return Path(str(package.locate_file(Path(*__package__.split('.')) / "skills")))

    @property
    def package_skills(self) -> Path:
        return self.locate_skills(self.distribution)

    @cached_property
    def command_names(self) -> tuple[str, ...]:
        return tuple(
            entry.name for entry in self.distribution.entry_points
            if entry.group == "console_scripts"
        )


class ProjectObservationConstructor[T](Protocol):
    """The observing process supplies its record without becoming an NRA dependency."""

    def __call__(self, *, repository: str, revision: str, prefix: Path) -> T: ...


def observe[T](record_type: ProjectObservationConstructor[T]) -> T:
    """Read this installed NRA's identity into the observer's own record."""
    runtime = RuntimeRef.running()
    if not Path(__file__).resolve(strict=True).is_relative_to(runtime.root):
        raise ValueError(f"NRA's runtime provider was imported outside {runtime.root}")
    manifest = runtime.manifest
    return record_type(
        repository=manifest.repository, revision=manifest.revision, prefix=runtime.root,
    )


class _HomePath:
    """An instance path whose suffix is its declaration name."""

    name: str

    def __set_name__(self, owner: type[RuntimeLayout], name: str) -> None:
        self.name = name

    @overload
    def __get__(self, instance: None, owner: type[RuntimeLayout]) -> _HomePath: ...

    @overload
    def __get__(
        self, instance: RuntimeLayout, owner: type[RuntimeLayout] | None = None,
    ) -> Path: ...

    def __get__(
        self, instance: RuntimeLayout | None, owner: type[RuntimeLayout] | None = None,
    ) -> Path | _HomePath:
        if instance is None:
            return self
        return instance.home / self.name


@dataclass(frozen=True)
class RuntimeLayout:
    """One current pointer and its immutable builds; no runtime retirement."""

    home: Path
    launcher_dir: Path
    application_name: ClassVar[str] = "nominal-refactor-advisor"

    @classmethod
    def default(cls) -> RuntimeLayout:
        local = Path.home() / ".local"
        return cls(local / "share" / cls.application_name, local / "bin")

    runtimes: ClassVar[_HomePath] = _HomePath()
    current: ClassVar[_HomePath] = _HomePath()
    operations: ClassVar[_HomePath] = _HomePath()
    admissions: ClassVar[_HomePath] = _HomePath()
    writer_lock: ClassVar[_HomePath] = _HomePath()
    updates: ClassVar[_HomePath] = _HomePath()

    @contextmanager
    def writing(self) -> Iterator[RuntimeWrite]:
        """One host writer owns build, validation and activation together."""
        self.home.mkdir(parents=True, exist_ok=True)
        with self.writer_lock.open('a+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield RuntimeWrite(self, stream)
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def command(self, name: str) -> Path:
        return self.current / RuntimeRef.script_path(name)

    def current_ref(self) -> RuntimeRef:
        root = self.current.resolve(strict=True)
        if not root.is_relative_to(self.runtimes.resolve(strict=True)):
            raise ValueError(f"{self.current} points outside {self.runtimes}")
        ref = RuntimeRef(root)
        ref.manifest
        return ref


@dataclass(frozen=True)
class RuntimeWrite:
    """A live publication transaction, invalid after its lock scope closes."""

    layout: RuntimeLayout
    stream: BinaryIO

    def require(self, layout: RuntimeLayout) -> None:
        if self.layout != layout or self.stream.closed:
            raise RuntimeError('Runtime publication needs this layout\'s live writer transaction')
