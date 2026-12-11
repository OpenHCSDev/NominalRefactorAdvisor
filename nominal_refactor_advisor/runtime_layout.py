"""NRA's independent runtime paths and immutable build identity.

This module uses only the standard library so launchers and helper selection can
read the same identity without importing the analysis engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from functools import cached_property
from importlib.metadata import Distribution, distributions
import json
from pathlib import Path
import sys
from typing import ClassVar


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
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected a runtime manifest object")
        names = {field.name for field in fields(cls)}
        if set(raw) != names:
            raise ValueError(f"{path}: runtime manifest fields differ from {sorted(names)}")
        values: dict[str, str] = {}
        for name in names:
            value = raw[name]
            if not isinstance(value, str) or not value:
                raise ValueError(f"{path}: {name} must be a nonempty string")
            values[name] = value
        return cls(**values)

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

    def script(self, name: str) -> Path:
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError(f"Expected a script name, got {name!r}")
        return self.root / "bin" / name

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

    @cached_property
    def command_names(self) -> tuple[str, ...]:
        return tuple(
            entry.name for entry in self.distribution.entry_points
            if entry.group == "console_scripts"
        )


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

    @property
    def runtimes(self) -> Path:
        return self.home / "runtimes"

    @property
    def current(self) -> Path:
        return self.home / "current"

    def current_ref(self) -> RuntimeRef:
        root = self.current.resolve(strict=True)
        if not root.is_relative_to(self.runtimes.resolve(strict=True)):
            raise ValueError(f"{self.current} points outside {self.runtimes}")
        ref = RuntimeRef(root)
        ref.manifest
        return ref
