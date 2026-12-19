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
import os
from pathlib import Path
import pwd
import shutil
import sys
import time
from typing import BinaryIO, ClassVar, overload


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

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def build_source(self) -> Path:
        return self.artifacts / "source"

    @cached_property
    def manifest(self) -> RuntimeManifest:
        try:
            return RuntimeManifest.read(self.manifest_path)
        except FileNotFoundError as error:
            error.add_note(
                "NRA heavy execution needs this runtime manifest. "
                "Use the published nra launcher. For checkout code, use "
                "`nra --from CHECKOUT ...` instead of setting PYTHONPATH on "
                "another application's Python."
            )
            raise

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

    @staticmethod
    def actual_user_home() -> Path:
        """The OS account home, independent of a caller's HOME override."""
        return Path(pwd.getpwuid(os.getuid()).pw_dir)

    @classmethod
    def from_home(cls, home: Path) -> RuntimeLayout:
        local = home / ".local"
        return cls(local / "share" / cls.application_name, local / "bin")

    @classmethod
    def host_default(cls) -> RuntimeLayout:
        """One shared host-admission namespace for every runtime and shell home."""
        return cls.from_home(cls.actual_user_home())

    @classmethod
    def default(cls) -> RuntimeLayout:
        return cls.from_home(Path.home())

    runtimes: ClassVar[_HomePath] = _HomePath()
    current: ClassVar[_HomePath] = _HomePath()
    operations: ClassVar[_HomePath] = _HomePath()
    admissions: ClassVar[_HomePath] = _HomePath()
    writer_lock: ClassVar[_HomePath] = _HomePath()
    updates: ClassVar[_HomePath] = _HomePath()
    ghost_telemetry: ClassVar[_HomePath] = _HomePath()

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

    def prune_unreferenced_runtimes(
        self,
        writer: RuntimeWrite,
        *,
        keep_newest: int = 2,
        journal_retention_seconds: float = 3600.0,
    ) -> tuple[Path, ...]:
        """Remove retired runtime directories with zero live /proc or journal readers.

        Preserves `current`, the `keep_newest` newest runtimes, the running
        interpreter's own prefix, any runtime referenced by any process in
        `/proc` (`exe`, `cwd`, `maps`, `fd`), any runtime referenced by
        operation journal entries within `journal_retention_seconds` (pass
        `math.inf` to retain all), and any directory containing a nested
        mountpoint. Fails closed (deletes nothing) if `/proc` is absent.
        """
        writer.require(self)
        if not self.runtimes.is_dir():
            return ()
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return ()
        runtimes_root = self.runtimes.resolve(strict=True)
        referenced = _referenced_runtime_names(proc_root, runtimes_root)
        mountpoints = _active_mountpoints(proc_root)
        protected: set[str] = set(referenced)
        protected.update(
            _journal_referenced_runtime_names(
                self.operations,
                runtimes_root,
                max_age_seconds=journal_retention_seconds,
            )
        )
        if self.current.exists():
            try:
                cur_resolved = self.current.resolve(strict=True)
                if cur_resolved.is_relative_to(runtimes_root):
                    protected.add(cur_resolved.relative_to(runtimes_root).parts[0])
            except OSError:
                return ()
        running_prefix = Path(sys.prefix).resolve()
        if running_prefix.is_relative_to(runtimes_root):
            rel_parts = running_prefix.relative_to(runtimes_root).parts
            if rel_parts:
                protected.add(rel_parts[0])
        candidates: list[tuple[int, Path]] = []
        for entry in runtimes_root.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            try:
                mtime_ns = entry.stat().st_mtime_ns
            except OSError:
                continue
            candidates.append((mtime_ns, entry))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _mtime, entry in candidates[: max(keep_newest, 0)]:
            protected.add(entry.name)
        removed: list[Path] = []
        for _mtime, entry in candidates:
            if entry.name in protected:
                continue
            resolved_entry = entry.resolve()
            if not resolved_entry.is_relative_to(runtimes_root) or resolved_entry == runtimes_root:
                continue
            if any(
                mp == resolved_entry or mp.is_relative_to(resolved_entry)
                for mp in mountpoints
            ):
                continue
            try:
                shutil.rmtree(resolved_entry)
            except OSError:
                continue
            removed.append(resolved_entry)
        if removed:
            print(
                f"Pruned {len(removed)} unreferenced NRA runtime(s) under {runtimes_root}",
                file=sys.stderr,
                flush=True,
            )
        return tuple(removed)


def _operation_newest_mtime(operation_dir: Path) -> float | None:
    newest: float | None = None
    for candidate in (operation_dir, operation_dir / "receipt"):
        try:
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        if newest is None or mtime > newest:
            newest = mtime
    return newest


def _journal_referenced_runtime_names(
    operations_root: Path,
    runtimes_root: Path,
    *,
    max_age_seconds: float,
) -> set[str]:
    """Return runtime directory names still referenced by retained operation journals."""
    if not operations_root.is_dir():
        return set()
    now = time.time()
    names: set[str] = set()
    try:
        entries = list(operations_root.iterdir())
    except OSError:
        return names
    for entry in entries:
        if not entry.is_dir():
            continue
        newest = _operation_newest_mtime(entry)
        if newest is None or (now - newest) > max_age_seconds:
            continue
        for link_name in ("runtime", "source"):
            try:
                resolved = (entry / link_name).resolve(strict=True)
            except OSError:
                continue
            if resolved.is_relative_to(runtimes_root):
                rel_parts = resolved.relative_to(runtimes_root).parts
                if rel_parts:
                    names.add(rel_parts[0])
    return names


def _referenced_runtime_names(proc_root: Path, runtimes_root: Path) -> set[str]:
    prefix = f"{runtimes_root}/"
    referenced: set[str] = set()
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return referenced
    for pid in entries:
        if not pid.isdigit():
            continue
        pid_dir = proc_root / pid
        for link_name in ("exe", "cwd"):
            try:
                target = os.readlink(pid_dir / link_name)
            except OSError:
                continue
            if target.startswith(prefix):
                referenced.add(target[len(prefix) :].split("/", 1)[0])
        try:
            maps_text = (pid_dir / "maps").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            maps_text = ""
        if prefix in maps_text:
            for line in maps_text.splitlines():
                idx = line.find(prefix)
                if idx != -1:
                    referenced.add(line[idx + len(prefix) :].split("/", 1)[0])
        try:
            fd_names = os.listdir(pid_dir / "fd")
        except OSError:
            fd_names = []
        for fd_name in fd_names:
            try:
                target = os.readlink(pid_dir / "fd" / fd_name)
            except OSError:
                continue
            if target.startswith(prefix):
                referenced.add(target[len(prefix) :].split("/", 1)[0])
    return referenced


def _active_mountpoints(proc_root: Path) -> tuple[Path, ...]:
    mountinfo = proc_root / "self" / "mountinfo"
    try:
        lines = mountinfo.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ()
    points: list[Path] = []
    for line in lines:
        fields = line.split(" ")
        if len(fields) >= 5:
            points.append(Path(fields[4].replace("\\040", " ")))
    return tuple(points)


@dataclass(frozen=True)
class RuntimeWrite:
    """A live publication transaction, invalid after its lock scope closes."""

    layout: RuntimeLayout
    stream: BinaryIO

    def require(self, layout: RuntimeLayout) -> None:
        if self.layout != layout or self.stream.closed:
            raise RuntimeError('Runtime publication needs this layout\'s live writer transaction')
