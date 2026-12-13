"""Importable Python module identity derived from source paths."""

from __future__ import annotations

import keyword
import tomllib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.util import resolve_name
from functools import cached_property, lru_cache
from os.path import abspath
from pathlib import Path, PurePath

from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_identity import (
    PACKAGE_INIT_FILE_NAME,
    SourceFileIdentity,
    source_path_is_package_init,
)
from nominal_refactor_advisor.value_graph import StoredDataclassState


class PythonImportNamespace(ABC):
    """Import names and relative-import scope, without a source checkout path."""

    import_name: str

    @property
    @abstractmethod
    def package_name(self) -> str:
        """The package against which this module's relative imports resolve."""

    def resolve_import_from_module(
        self,
        *,
        imported_module: str | None,
        level: int,
    ) -> str | None:
        """Use Python's package-boundary rules without importing analysed modules."""
        if level == 0:
            return imported_module
        try:
            return resolve_name(
                "." * level + (imported_module or ""), self.package_name
            )
        except ImportError:
            return None


@dataclass(frozen=True)
class PythonModulePathIdentity(
    StoredDataclassState, PythonImportNamespace, SourceFileIdentity
):
    """Module import identity derived from one source path and analysis root."""

    path: Path
    import_name: str

    @classmethod
    def from_retained_name(
        cls, path: Path, import_name: str,
    ) -> PythonModulePathIdentity:
        """Keep a captured import name without rediscovering live path geometry."""

        return cls(path=path, import_name=import_name)

    @classmethod
    def from_compiler_path(
        cls, path: Path, import_name: str,
    ) -> PythonModulePathIdentity:
        """Decode a compiler provider's native or PEP 561 stub-package path."""
        stub_identity = PythonStubPackageModulePathIdentity(path=path, import_name=import_name)
        relative = stub_identity.declared_source_relative_path
        if (
            path.suffix == ".pyi"
            and stub_identity.resolved_path.parts[-len(relative.parts):] == relative.parts
        ):
            return stub_identity
        return cls(path=path, import_name=import_name)

    @classmethod
    def from_path(
        cls,
        path: Path,
        analysis_root: Path,
    ) -> PythonModulePathIdentity:
        import_root = cls.import_root(path, analysis_root)
        return cls.from_import_root(path, import_root)

    @classmethod
    def from_import_root(
        cls,
        path: Path,
        import_root: Path,
    ) -> PythonModulePathIdentity:
        # Import names follow the declared directory entry, not a symlink's target.
        relative = Path(abspath(path)).relative_to(Path(abspath(import_root)))
        return cls(path=path, import_name=cls.import_name_of(relative))

    @staticmethod
    def import_name_of(relative: PurePath) -> str:
        """The dotted module name of a source path relative to its import root;
        a package's `__init__.py` names the package."""

        module_parts = relative.with_suffix("").parts
        if source_path_is_package_init(relative):
            module_parts = module_parts[:-1]
        return ".".join(module_parts) if module_parts else "__init__"

    @classmethod
    def from_source_path(cls, path: Path) -> PythonModulePathIdentity:
        """Derive context-free identity when no parsed project declarations exist."""

        import_root = Path(path.anchor) if path.anchor else Path.cwd()
        return cls.from_import_root(path, import_root)

    @property
    def package_parts(self) -> tuple[str, ...]:
        """The package this module's relative imports resolve in: itself for a
        package's `__init__.py`, its parent package otherwise; empty at top level."""

        parts = tuple(self.import_name.split("."))
        return parts if self.is_package_init else parts[:-1]

    @property
    def package_name(self) -> str:
        return ".".join(self.package_parts)

    @staticmethod
    def analysis_root_for_scan_root(root: Path) -> Path:
        is_file_root = root.is_file() or (not root.exists() and root.suffix == ".py")
        return root.parent if is_file_root else root

    @staticmethod
    def import_root(path: Path, analysis_root: Path) -> Path:
        """Use the outer edge of the source package as import-name authority. A file
        in no package is named from the scan root, unless a directory on the way
        is no valid name part (`.github`): no dotted name passes it, so the root
        is the deepest such directory."""

        return _directory_import_root(path.parent, analysis_root)

    @property
    def declared_source_relative_path(self) -> Path:
        if self.is_package_init:
            module_parts = tuple(self.import_name.split("."))
            if module_parts == ("__init__",):
                return Path(self.path.name)
            return Path(*module_parts, self.path.name)
        stem = self.path.stem
        if "." in stem:
            if self.import_name == stem:
                return Path(self.path.name)
            suffix = f".{stem}"
            if self.import_name.endswith(suffix):
                prefix = self.import_name[: -len(suffix)]
                return Path(*prefix.split("."), self.path.name)
        module_parts = tuple(self.import_name.split("."))
        return Path(*module_parts[:-1], f"{module_parts[-1]}{self.path.suffix}")

    @cached_property
    def resolved_path(self) -> Path:
        return self.path.resolve()

    @cached_property
    def declared_import_root(self) -> Path:
        import_root = Path(abspath(self.path))
        for _part in self.declared_source_relative_path.parts:
            import_root = import_root.parent
        if (
            import_root / self.declared_source_relative_path
        ).resolve() != self.resolved_path:
            raise ValueError(
                f"Module name {self.import_name!r} does not describe {self.path}"
            )
        return import_root

    @cached_property
    def declared_resolved_path(self) -> Path:
        """The file the module name places under its import root, resolved."""

        _ = self.declared_import_root
        return self.resolved_path

    @property
    def is_importable(self) -> bool:
        return python_module_name_is_importable(self.import_name)


class PythonStubPackageModulePathIdentity(PythonModulePathIdentity):
    """A PEP 561 provider whose top-level physical package ends in ``-stubs``."""

    @property
    def declared_source_relative_path(self) -> Path:
        relative = super().declared_source_relative_path
        return Path(f"{relative.parts[0]}-stubs", *relative.parts[1:])


_PROJECT_ROOT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git")


@ScanCache.cached
def _directory_import_root(package_directory: Path, analysis_root: Path) -> Path:
    cursor = package_directory
    import_root: Path | None = None
    while (cursor / PACKAGE_INIT_FILE_NAME).is_file():
        import_root = cursor.parent
        cursor = cursor.parent
    if import_root is not None:
        return _namespace_package_import_root(import_root)
    try:
        parts = Path(abspath(package_directory)).relative_to(
            Path(abspath(analysis_root))
        ).parts
    except ValueError:
        return analysis_root
    unnameable = [
        index for index, part in enumerate(parts) if not python_module_name_is_importable(part)
    ]
    if unnameable:
        return analysis_root.joinpath(*parts[: unnameable[-1] + 1])
    return _namespace_package_import_root(analysis_root)


def _is_project_root(directory: Path) -> bool:
    return any((directory / marker).exists() for marker in _PROJECT_ROOT_MARKERS)


@lru_cache(maxsize=256)
def _declared_package_container_roots(project_root: Path) -> frozenset[Path]:
    """Non-namespace source containers declared by `project_root/pyproject.toml`
    (for example `src/` or `scripts/` from `[tool.setuptools.package-dir]` or
    `[tool.setuptools.packages.find].where`)."""

    pyproject_path = project_root / "pyproject.toml"
    if not pyproject_path.is_file():
        return frozenset()
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return frozenset()
    roots: set[Path] = set()
    match data:
        case {"tool": {"setuptools": {**setuptools_cfg}}}:
            match setuptools_cfg.get("packages"):
                case {"find": {"where": [*where_entries]}}:
                    for entry in where_entries:
                        match entry:
                            case str() if entry:
                                roots.add((project_root / entry).resolve())
            match setuptools_cfg.get("package-dir"):
                case {**package_dir}:
                    for pkg_name, rel_dir in package_dir.items():
                        match rel_dir:
                            case str() if rel_dir:
                                target = (project_root / rel_dir).resolve()
                                if pkg_name == "":
                                    roots.add(target)
                                elif target != project_root:
                                    roots.add(target.parent)
    return frozenset(roots)


def _namespace_package_import_root(analysis_root: Path) -> Path:
    """When `analysis_root` is a PEP 420 namespace package (no `__init__.py`)
    nested under a project root (`pyproject.toml` / `setup.py` / `setup.cfg` /
    `.git`, optionally via `src/`), return the project's import root so modules
    keep their full dotted names (`pkg.mod`, not `mod`) during single-file,
    subpackage, or regular-subpackage-under-namespace-package scans."""

    resolved = analysis_root.resolve()
    if _is_project_root(resolved) or (
        resolved.name == "src" and _is_project_root(resolved.parent)
    ):
        return analysis_root
    cursor = resolved
    while cursor != cursor.parent:
        if not python_module_name_is_importable(cursor.name):
            return analysis_root
        parent = cursor.parent
        if parent.name == "src" and _is_project_root(parent.parent):
            return parent
        if _is_project_root(parent):
            declared_roots = _declared_package_container_roots(parent)
            if resolved in declared_roots:
                return analysis_root
            return parent
        cursor = parent
    return analysis_root


def python_module_name_is_importable(module_name: str) -> bool:
    """Return whether a dotted source identity is valid Python import syntax."""

    parts = module_name.split(".")
    return bool(
        parts
        and all(part.isidentifier() and not keyword.iskeyword(part) for part in parts)
    )
