"""Modules outside the scan, read from their installed source and never run."""

from __future__ import annotations

import ast
import os
import sys
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from nominal_refactor_advisor.sdk_environment import ACTIVE_VIRTUAL_ENV
from functools import lru_cache
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from typing import ClassVar, TypeVar, cast

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    SourceModule,
)
from nominal_refactor_advisor.cache_paths import (
    ParseCacheDirectory,
    advisor_cache_layout,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.source_identity import (
    PACKAGE_INIT_FILE_NAME,
    STUB_SUFFIX,
    source_path_is_package_init,
)
from nominal_refactor_advisor.sdk_environment import current_virtual_env


ItemT = TypeVar("ItemT")


class InstalledModule:
    """A module outside the scan, read from its installed source and never run.

    The analysing interpreter's import path locates it (`PathFinder`, which
    executes no package). A `.py` source is read; a module with none, an
    extension module, is read from the `.pyi` stub installed beside it, which
    states its classes, their bases and their members as its author declares
    them (PySide6's `QtWidgets.abi3.so` beside `QtWidgets.pyi`). A stub holds no
    bodies and no creation code: it says what a class is, never what creating
    it runs. A module that has both is read from its `.py`; the stub beside it is
    read only for what the `.py` leaves to run time (`stub=True`: Textual's
    `widgets/__init__.py` binds its widgets in `__getattr__` and states them in
    `widgets/__init__.pyi`). Its collected families
    are kept in the running scan's family cache, keyed like a scanned module's
    by path, source signature and family schema, so a warm scan reads them
    instead of parsing the installed source again.
    """

    _family_cache_dir: ClassVar[ContextVar[Path | None]] = ContextVar(
        "installed_module_family_cache_dir", default=None
    )
    _family_cache_dir_explicit: ClassVar[ContextVar[bool]] = ContextVar(
        "installed_module_family_cache_dir_explicit", default=False
    )
    _repo_root: ClassVar[ContextVar[Path | None]] = ContextVar(
        "installed_module_repo_root", default=None
    )
    _virtual_env: ClassVar[ContextVar[str | None]] = ACTIVE_VIRTUAL_ENV
    _family_items_cache: ClassVar[
        dict[
            tuple[str, type[CollectedFamily[object]], bool, Path | None, str | None, Path | None],
            tuple[object, ...] | None,
        ]
    ] = {}

    @classmethod
    def _default_family_cache_dir(cls) -> Path | None:
        return ParseCacheDirectory(
            parse_cache_dir=advisor_cache_layout.parse_cache_dir(),
            use_parse_cache=True,
        ).collected_family_cache_dir

    @classmethod
    def current_repo_root(cls) -> Path | None:
        return cls._repo_root.get()

    @classmethod
    def current_virtual_env(cls) -> str | None:
        return current_virtual_env()

    @classmethod
    @contextmanager
    def with_virtual_env(cls, virtual_env: str | None) -> Iterator[None]:
        """Use `virtual_env`'s site-packages for external module lookup within this scope."""

        token = cls._virtual_env.set(virtual_env)
        try:
            yield
        finally:
            cls._virtual_env.reset(token)

    @classmethod
    def current_family_cache_dir(cls) -> Path | None:
        if cls._family_cache_dir_explicit.get():
            return cls._family_cache_dir.get()
        return cls._default_family_cache_dir()

    @classmethod
    @contextmanager
    def cached_in(
        cls,
        family_cache_dir: Path | None,
        *,
        scanned: Path,
    ) -> Iterator[None]:
        """Keep installed modules' collected families in this cache while a scan of `scanned` runs."""

        cache_token = cls._family_cache_dir.set(family_cache_dir)
        explicit_token = cls._family_cache_dir_explicit.set(True)
        root_token = cls._repo_root.set(DeclaredRoot.enclosing_repo_root(scanned))
        try:
            yield
        finally:
            cls._repo_root.reset(root_token)
            cls._family_cache_dir_explicit.reset(explicit_token)
            cls._family_cache_dir.reset(cache_token)

    @classmethod
    def cached_for_parse_cache(
        cls,
        *,
        parse_cache_dir: Path | None,
        use_parse_cache: bool,
        scanned: Path | None,
    ) -> AbstractContextManager[None]:
        """Use the collected-family cache directory derived from `parse_cache_dir` when unset."""

        effective_parse_cache_dir = (
            parse_cache_dir
            if parse_cache_dir is not None or not use_parse_cache
            else advisor_cache_layout.parse_cache_dir()
        )
        family_cache_dir = ParseCacheDirectory(
            parse_cache_dir=effective_parse_cache_dir,
            use_parse_cache=use_parse_cache,
        ).collected_family_cache_dir
        return cls.cached_if_unset(family_cache_dir, scanned=scanned)

    @classmethod
    @contextmanager
    def in_repo(
        cls,
        scanned: Path,
    ) -> Iterator[None]:
        """Resolve external modules through the repository enclosing `scanned` when unset,
        preserving the configured or default collected-family cache directory."""

        if cls._repo_root.get() is not None:
            yield
            return
        repo_root = DeclaredRoot.enclosing_repo_root(scanned)
        if repo_root is None:
            yield
            return
        root_token = cls._repo_root.set(repo_root)
        try:
            yield
        finally:
            cls._repo_root.reset(root_token)

    @classmethod
    @contextmanager
    def cached_if_unset(
        cls,
        family_cache_dir: Path | None,
        *,
        scanned: Path | None = None,
    ) -> Iterator[None]:
        """Use `family_cache_dir` (and the repository enclosing `scanned`) for external modules when unset."""

        set_cache = not cls._family_cache_dir_explicit.get()
        repo_root = (
            DeclaredRoot.enclosing_repo_root(scanned)
            if scanned is not None and cls._repo_root.get() is None
            else None
        )
        set_root = repo_root is not None
        if not set_cache and not set_root:
            yield
            return
        cache_token = cls._family_cache_dir.set(family_cache_dir) if set_cache else None
        explicit_token = cls._family_cache_dir_explicit.set(True) if set_cache else None
        root_token = cls._repo_root.set(repo_root) if set_root else None
        try:
            yield
        finally:
            if root_token is not None:
                cls._repo_root.reset(root_token)
            if explicit_token is not None:
                cls._family_cache_dir_explicit.reset(explicit_token)
            if cache_token is not None:
                cls._family_cache_dir.reset(cache_token)

    @staticmethod
    def _loaded_module_source_path(module_name: str) -> Path | None:
        """The `.py` or `.pyi` file of a module already loaded in `sys.modules`
        (e.g. stdlib aliases like `collections.abc` -> `_collections_abc.py` and
        `os.path` -> `posixpath.py` that have no file at their dotted path).
        Never imports or executes any module."""

        loaded = sys.modules.get(module_name)
        if loaded is None:
            return None
        raw = getattr(loaded, "__file__", None)
        if not isinstance(raw, str):
            return None
        path = Path(raw)
        if path.suffix in (".py", STUB_SUFFIX) and path.is_file():
            return path
        sibling_stub = path.with_name(f"{module_name.rpartition('.')[2]}{STUB_SUFFIX}")
        if sibling_stub.is_file():
            return sibling_stub
        return None

    @staticmethod
    @lru_cache(maxsize=32)
    def _linked_worktree_main_root(repo_root: Path) -> Path | None:
        git_entry = repo_root / ".git"
        if not git_entry.is_file():
            return None
        try:
            header = git_entry.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not header.startswith("gitdir:"):
            return None
        raw_gitdir = Path(header.partition(":")[2].strip())
        gitdir = raw_gitdir if raw_gitdir.is_absolute() else (repo_root / raw_gitdir).resolve()
        commondir_file = gitdir / "commondir"
        if not commondir_file.is_file():
            return None
        try:
            raw_common = Path(commondir_file.read_text(encoding="utf-8").strip())
        except OSError:
            return None
        common_git = raw_common if raw_common.is_absolute() else (gitdir / raw_common).resolve()
        return common_git.parent if common_git.name == ".git" else None

    @staticmethod
    def _collect_site_packages(lib_dirs: Iterable[Path]) -> tuple[str, ...]:
        found: list[str] = []
        seen: set[str] = set()
        for lib_dir in lib_dirs:
            if not lib_dir.is_dir():
                continue
            for site_packages in sorted(lib_dir.glob("python*/site-packages"), reverse=True):
                if not site_packages.is_dir():
                    continue
                for directory in (site_packages, *InstalledModule._pth_directories(site_packages)):
                    text = str(directory)
                    if text not in seen:
                        seen.add(text)
                        found.append(text)
        return tuple(found)

    @staticmethod
    @lru_cache(maxsize=32)
    def _repo_venv_site_packages(repo_root: Path) -> tuple[str, ...]:
        roots = [repo_root]
        main_root = InstalledModule._linked_worktree_main_root(repo_root)
        if main_root is not None and main_root != repo_root:
            roots.append(main_root)
        lib_dirs = tuple(
            root / venv_name / "lib"
            for root in roots
            for venv_name in (".venv", "venv")
        )
        return InstalledModule._collect_site_packages(lib_dirs)

    @staticmethod
    def _pth_directories(site_packages: Path) -> Iterator[Path]:
        """The directories a site-packages' `.pth` files add to the import path, as
        `site.addpackage` reads them but without running their `import` lines: an
        editable install (`_editable_impl_agent_comms.pth` naming `…/src`) is only
        such a line, so `PathFinder` over site-packages alone never reaches it."""

        for pth in sorted(site_packages.glob("*.pth")):
            for line in pth.read_text(encoding="utf-8", errors="replace").splitlines():
                entry = line.strip()
                if not entry or entry.startswith(("#", "import ", "import\t")):
                    continue
                directory = site_packages / entry
                if directory.is_dir():
                    yield directory.resolve()

    @staticmethod
    @lru_cache(maxsize=16)
    def _virtual_env_site_packages(virtual_env: str) -> tuple[str, ...]:
        return InstalledModule._collect_site_packages((Path(virtual_env) / "lib",))

    @staticmethod
    @lru_cache(maxsize=1)
    def _user_site_packages() -> tuple[str, ...]:
        return InstalledModule._collect_site_packages((Path.home() / ".local" / "lib",))

    @staticmethod
    def _spec_has_location(spec: ModuleSpec) -> bool:
        return spec.origin is not None or bool(spec.submodule_search_locations)

    @staticmethod
    def _find_package_spec(
        package_name: str,
        venv_paths: tuple[str, ...],
        *,
        is_stdlib: bool,
    ) -> ModuleSpec | None:
        if not is_stdlib:
            if venv_paths:
                spec = PathFinder.find_spec(package_name, venv_paths)
                if spec is not None and InstalledModule._spec_has_location(spec):
                    return spec
            active_venv = InstalledModule.current_virtual_env()
            if active_venv:
                active_paths = InstalledModule._virtual_env_site_packages(active_venv)
                if active_paths:
                    spec = PathFinder.find_spec(package_name, active_paths)
                    if spec is not None and InstalledModule._spec_has_location(spec):
                        return spec
        spec = PathFinder.find_spec(package_name)
        if spec is not None and InstalledModule._spec_has_location(spec):
            return spec
        if not is_stdlib:
            user_paths = InstalledModule._user_site_packages()
            if user_paths:
                user_spec = PathFinder.find_spec(package_name, user_paths)
                if user_spec is not None and InstalledModule._spec_has_location(user_spec):
                    return user_spec
        return None

    @staticmethod
    def _resolve_under_spec(spec: ModuleSpec, top: str, rest: list[str]) -> Path | None:
        found = None if spec.origin is None else Path(spec.origin)
        locations = [Path(location) for location in spec.submodule_search_locations or ()]
        stub_init_name = f"__init__{STUB_SUFFIX}"
        for part in rest:
            found = next(
                (
                    candidate
                    for location in locations
                    for candidate in (
                        location / part / PACKAGE_INIT_FILE_NAME,
                        location / part / stub_init_name,
                        location / f"{part}.py",
                        location / f"{part}{STUB_SUFFIX}",
                    )
                    if candidate.is_file()
                ),
                None,
            )
            if found is None:
                return None
            locations = (
                [found.parent]
                if source_path_is_package_init(found) or found.name == stub_init_name
                else []
            )
        if found is None and locations:
            found = next(
                (
                    candidate
                    for location in locations
                    for candidate in (location / stub_init_name,)
                    if candidate.is_file()
                ),
                None,
            )
        if found is None:
            return None
        if found.suffix in (".py", STUB_SUFFIX):
            return found
        if not rest:
            sibling_stub = found.with_name(f"{top}{STUB_SUFFIX}")
            if sibling_stub.is_file():
                return sibling_stub
        return None

    @staticmethod
    def source_path(module_name: str, repo_root: Path | None = None) -> Path | None:
        """The file a module name selects: a sibling package inside the enclosing
        repository root (for non-stdlib names), or the top package (or its PEP 561
        `-stubs` package) through `PathFinder`, each submodule under its package's
        directories. A `.py` file, or the `.pyi` stub of a module that has no `.py`."""

        top, *rest = module_name.split(".")
        raw_root = repo_root if repo_root is not None else InstalledModule._repo_root.get()
        effective_root = (
            None if raw_root is None else DeclaredRoot.enclosing_repo_root(raw_root)
        )
        is_stdlib = top in sys.stdlib_module_names
        venv_paths: tuple[str, ...] = ()
        if not is_stdlib and effective_root is not None:
            sibling = DeclaredRoot.module_file(effective_root, module_name)
            if sibling is not None:
                return sibling
            venv_paths = InstalledModule._repo_venv_site_packages(effective_root)
        spec = InstalledModule._find_package_spec(top, venv_paths, is_stdlib=is_stdlib)
        if spec is not None:
            resolved = InstalledModule._resolve_under_spec(spec, top, rest)
            if resolved is not None:
                return resolved
        if not is_stdlib:
            stub_spec = InstalledModule._find_package_spec(
                f"{top}-stubs", venv_paths, is_stdlib=False
            )
            if stub_spec is not None:
                resolved_stub = InstalledModule._resolve_under_spec(stub_spec, top, rest)
                if resolved_stub is not None:
                    return resolved_stub
        return InstalledModule._loaded_module_source_path(module_name)

    @staticmethod
    def stub_path(module_name: str, repo_root: Path | None = None) -> Path | None:
        """The stub beside a module's `.py` source; None for a module that has no
        `.py` (its stub is its source) or no stub."""

        path = InstalledModule.source_path(module_name, repo_root=repo_root)
        if path is None or path.suffix == STUB_SUFFIX:
            return None
        stub = path.with_suffix(STUB_SUFFIX)
        return stub if stub.is_file() else None

    @staticmethod
    @lru_cache(maxsize=128)
    def _located_source(
        module_name: str, stub: bool, repo_root: Path | None, virtual_env: str | None
    ) -> tuple[Path, str] | None:
        with InstalledModule.with_virtual_env(virtual_env):
            path = (
                InstalledModule.stub_path(module_name, repo_root=repo_root)
                if stub
                else InstalledModule.source_path(module_name, repo_root=repo_root)
            )
        return None if path is None else (path, path.read_text())

    @staticmethod
    def located_source(
        module_name: str, stub: bool = False, repo_root: Path | None = None
    ) -> tuple[Path, str] | None:
        """The installed or sibling-repo file and its text, or None when it has none."""

        raw_root = repo_root if repo_root is not None else InstalledModule._repo_root.get()
        effective_root = (
            None if raw_root is None else DeclaredRoot.enclosing_repo_root(raw_root)
        )
        return InstalledModule._located_source(
            module_name, stub, effective_root, InstalledModule.current_virtual_env()
        )

    @staticmethod
    def parse_located(
        path: Path, module_name: str, source: str
    ) -> ParsedModule | None:
        """Parse one located external source transiently without retaining its AST."""

        try:
            module = ast.parse(source, filename=str(path))
        except SyntaxError:
            return None
        return SourceModule.from_path_identity(
            PythonModulePathIdentity(path=path, import_name=module_name),
            source,
        ).parsed_module(module)

    @classmethod
    def family_items(
        cls,
        module_name: str,
        family: type[CollectedFamily[ItemT]],
        stub: bool = False,
        repo_root: Path | None = None,
    ) -> tuple[ItemT, ...] | None:
        """One family's items for the module: the scan's family cache holds them,
        or they are collected from the parsed source and stored there."""

        effective_root = repo_root if repo_root is not None else cls._repo_root.get()
        active_venv = cls.current_virtual_env()
        cache_dir = cls.current_family_cache_dir()
        cache_key = (
            module_name,
            cast(type[CollectedFamily[object]], family),
            stub,
            effective_root,
            active_venv,
            cache_dir,
        )
        if cache_key in cls._family_items_cache:
            return cast(tuple[ItemT, ...] | None, cls._family_items_cache[cache_key])
        located = cls.located_source(module_name, stub, repo_root=effective_root)
        if located is None:
            cls._family_items_cache[cache_key] = None
            return None
        path, source = located
        context = CollectedFamilyCacheContext.from_source(
            path=path,
            module_name=module_name,
            source=source,
            family_cache_dir=cache_dir,
        )
        cached = context.load_items(family)
        if cached is not None:
            cls._family_items_cache[cache_key] = cast(tuple[object, ...], cached)
            return cached
        parsed = cls.parse_located(path, module_name, source)
        if parsed is None:
            cls._family_items_cache[cache_key] = None
            return None
        items = tuple(family.collect(parsed))
        context.store_items(family, items)
        cls._family_items_cache[cache_key] = cast(tuple[object, ...], items)
        return items

    @staticmethod
    @lru_cache(maxsize=64)
    def _parsed(
        module_name: str, stub: bool, repo_root: Path | None, virtual_env: str | None
    ) -> ParsedModule | None:
        located = InstalledModule._located_source(module_name, stub, repo_root, virtual_env)
        if located is None:
            return None
        path, source = located
        return InstalledModule.parse_located(path, module_name, source)

    @staticmethod
    def parsed(
        module_name: str, stub: bool = False, repo_root: Path | None = None
    ) -> ParsedModule | None:
        """The module parsed from its installed or sibling-repo source, or None."""

        effective_root = repo_root if repo_root is not None else InstalledModule._repo_root.get()
        return InstalledModule._parsed(
            module_name, stub, effective_root, InstalledModule.current_virtual_env()
        )

    @staticmethod
    def is_stub_c_extension_metaclass_alias(alias_name: str, module_name: str) -> bool:
        """Whether `alias_name` in `module_name` is a module-level alias
        `Alias = type(ExtClass)` whose target is imported from a stub-only
        C-extension module (e.g. `_QtMetaclass = type(QObject)` -> `Shiboken.ObjectType`)."""

        parsed = InstalledModule.parsed(module_name)
        if parsed is None:
            return False
        target_name: str | None = None
        for stmt in parsed.module.body:
            match stmt:
                case ast.Assign(
                    targets=[ast.Name(id=lhs)],
                    value=ast.Call(
                        func=ast.Name(id="type"),
                        args=[ast.Name(id=rhs)],
                        keywords=[],
                    ),
                ) if lhs == alias_name:
                    target_name = rhs
                    break
        if target_name is None:
            return False
        imported_module: str | None = None
        for stmt in parsed.module.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                for alias in stmt.names:
                    bound = alias.asname or alias.name
                    if bound == target_name:
                        imported_module = stmt.module
                        break
            if imported_module is not None:
                break
        if imported_module is None:
            return False
        source = InstalledModule.source_path(imported_module)
        return source is not None and source.suffix == STUB_SUFFIX

    @classmethod
    def clear_caches(cls) -> int:
        """Clear all process-wide installed-module lookup and parse caches."""

        evicted = (
            cls._linked_worktree_main_root.cache_info().currsize
            + cls._repo_venv_site_packages.cache_info().currsize
            + cls._virtual_env_site_packages.cache_info().currsize
            + cls._located_source.cache_info().currsize
            + cls._parsed.cache_info().currsize
            + len(cls._family_items_cache)
        )
        cls._linked_worktree_main_root.cache_clear()
        cls._repo_venv_site_packages.cache_clear()
        cls._virtual_env_site_packages.cache_clear()
        cls._located_source.cache_clear()
        cls._parsed.cache_clear()
        cls._family_items_cache.clear()
        return evicted


ResidentRepoStore.register_clearable(InstalledModule.clear_caches)
