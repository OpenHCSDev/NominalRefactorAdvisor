from __future__ import annotations
import ast
import hashlib
import re
import sys
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from nominal_refactor_advisor.sdk_environment import ACTIVE_VIRTUAL_ENV, current_virtual_env
from functools import lru_cache
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from typing import ClassVar, TypeVar, cast
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule, SourceModule
from nominal_refactor_advisor.cache_paths import ParseCacheDirectory, advisor_cache_layout
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME, STUB_SUFFIX, source_path_is_package_init
ItemT = TypeVar('ItemT')

class InstalledModule:
    _family_cache_dir: ClassVar[ContextVar[Path | None]] = ContextVar('installed_module_family_cache_dir', default=None)
    _family_cache_dir_explicit: ClassVar[ContextVar[bool]] = ContextVar('installed_module_family_cache_dir_explicit', default=False)
    _repo_root: ClassVar[ContextVar[Path | None]] = ContextVar('installed_module_repo_root', default=None)
    _virtual_env: ClassVar[ContextVar[str | None]] = ACTIVE_VIRTUAL_ENV
    _family_items_cache: ClassVar[dict[tuple[str, type[CollectedFamily[object]], bool, Path | None, str | None, Path | None], tuple[object, ...] | None]] = {}
    @classmethod
    def current_repo_root(cls) -> Path | None: return cls._repo_root.get()
    @classmethod
    def current_virtual_env(cls) -> str | None: return current_virtual_env()
    @classmethod
    @contextmanager
    def with_virtual_env(cls, virtual_env: str | None) -> Iterator[None]:
        token = cls._virtual_env.set(virtual_env)
        try: yield
        finally: cls._virtual_env.reset(token)
    @classmethod
    def current_family_cache_dir(cls) -> Path | None: return cls._family_cache_dir.get() if cls._family_cache_dir_explicit.get() else ParseCacheDirectory(parse_cache_dir=advisor_cache_layout.parse_cache_dir(), use_parse_cache=True).collected_family_cache_dir
    @classmethod
    @contextmanager
    def cached_in(cls, family_cache_dir: Path | None, *, scanned: Path) -> Iterator[None]:
        cache_token = cls._family_cache_dir.set(family_cache_dir)
        explicit_token = cls._family_cache_dir_explicit.set(True)
        root_token = cls._repo_root.set(DeclaredRoot.enclosing_repo_root(scanned))
        try: yield
        finally:
            cls._repo_root.reset(root_token)
            cls._family_cache_dir_explicit.reset(explicit_token)
            cls._family_cache_dir.reset(cache_token)
    @classmethod
    def cached_for_parse_cache(cls, *, parse_cache_dir: Path | None, use_parse_cache: bool, scanned: Path | None) -> AbstractContextManager[None]:
        return cls.cached_if_unset(ParseCacheDirectory(parse_cache_dir=parse_cache_dir if parse_cache_dir is not None or not use_parse_cache else advisor_cache_layout.parse_cache_dir(), use_parse_cache=use_parse_cache).collected_family_cache_dir, scanned=scanned)
    @classmethod
    @contextmanager
    def in_repo(cls, scanned: Path) -> Iterator[None]:
        if cls._repo_root.get() is not None:
            yield
            return
        if (repo_root := DeclaredRoot.enclosing_repo_root(scanned)) is None:
            yield
            return
        root_token = cls._repo_root.set(repo_root)
        try: yield
        finally: cls._repo_root.reset(root_token)
    @classmethod
    @contextmanager
    def cached_if_unset(cls, family_cache_dir: Path | None, *, scanned: Path | None=None) -> Iterator[None]:
        set_cache = not cls._family_cache_dir_explicit.get()
        repo_root = DeclaredRoot.enclosing_repo_root(scanned) if scanned is not None and cls._repo_root.get() is None else None
        set_root = repo_root is not None
        if not set_cache and (not set_root):
            yield
            return
        cache_token = cls._family_cache_dir.set(family_cache_dir) if set_cache else None
        explicit_token = cls._family_cache_dir_explicit.set(True) if set_cache else None
        root_token = cls._repo_root.set(repo_root) if set_root else None
        try: yield
        finally:
            if root_token is not None: cls._repo_root.reset(root_token)
            if explicit_token is not None: cls._family_cache_dir_explicit.reset(explicit_token)
            if cache_token is not None: cls._family_cache_dir.reset(cache_token)
    @staticmethod
    def _loaded_module_source_path(module_name: str) -> Path | None:
        if (loaded := sys.modules.get(module_name)) is None or not isinstance((raw := getattr(loaded, '__file__', None)), str): return None
        if (path := Path(raw)).suffix in ('.py', STUB_SUFFIX) and path.is_file(): return path
        return sibling_stub if (sibling_stub := path.with_name(f"{module_name.rpartition('.')[2]}{STUB_SUFFIX}")).is_file() else None
    @staticmethod
    @lru_cache(maxsize=32)
    def _linked_worktree_main_root(repo_root: Path) -> Path | None:
        if not (git_entry := (repo_root / '.git')).is_file(): return None
        try: header = git_entry.read_text(encoding='utf-8').strip()
        except OSError: return None
        if not header.startswith('gitdir:'): return None
        if not (commondir_file := ((gitdir := (raw_gitdir if (raw_gitdir := Path(header.partition(':')[2].strip())).is_absolute() else (repo_root / raw_gitdir).resolve())) / 'commondir')).is_file(): return None
        try: raw_common = Path(commondir_file.read_text(encoding='utf-8').strip())
        except OSError: return None
        return common_git.parent if (common_git := (raw_common if raw_common.is_absolute() else (gitdir / raw_common).resolve())).name == '.git' else None
    @staticmethod
    def _collect_site_packages(lib_dirs: Iterable[Path]) -> tuple[str, ...]:
        found: list[str] = []
        seen: set[str] = set()
        for lib_dir in lib_dirs:
            if not lib_dir.is_dir(): continue
            for site_packages in sorted(lib_dir.glob('python*/site-packages'), reverse=True):
                if not site_packages.is_dir(): continue
                for directory in (site_packages, *InstalledModule._pth_directories(site_packages)):
                    if (text := str(directory)) not in seen:
                        seen.add(text)
                        found.append(text)
        return tuple(found)
    @staticmethod
    @lru_cache(maxsize=32)
    def _repo_venv_site_packages(repo_root: Path) -> tuple[str, ...]:
        roots = [repo_root]
        if (main_root := InstalledModule._linked_worktree_main_root(repo_root)) is not None and main_root != repo_root: roots.append(main_root)
        return InstalledModule._collect_site_packages(tuple((root / venv_name / 'lib' for root in roots for venv_name in ('.venv', 'venv'))))
    @staticmethod
    def _pth_directories(site_packages: Path) -> Iterator[Path]:
        for pth in sorted(site_packages.glob('*.pth')):
            for line in pth.read_text(encoding='utf-8', errors='replace').splitlines():
                if not (entry := line.strip()) or entry.startswith(('#', 'import ', 'import\t')): continue
                if (directory := (site_packages / entry)).is_dir(): yield directory.resolve()
    @staticmethod
    @lru_cache(maxsize=16)
    def _virtual_env_site_packages(virtual_env: str) -> tuple[str, ...]: return InstalledModule._collect_site_packages((Path(virtual_env) / 'lib',))
    @staticmethod
    @lru_cache(maxsize=1)
    def _user_site_packages() -> tuple[str, ...]: return InstalledModule._collect_site_packages((Path.home() / '.local' / 'lib',))
    @staticmethod
    def _spec_has_location(spec: ModuleSpec) -> bool: return spec.origin is not None or bool(spec.submodule_search_locations)
    @staticmethod
    def _find_package_spec(package_name: str, venv_paths: tuple[str, ...], *, is_stdlib: bool) -> ModuleSpec | None:
        if not is_stdlib:
            if venv_paths and (spec := PathFinder.find_spec(package_name, venv_paths)) is not None and InstalledModule._spec_has_location(spec): return spec
            if (active_venv := InstalledModule.current_virtual_env()) and (active_paths := InstalledModule._virtual_env_site_packages(active_venv)) and ((spec := PathFinder.find_spec(package_name, active_paths)) is not None) and InstalledModule._spec_has_location(spec):
                return spec
        return spec if (spec := PathFinder.find_spec(package_name)) is not None and InstalledModule._spec_has_location(spec) else user_spec if not is_stdlib and (user_paths := InstalledModule._user_site_packages()) and ((user_spec := PathFinder.find_spec(package_name, user_paths)) is not None) and InstalledModule._spec_has_location(user_spec) else None
    @staticmethod
    def _resolve_under_spec(spec: ModuleSpec, top: str, rest: list[str]) -> Path | None:
        found = None if spec.origin is None else Path(spec.origin)
        locations = [Path(location) for location in spec.submodule_search_locations or ()]
        stub_init_name = f'__init__{STUB_SUFFIX}'
        for part in rest:
            if (found := next((candidate for location in locations for candidate in (location / part / PACKAGE_INIT_FILE_NAME, location / part / stub_init_name, location / f'{part}.py', location / f'{part}{STUB_SUFFIX}') if candidate.is_file()), None)) is None:
                return None
            locations = [found.parent] if source_path_is_package_init(found) or found.name == stub_init_name else []
        if found is None and locations: found = next((candidate for location in locations for candidate in (location / stub_init_name,) if candidate.is_file()), None)
        return None if found is None else found if found.suffix in ('.py', STUB_SUFFIX) else sibling_stub if not rest and (sibling_stub := found.with_name(f'{top}{STUB_SUFFIX}')).is_file() else None
    @staticmethod
    def source_path(module_name: str, repo_root: Path | None=None) -> Path | None:
        top, *rest = module_name.split('.')
        raw_root = repo_root if repo_root is not None else InstalledModule._repo_root.get()
        effective_root = None if raw_root is None else DeclaredRoot.enclosing_repo_root(raw_root)
        is_stdlib = top in sys.stdlib_module_names
        venv_paths: tuple[str, ...] = ()
        if not is_stdlib and effective_root is not None:
            if (sibling := DeclaredRoot.module_file(effective_root, module_name)) is not None: return sibling
            venv_paths = InstalledModule._repo_venv_site_packages(effective_root)
        return resolved if (spec := InstalledModule._find_package_spec(top, venv_paths, is_stdlib=is_stdlib)) is not None and (resolved := InstalledModule._resolve_under_spec(spec, top, rest)) is not None else resolved_stub if not is_stdlib and (stub_spec := InstalledModule._find_package_spec(f'{top}-stubs', venv_paths, is_stdlib=False)) is not None and ((resolved_stub := InstalledModule._resolve_under_spec(stub_spec, top, rest)) is not None) else InstalledModule._loaded_module_source_path(module_name)
    @staticmethod
    def stub_path(module_name: str, repo_root: Path | None=None) -> Path | None:
        if (path := InstalledModule.source_path(module_name, repo_root=repo_root)) is None or path.suffix == STUB_SUFFIX: return None
        return stub if (stub := path.with_suffix(STUB_SUFFIX)).is_file() else None
    @staticmethod
    @lru_cache(maxsize=128)
    def _located_source(module_name: str, stub: bool, repo_root: Path | None, virtual_env: str | None) -> tuple[Path, str] | None:
        with InstalledModule.with_virtual_env(virtual_env): path = InstalledModule.stub_path(module_name, repo_root=repo_root) if stub else InstalledModule.source_path(module_name, repo_root=repo_root)
        return None if path is None else (path, path.read_text())
    @staticmethod
    def located_source(module_name: str, stub: bool=False, repo_root: Path | None=None) -> tuple[Path, str] | None:
        return InstalledModule._located_source(module_name, stub, None if (raw_root := (repo_root if repo_root is not None else InstalledModule._repo_root.get())) is None else DeclaredRoot.enclosing_repo_root(raw_root), InstalledModule.current_virtual_env())
    @staticmethod
    def parse_located(path: Path, module_name: str, source: str) -> ParsedModule | None:
        try: module = ast.parse(source, filename=str(path))
        except SyntaxError: return None
        return SourceModule.from_path_identity(PythonModulePathIdentity(path=path, import_name=module_name), source).parsed_module(module)
    @classmethod
    def family_items(cls, module_name: str, family: type[CollectedFamily[ItemT]], stub: bool=False, repo_root: Path | None=None) -> tuple[ItemT, ...] | None:
        effective_root = repo_root if repo_root is not None else cls._repo_root.get()
        active_venv = cls.current_virtual_env()
        cache_dir = cls.current_family_cache_dir()
        if (cache_key := (module_name, cast(type[CollectedFamily[object]], family), stub, effective_root, active_venv, cache_dir)) in cls._family_items_cache:
            return cast(tuple[ItemT, ...] | None, cls._family_items_cache[cache_key])
        if (located := cls.located_source(module_name, stub, repo_root=effective_root)) is None:
            cls._family_items_cache[cache_key] = None
            return None
        path, source = located
        if (cached := (context := CollectedFamilyCacheContext.from_source(path=path, module_name=module_name, source=source, family_cache_dir=cache_dir)).load_items(family)) is not None:
            cls._family_items_cache[cache_key] = cast(tuple[object, ...], cached)
            return cached
        if (parsed := cls.parse_located(path, module_name, source)) is None:
            cls._family_items_cache[cache_key] = None
            return None
        items = tuple(family.collect(parsed))
        context.store_items(family, items)
        cls._family_items_cache[cache_key] = cast(tuple[object, ...], items)
        return items
    @staticmethod
    @lru_cache(maxsize=64)
    def _parsed(module_name: str, stub: bool, repo_root: Path | None, virtual_env: str | None) -> ParsedModule | None:
        if (located := InstalledModule._located_source(module_name, stub, repo_root, virtual_env)) is None: return None
        path, source = located
        return InstalledModule.parse_located(path, module_name, source)
    @staticmethod
    def parsed(module_name: str, stub: bool=False, repo_root: Path | None=None) -> ParsedModule | None: return InstalledModule._parsed(module_name, stub, repo_root if repo_root is not None else InstalledModule._repo_root.get(), InstalledModule.current_virtual_env())
    @staticmethod
    def is_stub_c_extension_metaclass_alias(alias_name: str, module_name: str) -> bool:
        if (parsed := InstalledModule.parsed(module_name)) is None: return False
        target_name: str | None = None
        for stmt in parsed.module.body:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=lhs)], value=ast.Call(func=ast.Name(id='type'), args=[ast.Name(id=rhs)], keywords=[])) if lhs == alias_name:
                    target_name = rhs
                    break
        if target_name is None: return False
        imported_module: str | None = None
        for stmt in parsed.module.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                for alias in stmt.names:
                    if (alias.asname or alias.name) == target_name:
                        imported_module = stmt.module
                        break
            if imported_module is not None: break
        if imported_module is None: return False
        return (source := InstalledModule.source_path(imported_module)) is not None and source.suffix == STUB_SUFFIX
    @staticmethod
    def _dist_pure_python_tops(dist_dir: Path, cur_ver: tuple[int, int]) -> list[str]:
        meta_p = dist_dir / 'METADATA'
        rec_p = dist_dir / 'RECORD'
        if not (meta_p.is_file() and rec_p.is_file()):
            return []
        rec_txt = rec_p.read_text(encoding='utf-8', errors='ignore')
        if '.so,' in rec_txt or '.pyd,' in rec_txt:
            return []
        meta_txt = meta_p.read_text(encoding='utf-8', errors='ignore')
        req_m = re.search(r'^Requires-Python:\s*>=\s*(\d+)\.(\d+)', meta_txt, re.M)
        if req_m and (int(req_m.group(1)), int(req_m.group(2))) > cur_ver:
            return []
        py_lines = [ln for ln in rec_txt.splitlines() if '.py,' in ln or '.pyi,' in ln]
        return sorted({ln.split('/', 1)[0] for ln in py_lines if '/' in ln and not ln.startswith('..')})

    @staticmethod
    @lru_cache(maxsize=16)
    def _pure_python_typed_top_dirs(sp_dirs: tuple[str | Path, ...], cur_ver: tuple[int, int]) -> dict[str, Path]:
        avail: dict[str, Path] = {}
        for raw_sp in sp_dirs:
            sp = Path(raw_sp)
            for dist_dir in sorted(sp.glob('*.dist-info')):
                for top in InstalledModule._dist_pure_python_tops(dist_dir, cur_ver):
                    if top in avail:
                        continue
                    pkg_dir = sp / top
                    if pkg_dir.is_dir() and (pkg_dir / 'py.typed').is_file():
                        avail[top] = pkg_dir
        return avail

    @staticmethod
    @lru_cache(maxsize=32)
    def imported_pure_python_stub_root(repo_root: Path, requested_tops: frozenset[str]) -> tuple[str, tuple[str, ...]]:
        if not requested_tops:
            return ('', ())
        sp = InstalledModule._repo_venv_site_packages(repo_root)
        if not sp:
            return ('', ())
        cur_ver = (sys.version_info.major, sys.version_info.minor)
        avail = InstalledModule._pure_python_typed_top_dirs(tuple(sp), cur_ver)
        selected = {top: avail[top] for top in sorted(requested_tops) if top in avail}
        if not selected:
            return ('', ())
        resolved_names = tuple(sorted(selected))
        digest = hashlib.blake2s(
            repr((str(sp), cur_ver, resolved_names)).encode('utf-8'),
            digest_size=12,
        ).hexdigest()
        view_dir = advisor_cache_layout.parse_cache_dir().parent / 'venv_type_views' / digest
        view_dir.mkdir(parents=True, exist_ok=True)
        for top, pkg_dir in selected.items():
            link_path = view_dir / top
            if not link_path.exists():
                try:
                    link_path.symlink_to(pkg_dir, target_is_directory=True)
                except FileExistsError:
                    pass
        return (str(view_dir), resolved_names)
    @classmethod
    def clear_caches(cls) -> int:
        evicted = cls._linked_worktree_main_root.cache_info().currsize + cls._repo_venv_site_packages.cache_info().currsize + cls._virtual_env_site_packages.cache_info().currsize + cls._located_source.cache_info().currsize + cls._parsed.cache_info().currsize + len(cls._family_items_cache)
        cls._linked_worktree_main_root.cache_clear()
        cls._repo_venv_site_packages.cache_clear()
        cls._virtual_env_site_packages.cache_clear()
        cls._located_source.cache_clear()
        cls._parsed.cache_clear()
        cls._pure_python_typed_top_dirs.cache_clear()
        cls.imported_pure_python_stub_root.cache_clear()
        cls._family_items_cache.clear()
        return evicted
ResidentRepoStore.register_clearable(InstalledModule.clear_caches)
