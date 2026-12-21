"""Declaration-derived implementation dependencies for persistent cache keys."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import atexit
import hashlib
import keyword
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from functools import cache
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Self, get_args

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

_ANNOTATION_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NON_GENERIC_TYPES: frozenset[type] = frozenset(
    {FunctionType, type, ModuleType, str, int, float, bool, bytes, type(None)}
)
_LEAF_NON_DEPENDENCY_TYPES: frozenset[type] = frozenset(
    {
        str,
        int,
        float,
        bool,
        bytes,
        type(None),
        tuple,
        list,
        dict,
        set,
        frozenset,
        re.Pattern,
    }
)


@dataclass(frozen=True)
class ImplementationSource:
    """Content identity of one module reached from executable declarations."""

    module_name: str
    source_signature: str
    path: str = field(compare=False, repr=False)

    @classmethod
    @ScanCache.cached
    def from_module_name(cls, module_name: str) -> Self:
        module = sys.modules.get(module_name)
        source_path = None if module is None else module.__dict__.get("__file__")
        if not isinstance(source_path, str):
            return cls(module_name, _text_signature(module_name), module_name)
        path = Path(source_path)
        try:
            path_stat = path.stat()
        except OSError:
            return cls(module_name, _text_signature(str(path)), str(path))
        path_text = _resolved_source_path(source_path)
        return cls(
            module_name,
            _source_signature(
                path_text,
                path_stat.st_mtime_ns,
                path_stat.st_size,
            ),
            path_text,
        )


def implementation_module_names(values: Iterable[object]) -> tuple[str, ...]:
    """Return transitive module owners reachable from declared runtime values."""

    declared_values = tuple(values)
    return _ImplementationDependencyTraversal.for_values(declared_values).collect(
        declared_values
    )


def declaration_implementation_module_names(
    declarations: Iterable[type[object]],
) -> tuple[str, ...]:
    """Derive implementation owners from nominal declarations and their MROs."""

    return _declaration_implementation_module_names(tuple(declarations))


_PACKAGE_ROOT = Path(__file__).resolve().parent
_PACKAGE_PREFIX = __package__ or "nominal_refactor_advisor"


def _package_tree_fingerprint(package_root: Path) -> str:
    """Derive a root-agnostic content fingerprint of every .py source under package_root."""

    resolved_root = package_root.resolve()
    rel_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = [name for name in dirnames if name != "__pycache__"]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            full_path = os.path.join(dirpath, filename)
            rel_paths.append(os.path.relpath(full_path, resolved_root))
    rel_paths.sort()
    hasher = hashlib.blake2s(digest_size=16)
    hasher.update(
        f"{sys.version_info.major}.{sys.version_info.minor}\n".encode()
    )
    for rel in rel_paths:
        full_path = os.path.join(resolved_root, rel)
        try:
            payload = Path(full_path).read_bytes()
        except OSError:
            continue
        file_digest = hashlib.blake2s(payload, digest_size=12).hexdigest()
        hasher.update(f"{rel}\0{file_digest}\n".encode())
    return hasher.hexdigest()


def _declaration_cache_key(
    declaration_tuple: tuple[type[object], ...],
    package_root: Path,
    package_prefix: str,
) -> str | None:
    """Return a stable cache key iff every declaration lives in a static module under package_root."""

    if not declaration_tuple:
        return None
    resolved_root = package_root.resolve()
    parts: list[str] = []
    for declaration in declaration_tuple:
        module_name = declaration.__module__
        qualname = declaration.__qualname__
        if "<locals>" in qualname:
            return None
        if module_name != package_prefix and not module_name.startswith(
            f"{package_prefix}."
        ):
            return None
        module = sys.modules.get(module_name)
        if module is None:
            return None
        module_file = module.__file__
        if module_file is None:
            return None
        try:
            Path(module_file).resolve().relative_to(resolved_root)
        except ValueError:
            return None
        parts.append(f"{module_name}:{qualname}")
    return ";".join(parts)


class _DeclarationIdentityDiskCache:
    """Persistent declaration -> implementation module-names cache validated per reached module."""

    def __init__(
        self,
        *,
        package_root: Path,
        package_prefix: str,
        cache_dir: Path,
    ) -> None:
        self._package_root = package_root.resolve()
        self._package_prefix = package_prefix
        self._cache_dir = cache_dir
        self._header = (
            f"v2\t{self._package_prefix}\t"
            f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        self._cache_path = (
            self._cache_dir
            / f"implementation-identity-v2-py{sys.version_info.major}.{sys.version_info.minor}.tsv"
        )
        self._entries: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._module_digests: dict[str, str | None] = {}
        self._loaded = False
        self._dirty = False

    cache_path = AliasProperty[Path]('_cache_path')

    def _module_content_digest(self, module_name: str) -> str | None:
        if module_name in self._module_digests:
            return self._module_digests[module_name]
        if module_name == self._package_prefix:
            candidates: tuple[Path, ...] = (self._package_root / "__init__.py",)
        elif module_name.startswith(f"{self._package_prefix}."):
            rel_parts = module_name[len(self._package_prefix) + 1 :].split(".")
            base = self._package_root.joinpath(*rel_parts)
            candidates = (base.with_suffix(".py"), base / "__init__.py")
        else:
            self._module_digests[module_name] = None
            return None
        digest: str | None = None
        for candidate in candidates:
            try:
                payload = candidate.read_bytes()
            except OSError:
                continue
            digest = hashlib.blake2s(payload, digest_size=12).hexdigest()
            break
        self._module_digests[module_name] = digest
        return digest

    def _reached_modules_digest(
        self,
        module_names: tuple[str, ...],
    ) -> str | None:
        prefix_dot = f"{self._package_prefix}."
        package_modules = sorted(
            mod
            for mod in module_names
            if mod == self._package_prefix or mod.startswith(prefix_dot)
        )
        if not package_modules:
            return None
        hasher = hashlib.blake2s(digest_size=16)
        for mod in package_modules:
            mod_digest = self._module_content_digest(mod)
            if mod_digest is None:
                return None
            hasher.update(f"{mod}\0{mod_digest}\n".encode())
        return hasher.hexdigest()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            raw_text = self._cache_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        lines = [line for line in raw_text.split("\n") if line]
        if not lines or lines[0] != self._header:
            return
        loaded: dict[str, tuple[str, tuple[str, ...]]] = {}
        for line in lines[1:]:
            parts = line.split("\t", 2)
            if len(parts) != 3:
                return
            key, reached_digest, mods = parts
            if not key or not reached_digest:
                return
            loaded[key] = (
                reached_digest,
                tuple(mods.split(",")) if mods else (),
            )
        self._entries = loaded

    def get(
        self,
        declaration_tuple: tuple[type[object], ...],
    ) -> tuple[str, ...] | None:
        cache_key = _declaration_cache_key(
            declaration_tuple,
            self._package_root,
            self._package_prefix,
        )
        if cache_key is None:
            return None
        self._ensure_loaded()
        entry = self._entries.get(cache_key)
        if entry is None:
            return None
        stored_digest, module_names = entry
        current_digest = self._reached_modules_digest(module_names)
        if current_digest is None or current_digest != stored_digest:
            return None
        return module_names

    def put(
        self,
        declaration_tuple: tuple[type[object], ...],
        module_names: tuple[str, ...],
    ) -> None:
        cache_key = _declaration_cache_key(
            declaration_tuple,
            self._package_root,
            self._package_prefix,
        )
        if cache_key is None:
            return
        reached_digest = self._reached_modules_digest(module_names)
        if reached_digest is None:
            return
        self._ensure_loaded()
        new_entry = (reached_digest, module_names)
        if self._entries.get(cache_key) == new_entry:
            return
        self._entries[cache_key] = new_entry
        self._dirty = True

    def flush(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        lines = [self._header]
        lines.extend(
            f"{key}\t{reached_digest}\t{','.join(module_names)}"
            for key, (reached_digest, module_names) in self._entries.items()
        )
        payload = "\n".join(lines) + "\n"
        tmp_path: Path | None = None
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".impl-id-",
                suffix=".tmp",
                dir=self._cache_dir,
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, self._cache_path)
            tmp_path = None
        except OSError:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass


@cache
def _default_declaration_disk_cache() -> _DeclarationIdentityDiskCache:
    disk_cache = _DeclarationIdentityDiskCache(
        package_root=_PACKAGE_ROOT,
        package_prefix=_PACKAGE_PREFIX,
        cache_dir=advisor_cache_layout.analysis_cache_dir(),
    )
    atexit.register(disk_cache.flush)
    return disk_cache


@cache
def _declaration_implementation_module_names(
    declaration_tuple: tuple[type[object], ...],
) -> tuple[str, ...]:
    """Kept for the process and persisted per package-tree fingerprint: the walk reads only
    imported declarations, which cannot change under a live process, and the package-tree
    stat fingerprint invalidates on any source edit under nominal_refactor_advisor."""
    disk_cache = _default_declaration_disk_cache()
    cached = disk_cache.get(declaration_tuple)
    if cached is not None:
        return cached
    computed = implementation_module_names(declaration_tuple)
    disk_cache.put(declaration_tuple, computed)
    return computed


@dataclass(frozen=True)
class _ImplementationDependencyTraversal:
    """Walk executable declarations within their nominal package roots."""

    expansion_roots: frozenset[str]

    @classmethod
    def for_values(
        cls,
        values: tuple[object, ...],
    ) -> _ImplementationDependencyTraversal:
        return cls(
            frozenset(
                module_name.partition(".")[0]
                for value in values
                if (module_name := _module_name(value)) is not None
            )
        )

    def collect(self, values: Iterable[object]) -> tuple[str, ...]:
        graph = _dependency_graph(self.expansion_roots)
        reached = 0
        for value in values:
            reached |= graph.reached_modules(value)
        return graph.module_names(reached)


class AnswerDeclaration:
    """A declaration whose members compute the answers a cache holds (a detector)."""


class AnswerFreeDeclaration:
    """A declaration whose own members compute no cached answer.

    A recipe synthesizer a detector inherits is one: findings are cached before
    any recipe is built from them, so editing synthesis must not re-key them.
    """

    @staticmethod
    def contributes_to(owner: type) -> bool:
        """Whether an MRO owner's own members belong to its users' identity:
        not when it is answer-free, unless it also declares answers (a detector
        base that inherits a synthesizer keeps its detection code)."""

        return not issubclass(owner, AnswerFreeDeclaration) or issubclass(
            owner, AnswerDeclaration
        )


_DependencyNode = declare_record('_DependencyNode', [('value', 'object'), ('module_names', 'tuple[str, ...]'), ('dependencies', 'tuple[object, ...]')], slots=True)


@dataclass
class _DependencyGraph:
    """Each value's node, derived once per scan for one set of expansion roots.

    Every family's traversal walks the same declarations; deriving a node reads
    the value's MRO, globals, annotations and closure, so it is done once and
    shared. A node holds its value, so an identity is not reused while it lives.
    """

    expansion_roots: frozenset[str]
    _nodes: dict[int, _DependencyNode] = field(default_factory=dict, init=False)
    _reached: dict[int, int] = field(default_factory=dict, init=False)
    _module_bits: dict[str, int] = field(default_factory=dict, init=False)
    _module_order: list[str] = field(default_factory=list, init=False)

    def module_names(self, reached: int) -> tuple[str, ...]:
        """The sorted module names a reach mask holds."""
        return tuple(
            sorted(name for bit, name in enumerate(self._module_order) if reached >> bit & 1)
        )

    def _owner_mask(self, node: _DependencyNode) -> int:
        mask = 0
        for name in node.module_names:
            bit = self._module_bits.get(name)
            if bit is None:
                bit = self._module_bits[name] = 1 << len(self._module_order)
                self._module_order.append(name)
            mask |= bit
        return mask

    def reached_modules(self, root: object) -> int:
        """Every owner module reachable from the value, as a mask over module names.

        Each value's reach is derived once per graph, so the roots of every family
        and detector share it instead of each walking the whole graph again. The
        graph has cycles, so reach is assigned per strongly connected component
        (Tarjan, iteratively): every member of a cycle reaches the same modules.
        """
        if type(root) in _LEAF_NON_DEPENDENCY_TYPES:
            return 0
        known = self._reached.get(id(root))
        if known is not None:
            return known
        order: dict[int, int] = {}
        low: dict[int, int] = {}
        mask: dict[int, int] = {}
        component: list[int] = []
        on_component: set[int] = set()

        def enter(value: object) -> tuple[object, Iterator[object]]:
            value_id = id(value)
            node = self.node(value)
            order[value_id] = low[value_id] = len(order)
            mask[value_id] = self._owner_mask(node)
            component.append(value_id)
            on_component.add(value_id)
            return value, iter(node.dependencies)

        frames = [enter(root)]
        while frames:
            value, dependencies = frames[-1]
            value_id = id(value)
            for dependency in dependencies:
                dependency_id = id(dependency)
                finished = self._reached.get(dependency_id)
                if finished is not None:
                    mask[value_id] |= finished
                elif dependency_id not in order:
                    frames.append(enter(dependency))
                    break
                elif dependency_id in on_component:
                    low[value_id] = min(low[value_id], order[dependency_id])
                    mask[value_id] |= mask[dependency_id]
            else:
                frames.pop()
                if low[value_id] == order[value_id]:
                    members: list[int] = []
                    reached = 0
                    while True:
                        member = component.pop()
                        on_component.discard(member)
                        members.append(member)
                        reached |= mask[member]
                        if member == value_id:
                            break
                    for member in members:
                        self._reached[member] = reached
                    mask[value_id] = reached
                if frames:
                    parent_id = id(frames[-1][0])
                    low[parent_id] = min(low[parent_id], low[value_id])
                    mask[parent_id] |= mask[value_id]
        return self._reached[id(root)]

    def node(self, value: object) -> _DependencyNode:
        node = self._nodes.get(id(value))
        if node is None:
            node = self._derived(value)
            self._nodes[id(value)] = node
        return node

    def _derived(self, value: object) -> _DependencyNode:
        value_type = type(value)
        if value_type in _LEAF_NON_DEPENDENCY_TYPES:
            return _DependencyNode(value, (), ())
        module_names: list[str] = []
        dependencies: list[object] = []
        module_name = _module_name(value)
        if module_name is not None:
            module_names.append(module_name)
        expands_dependencies = (
            module_name is None or module_name.partition(".")[0] in self.expansion_roots
        )

        if value_type is FunctionType:
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is not None and wrapped is not value:
                dependencies.append(wrapped)
            if expands_dependencies:
                dependencies.extend(_callable_dependencies(value))
            filtered = tuple(
                dep for dep in dependencies if type(dep) not in _LEAF_NON_DEPENDENCY_TYPES
            )
            return _DependencyNode(value, tuple(module_names), filtered)

        if isinstance(value, type) and expands_dependencies:
            for owner in value.__mro__:
                if owner is object:
                    continue
                if AnswerFreeDeclaration.contributes_to(owner):
                    for attr in vars(owner).values():
                        if type(attr) not in _LEAF_NON_DEPENDENCY_TYPES:
                            dependencies.append(attr)
        elif is_dataclass(value) and not isinstance(value, type):
            module_names.append(value_type.__module__)
            dependencies.append(value_type)
            dependencies.extend(
                getattr(value, declared_field.name) for declared_field in fields(value)
            )
        elif callable(value) and module_name is None:
            module_names.append(value_type.__module__)

        if value_type not in _NON_GENERIC_TYPES:
            dependencies.extend(get_args(value))
        dependencies.extend(_descriptor_dependencies(value))
        if expands_dependencies:
            dependencies.extend(_callable_dependencies(value))
        filtered = tuple(
            dep for dep in dependencies if type(dep) not in _LEAF_NON_DEPENDENCY_TYPES
        )
        return _DependencyNode(value, tuple(module_names), filtered)


@sheddable_lru_cache(maxsize=16)
def _dependency_graph(expansion_roots: frozenset[str]) -> _DependencyGraph:
    """Process-cached dependency graph: reads only imported declarations, which
    cannot change during a live Python process."""
    return _DependencyGraph(expansion_roots)


def _module_name(value: object) -> str | None:
    module_name = (
        value.__name__
        if isinstance(value, ModuleType)
        else getattr(value, "__module__", None)
    )
    return module_name if isinstance(module_name, str) else None


def _callable_dependencies(value: object) -> tuple[object, ...]:
    function = getattr(value, "__func__", value)
    function_code = getattr(function, "__code__", None)
    function_globals = getattr(function, "__globals__", None)
    if function_code is None or not isinstance(function_globals, dict):
        return ()
    return (
        *(
            dependency
            for dependency_name in function_code.co_names
            if (dependency := function_globals.get(dependency_name)) is not None
        ),
        *_annotation_dependencies(function, function_globals),
        *(getattr(function, "__defaults__", None) or ()),
        *(getattr(function, "__kwdefaults__", None) or {}).values(),
        *_closure_dependencies(function),
    )


def _annotation_dependencies(
    function: object,
    function_globals: Mapping[str, object],
) -> tuple[object, ...]:
    dependencies: list[object] = []
    for annotation in getattr(function, "__annotations__", {}).values():
        if not isinstance(annotation, str):
            dependencies.append(annotation)
            continue
        for name in _annotation_reference_names(annotation):
            dependency = function_globals.get(name)
            if dependency is not None:
                dependencies.append(dependency)
    return tuple(dependencies)


@sheddable_lru_cache(maxsize=4096)
def _annotation_reference_names(annotation: str) -> tuple[str, ...]:
    """Reuse syntax across scans; resolve each name in its own live globals."""
    if "." not in annotation and "'" not in annotation and '"' not in annotation:
        return tuple(
            tok
            for tok in _ANNOTATION_IDENT_RE.findall(annotation)
            if not keyword.iskeyword(tok)
        )
    try:
        annotation_tree = ast.parse(annotation, mode="eval")
    except SyntaxError:
        return ()
    names: list[str] = []
    annotation_stack: list[ast.AST] = [annotation_tree]
    while annotation_stack:
        annotation_node = annotation_stack.pop()
        if isinstance(annotation_node, ast.Name):
            names.append(annotation_node.id)
        annotation_stack.extend(ast.iter_child_nodes(annotation_node))
    return tuple(names)


def _closure_dependencies(function: object) -> tuple[object, ...]:
    dependencies: list[object] = []
    for cell in getattr(function, "__closure__", ()) or ():
        try:
            dependencies.append(cell.cell_contents)
        except ValueError:
            continue
    return tuple(dependencies)


def _descriptor_dependencies(value: object) -> tuple[object, ...]:
    dependencies: list[object] = []
    for attribute_name in ("func", "fget", "fset", "fdel", "__wrapped__"):
        dependency = getattr(value, attribute_name, None)
        if dependency is not None and dependency is not value:
            dependencies.append(dependency)
    return tuple(dependencies)


@sheddable_lru_cache(maxsize=4096)
def _resolved_source_path(source_path: str) -> str:
    return str(Path(source_path).resolve())


def _text_signature(value: str) -> str:
    return hashlib.blake2s(value.encode("utf-8"), digest_size=16).hexdigest()


@sheddable_lru_cache(maxsize=4096)
def _source_signature(
    path_text: str,
    mtime_ns: int,
    size: int,
) -> str:
    del mtime_ns, size
    try:
        payload = Path(path_text).read_bytes()
    except OSError:
        payload = path_text.encode("utf-8")
    return hashlib.blake2s(payload, digest_size=16).hexdigest()
