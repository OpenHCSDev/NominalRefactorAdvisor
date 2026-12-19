from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    _suggest_close_names,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.source_identity import (
    PythonSourcePathDiscovery,
    PythonSourcePathPolicy,
    SourceRoot,
)

_MIN_FILES_FOR_FAST_ABSENT = 32
_MAX_EXTERNAL_FILES = 250

_CLASS_DEF_RE = re.compile(rb"^[ \t]*class[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b", re.MULTILINE)
_CLASS_HEADER_START_RE = re.compile(rb"^[ \t]*class[ \t]+[^\s(:]+[ \t]*\(", re.MULTILINE)
_IDENT_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*")
_SYMBOL_DEF_RE = re.compile(
    rb"^[ \t]*(?:async[ \t]+)?(?:class|def)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)
_TOP_ASSIGN_RE = re.compile(
    rb"^([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?::[^=\n]+)?=",
    re.MULTILINE,
)
_FROM_IMPORT_RE = re.compile(
    rb"^[ \t]*from[ \t]+([A-Za-z_0-9.]+)[ \t]+import[ \t]+(\([^)]+\)|[^\n#]+)",
    re.MULTILINE,
)
_PLAIN_IMPORT_RE = re.compile(
    rb"^[ \t]*import[ \t]+([^\n#]+)",
    re.MULTILINE,
)


def _normalize_needles(tokens: Sequence[str]) -> tuple[tuple[str, bytes], ...]:
    seen: set[str] = set()
    needles: list[tuple[str, bytes]] = []
    for token in tokens:
        if not token or not token.isidentifier():
            continue
        norm = unicodedata.normalize("NFKC", token)
        if norm in seen:
            continue
        seen.add(norm)
        needles.append((norm, norm.encode("utf-8")))
    return tuple(needles)


def _contains_any_token(
    raw: bytes,
    needles: tuple[tuple[str, bytes], ...],
) -> bool:
    for _norm, needle_bytes in needles:
        if needle_bytes in raw:
            return True
    if raw.isascii():
        return False
    try:
        normalized = unicodedata.normalize("NFKC", raw.decode("utf-8"))
    except UnicodeDecodeError:
        return True
    return any(norm in normalized for norm, _bytes in needles)


def _extract_class_base_identifiers(raw: bytes) -> set[str]:
    base_idents: set[str] = set()
    length = len(raw)
    for match in _CLASS_HEADER_START_RE.finditer(raw):
        pos = match.end()
        depth = 1
        start = pos
        while pos < length and depth > 0:
            ch = raw[pos : pos + 1]
            depth += (ch == b"(") - (ch == b")")
            pos += 1
        if depth != 0:
            continue
        for ident in _IDENT_RE.findall(raw[start : pos - 1]):
            base_idents.add(ident.decode("ascii"))
    return base_idents


@dataclass(frozen=True)
class _ImportResolutionContext:
    module_name: str
    is_package_init: bool

    def resolve(self, raw_mod: str) -> str:
        if not raw_mod.startswith("."):
            return raw_mod
        if not self.module_name:
            return ""
        dots = len(raw_mod) - len(raw_mod.lstrip("."))
        remainder = raw_mod[dots:]
        base_parts = self.module_name.split(".")
        if not self.is_package_init:
            base_parts = base_parts[:-1]
        ascend = dots - 1
        if ascend > len(base_parts):
            return ""
        prefix = base_parts[: len(base_parts) - ascend] if ascend else base_parts
        return ".".join((*prefix, remainder)) if remainder else ".".join(prefix)


_REPO_IMPORT_CONTEXT = _ImportResolutionContext(module_name="", is_package_init=False)


class _ImportFilter(ABC):
    """Filter for selecting external imports relevant to subclassing or re-exports."""

    @abstractmethod
    def match_from_import(self, names_blob: str) -> tuple[bool, _ImportFilter]: ...

    @abstractmethod
    def allows_plain_import(self, root_mod: str, alias: str) -> bool: ...

    @abstractmethod
    def with_base_identifiers(self, base_idents: set[str]) -> _ImportFilter: ...

    @abstractmethod
    def mark_visited(
        self,
        mod_name: str,
        visited_all: set[str],
        visited_names: dict[str, set[str]],
    ) -> bool: ...


class _AllImportsFilter(_ImportFilter):
    def match_from_import(self, names_blob: str) -> tuple[bool, _ImportFilter]:
        del names_blob
        return True, self

    def allows_plain_import(self, root_mod: str, alias: str) -> bool:
        del root_mod, alias
        return True

    def with_base_identifiers(self, base_idents: set[str]) -> _ImportFilter:
        del base_idents
        return self

    def mark_visited(
        self,
        mod_name: str,
        visited_all: set[str],
        visited_names: dict[str, set[str]],
    ) -> bool:
        del visited_names
        if mod_name in visited_all:
            return False
        visited_all.add(mod_name)
        return True


@dataclass(frozen=True)
class _NamedImportsFilter(_ImportFilter):
    names: frozenset[str]

    def match_from_import(self, names_blob: str) -> tuple[bool, _ImportFilter]:
        if "*" in names_blob:
            return True, _ALL_IMPORTS
        if not self.names:
            return False, self
        matched: set[str] = set()
        for part in names_blob.strip("() \t\r\n").split(","):
            tokens = part.strip().split()
            if not tokens:
                continue
            orig = tokens[0]
            alias = tokens[2] if len(tokens) >= 3 and tokens[1] == "as" else orig
            if alias in self.names or orig in self.names:
                matched.add(orig)
        if not matched:
            return False, self
        return True, _NamedImportsFilter(frozenset(matched))

    def allows_plain_import(self, root_mod: str, alias: str) -> bool:
        return alias in self.names or root_mod in self.names

    def with_base_identifiers(self, base_idents: set[str]) -> _ImportFilter:
        if not base_idents:
            return self
        return _NamedImportsFilter(self.names | base_idents)

    def mark_visited(
        self,
        mod_name: str,
        visited_all: set[str],
        visited_names: dict[str, set[str]],
    ) -> bool:
        if mod_name in visited_all:
            return False
        seen_set = visited_names.setdefault(mod_name, set())
        if self.names.issubset(seen_set):
            return False
        seen_set.update(self.names)
        return True


_ALL_IMPORTS = _AllImportsFilter()
_EMPTY_NAMED_IMPORTS = _NamedImportsFilter(frozenset())


def _extract_relevant_imports(
    raw: bytes,
    active_filter: _ImportFilter,
    context: _ImportResolutionContext,
) -> list[tuple[str, _ImportFilter]]:
    effective_filter = active_filter.with_base_identifiers(
        _extract_class_base_identifiers(raw)
    )
    results: list[tuple[str, _ImportFilter]] = []
    for match in _FROM_IMPORT_RE.finditer(raw):
        raw_mod = match.group(1).decode("ascii", errors="ignore")
        resolved = context.resolve(raw_mod)
        if not resolved:
            continue
        names_blob = match.group(2).decode("ascii", errors="ignore")
        matched, next_filter = effective_filter.match_from_import(names_blob)
        if matched:
            results.append((resolved, next_filter))
    for match in _PLAIN_IMPORT_RE.finditer(raw):
        clause = match.group(1).decode("ascii", errors="ignore")
        for part in clause.split(","):
            tokens = part.strip().split()
            if not tokens:
                continue
            mod_name = tokens[0]
            root_mod = mod_name.split(".", 1)[0]
            alias = tokens[2] if len(tokens) >= 3 and tokens[1] == "as" else root_mod
            if effective_filter.allows_plain_import(root_mod, alias):
                results.append((mod_name, _ALL_IMPORTS))
    return results


@dataclass(frozen=True)
class FastAbsentScope:
    """Discovered source files and vendored roots for a raw-source absence check."""

    resolved_root: Path
    vendored_bases: tuple[Path, ...]
    paths: tuple[Path, ...]

    @classmethod
    def discover(
        cls,
        root_path: Path,
        *,
        include_tests: bool,
        subtrees: Sequence[str],
        min_files: int = _MIN_FILES_FOR_FAST_ABSENT,
    ) -> FastAbsentScope | None:
        resolved_root = SourceRoot.admit(root_path).resolved_root
        if resolved_root.is_file():
            return None
        vendored_bases = RepositoryQueryIndex.vendored_import_bases(resolved_root)
        policy = PythonSourcePathPolicy(include_tests=include_tests)
        paths: list[Path] = list(
            PythonSourcePathDiscovery(resolved_root, source_policy=policy).paths()
        )
        for base in vendored_bases:
            paths.extend(PythonSourcePathDiscovery(base, source_policy=policy).paths())
        if len(paths) < min_files:
            return None
        normalized_subtrees = normalize_subtree_prefixes(subtrees)
        if normalized_subtrees:
            matched_any = False
            for path in paths:
                try:
                    rel = path.relative_to(resolved_root).as_posix()
                except ValueError:
                    rel = path.as_posix()
                if matches_subtrees(rel, normalized_subtrees):
                    matched_any = True
                    break
            if not matched_any:
                return None
        return cls(
            resolved_root=resolved_root,
            vendored_bases=vendored_bases,
            paths=tuple(paths),
        )

    def coverage(self) -> str:
        vendored: list[str] = []
        for base in self.vendored_bases:
            try:
                vendored.append(str(base.relative_to(self.resolved_root)))
            except ValueError:
                vendored.append(str(base))
        return f"{self.resolved_root}" + (
            f" + vendored {', '.join(vendored)}" if vendored else ""
        )

    def build_not_found_batch(
        self,
        subject_kind: str,
        targets: Sequence[str],
        candidates: set[str],
    ) -> QueryResult:
        results = [
            QueryResult.not_found(
                subject_kind,
                target,
                self.resolved_root,
                suggestions=_suggest_close_names(target, candidates, limit=8),
            )
            for target in targets
        ]
        if len(results) == 1:
            return results[0]
        return QueryResult.from_batch(self.resolved_root, targets, results)

    def external_modules_may_contain(
        self,
        seed_modules: Sequence[tuple[str, _ImportFilter]],
        needles: tuple[tuple[str, bytes], ...],
    ) -> bool:
        if not seed_modules:
            return False
        queue: deque[tuple[str, _ImportFilter]] = deque(seed_modules)
        visited_all: set[str] = set()
        visited_names: dict[str, set[str]] = {}
        visited_files: set[Path] = set()
        root_resolved = self.resolved_root.resolve()
        with InstalledModule.in_repo(root_resolved):
            while queue:
                mod_name, active_filter = queue.popleft()
                if not active_filter.mark_visited(mod_name, visited_all, visited_names):
                    continue
                src_path = InstalledModule.source_path(mod_name, repo_root=root_resolved)
                if src_path is None:
                    continue
                resolved_src = src_path.resolve()
                if resolved_src.is_relative_to(root_resolved):
                    continue
                visited_files.add(resolved_src)
                if len(visited_files) > _MAX_EXTERNAL_FILES:
                    return True
                try:
                    ext_raw = resolved_src.read_bytes()
                except OSError:
                    return True
                if _contains_any_token(ext_raw, needles):
                    return True
                context = _ImportResolutionContext(
                    module_name=mod_name,
                    is_package_init=resolved_src.name == "__init__.py",
                )
                queue.extend(_extract_relevant_imports(ext_raw, active_filter, context))
        return False


class FastAbsentPrecheck(ABC):
    """Nominal policy family for proving query targets absent without compiling modules."""

    @abstractmethod
    def check(
        self,
        scope: FastAbsentScope,
        targets: Sequence[str],
    ) -> QueryResult | None: ...


class AbsentClassPrecheck(FastAbsentPrecheck):
    """Proves class targets absent across all discovered Python sources."""

    def check(
        self,
        scope: FastAbsentScope,
        targets: Sequence[str],
    ) -> QueryResult | None:
        if not targets:
            return None
        needles = _normalize_needles([target.rsplit(".", 1)[-1] for target in targets])
        candidates: set[str] = set()
        for path in scope.paths:
            try:
                raw = path.read_bytes()
            except OSError:
                return None
            if needles and _contains_any_token(raw, needles):
                return None
            for name_bytes in _CLASS_DEF_RE.findall(raw):
                candidates.add(name_bytes.decode("ascii"))
        return scope.build_not_found_batch("class", targets, candidates)


class AbsentSymbolPrecheck(FastAbsentPrecheck):
    """Proves symbol targets absent across repo sources and transitively inherited external bases."""

    def check(
        self,
        scope: FastAbsentScope,
        targets: Sequence[str],
    ) -> QueryResult | None:
        if not targets:
            return None
        token_parts: list[str] = []
        for target in targets:
            if "." in target:
                cls_part, member_part = target.rsplit(".", 1)
                token_parts.append(cls_part.rsplit(".", 1)[-1])
                token_parts.append(member_part)
            else:
                token_parts.append(target)
        needles = _normalize_needles(token_parts)
        candidates: set[str] = set()
        external_seeds: list[tuple[str, _ImportFilter]] = []
        for path in scope.paths:
            try:
                raw = path.read_bytes()
            except OSError:
                return None
            if needles and _contains_any_token(raw, needles):
                return None
            for name_bytes in _SYMBOL_DEF_RE.findall(raw):
                candidates.add(name_bytes.decode("ascii"))
            for name_bytes in _TOP_ASSIGN_RE.findall(raw):
                candidates.add(name_bytes.decode("ascii"))
            if needles:
                external_seeds.extend(
                    _extract_relevant_imports(
                        raw, _EMPTY_NAMED_IMPORTS, _REPO_IMPORT_CONTEXT
                    )
                )
        if needles and scope.external_modules_may_contain(external_seeds, needles):
            return None
        return scope.build_not_found_batch("symbol", targets, candidates)


ABSENT_CLASS_PRECHECK = AbsentClassPrecheck()
ABSENT_SYMBOL_PRECHECK = AbsentSymbolPrecheck()


def run_fast_absent_precheck(
    precheck: FastAbsentPrecheck,
    root_path: Path,
    targets: Sequence[str],
    *,
    subtrees: Sequence[str] = (),
    include_tests: bool = False,
    min_files: int = _MIN_FILES_FOR_FAST_ABSENT,
) -> tuple[QueryResult, str] | None:
    """Run `precheck` on `root_path` and return `(result, coverage)` when proven absent."""
    scope = FastAbsentScope.discover(
        root_path,
        include_tests=include_tests,
        subtrees=subtrees,
        min_files=min_files,
    )
    if scope is None:
        return None
    result = precheck.check(scope, targets)
    if result is None:
        return None
    return result, scope.coverage()
