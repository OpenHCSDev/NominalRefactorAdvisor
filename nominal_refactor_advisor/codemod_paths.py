from __future__ import annotations
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from nominal_refactor_advisor.source_identity import resolved_source_path_text, source_path_text
class ExactSourcePathResolution:
    @staticmethod
    def matching_paths(requested_path: str, projection: SourcePathCandidateSet) -> tuple[str, ...]:
        return (requested_path,) if requested_path in projection.path_set else ()

class NormalizedSourcePathResolution(ExactSourcePathResolution):
    @classmethod
    def matching_paths(cls, requested_path: str, projection: SourcePathCandidateSet) -> tuple[str, ...]:
        if (exact_matches := super().matching_paths(requested_path, projection)): return exact_matches
        return projection.paths_by_posix.get(source_path_text(requested_path), ())

class ResolvedSourcePathResolution(NormalizedSourcePathResolution):
    @classmethod
    def matching_paths(cls, requested_path: str, projection: SourcePathCandidateSet) -> tuple[str, ...]:
        if (textual_matches := super().matching_paths(requested_path, projection)): return textual_matches
        return projection.paths_by_resolved.get(resolved_source_path_text(requested_path), ())

class RelativeSuffixSourcePathResolution(ResolvedSourcePathResolution):
    @classmethod
    def matching_paths(cls, requested_path: str, projection: SourcePathCandidateSet) -> tuple[str, ...]:
        if (resolved_matches := super().matching_paths(requested_path, projection)): return resolved_matches
        requested = Path(requested_path)
        if requested.is_absolute(): return ()
        suffix = f'/{requested.as_posix()}'
        return tuple((candidate for candidate, candidate_posix in projection.rows_by_name.get(requested.name, ()) if candidate_posix.endswith(suffix)))
@dataclass(frozen=True)
class SourcePathCandidateSet:
    paths: tuple[str, ...]
    @classmethod
    def from_paths(cls, candidate_paths): return _source_path_candidate_set(candidate_paths)
    @cached_property
    def path_set(self) -> frozenset[str]: return frozenset(self.paths)
    @cached_property
    def normalized_rows(self) -> tuple[tuple[str, str], ...]: return tuple(((candidate, source_path_text(candidate)) for candidate in self.paths))
    @cached_property
    def resolved_rows(self) -> tuple[tuple[str, str], ...]: return tuple(((candidate, resolved_source_path_text(candidate)) for candidate in self.paths))
    @cached_property
    def paths_by_posix(self) -> Mapping[str, tuple[str, ...]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for candidate, candidate_posix in self.normalized_rows: grouped[candidate_posix].append(candidate)
        return {key: tuple(items) for key, items in grouped.items()}
    @cached_property
    def paths_by_resolved(self) -> Mapping[str, tuple[str, ...]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for candidate, candidate_resolved in self.resolved_rows: grouped[candidate_resolved].append(candidate)
        return {key: tuple(items) for key, items in grouped.items()}
    @cached_property
    def rows_by_name(self) -> Mapping[str, tuple[tuple[str, str], ...]]:
        grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for candidate, candidate_posix in self.normalized_rows: grouped[Path(candidate_posix).name].append((candidate, candidate_posix))
        return {key: tuple(items) for key, items in grouped.items()}

@lru_cache(maxsize=128)
def _source_path_candidate_set(candidate_paths: tuple[str, ...]) -> SourcePathCandidateSet: return SourcePathCandidateSet(tuple(sorted(set(candidate_paths))))
@dataclass(frozen=True)
class SourcePathCandidateAuthority:
    requested_path: str
    candidate_set: SourcePathCandidateSet
    @classmethod
    def from_source_index(cls, requested_path, source_index): return cls(requested_path=requested_path, candidate_set=SourcePathCandidateSet.from_paths(source_index.target_file_paths))

@dataclass(frozen=True)
class SourcePathResolutionAuthority(SourcePathCandidateAuthority):
    def optional_path(self) -> str | None: return None if (matches := self.matching_paths())[1:] else (matches + (None,))[0]
    def required_path(self) -> str:
        if len((matches := self.matching_paths())) == 1: return matches[0]
        if not matches: raise ValueError(f'Source path {self.requested_path!r} did not resolve to any indexed source file')
        raise ValueError(f'Source path {self.requested_path!r} resolved to multiple indexed source files: {matches!r}')
    def matching_paths(self) -> tuple[str, ...]: return RelativeSuffixSourcePathResolution.matching_paths(self.requested_path, self.candidate_set)

@dataclass(frozen=True)
class SourceCreationPathAuthority(SourcePathCandidateAuthority):
    def required_path(self) -> str: return self.importable(self.resolved_path())
    def resolved_path(self) -> str:
        if (requested := Path(self.requested_path)).is_absolute(): return requested.as_posix()
        if len((parent_matches := self.parent_matches(requested))) == 1: return parent_matches[0]
        if len(parent_matches) > 1: raise ValueError(f'New source path {self.requested_path!r} resolved to multiple candidate locations: {parent_matches!r}')
        return requested.as_posix()
    def importable(self, path: str) -> str:
        existing = frozenset(self.candidate_set.paths)
        for directory in Path(path).parents:
            if directory.name and (shadow := directory.with_suffix('.py').as_posix()) in existing:
                raise ValueError(f"New source path {path!r} is under {directory.as_posix()!r}, but {shadow!r} is the module of that name, so the new file would never import; move that module's names out first")
        return path
    def parent_matches(self, requested: Path) -> tuple[str, ...]:
        if (requested_parent := requested.parent.as_posix()) in ('', '.'): return ()
        suffix = f'/{requested_parent}'
        return tuple(sorted({(Path(candidate).parent / requested.name).as_posix() for candidate in self.candidate_set.paths if Path(candidate).parent.as_posix() == requested_parent or Path(candidate).parent.as_posix().endswith(suffix)}))
