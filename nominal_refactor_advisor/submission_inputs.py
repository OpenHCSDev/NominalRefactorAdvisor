"""Consumer source bytes and logical rosters captured before heavy work queues.

ReceiptJournal retains these inputs separately from its producer code. The
corpus keeps each root's own module identities: selecting repository readers
must not accidentally admit a hidden directory selected by another root.
"""

from __future__ import annotations

import subprocess
from abc import ABC
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_tools import (
    FileStat,
    ParsedModule,
    ParsedModuleSet,
    PythonModuleInputs,
    SourceModule,
    python_module_path_identities_for_roots,
)
from nominal_refactor_advisor.cache_checkout import lexical_absolute_path
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


@dataclass(frozen=True)
class DiffInvocation(DataclassJsonReport):
    """The public diff API's actual selectors and scope options, before scope expansion."""

    requested_paths: tuple[str, ...]
    working_directory: str
    context_roots: tuple[str, ...]
    auto_context_root: bool
    class_complete: bool
    class_complete_allow: tuple[str, ...]
    target_class_tokens: tuple[str, ...]
    use_parse_cache: bool
    cache_dir: str | None
    analysis_workers: int


@dataclass(frozen=True)
class SubmittedGitRef:
    """Requested spelling, exact tip, submitted HEAD and its execution fork point."""

    repo_root: Path
    requested_ref: str
    requested_tip: str
    head_commit: str
    merge_base: str

_GIT_TOPLEVEL_ARGS = ("rev-parse", "--show-toplevel")


def _run_git(repo_root: Path, args: Sequence[str]) -> str:
    completed = subprocess.run(
        ("git", "-C", str(repo_root), *args),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {completed.returncode}): {detail}"
        )
    return completed.stdout


def capture_diff_ref(requested_paths: Sequence[Path], base_ref: str) -> SubmittedGitRef:
    """Resolve distinct requested-tip, HEAD and fork-point identities."""
    anchor = (requested_paths[0] if requested_paths else Path.cwd()).resolve()
    anchor_dir = anchor if anchor.is_dir() else anchor.parent
    repo_root = Path(_run_git(anchor_dir, _GIT_TOPLEVEL_ARGS).strip()).resolve()
    requested_tip = _run_git(
        repo_root, ("rev-parse", "--verify", f"{base_ref}^{{commit}}")
    ).strip()
    head_commit = _run_git(repo_root, ("rev-parse", "--verify", "HEAD^{commit}")).strip()
    merge_base = _run_git(repo_root, ("merge-base", requested_tip, head_commit)).strip()
    return SubmittedGitRef(repo_root, base_ref, requested_tip, head_commit, merge_base)


class _GitDiffStatus(ABC, metaclass=AutoRegisterMeta):
    """Git `--name-status --no-renames` status decoded once at the git boundary."""

    __registry_key__ = "code"
    code: ClassVar[str]

    @classmethod
    def record(
        cls,
        rel_path: str,
        present: list[str],
        restore: list[str],
        added: list[str],
    ) -> None:
        del added
        present.append(rel_path)
        restore.append(rel_path)

    @classmethod
    def decode(cls, raw_code: str) -> type[_GitDiffStatus]:
        return cls.__registry__.get(raw_code, _GitModifiedStatus)


class _GitAddedStatus(_GitDiffStatus):
    code = "A"

    @classmethod
    def record(
        cls,
        rel_path: str,
        present: list[str],
        restore: list[str],
        added: list[str],
    ) -> None:
        del restore
        present.append(rel_path)
        added.append(rel_path)


class _GitDeletedStatus(_GitDiffStatus):
    code = "D"

    @classmethod
    def record(
        cls,
        rel_path: str,
        present: list[str],
        restore: list[str],
        added: list[str],
    ) -> None:
        del present, added
        restore.append(rel_path)


class _GitModifiedStatus(_GitDiffStatus):
    code = "M"


@dataclass(frozen=True)
class _GitPythonDiffChanges:
    """Git diff against `base_commit` (with `--no-renames`), decoded once at the boundary."""

    present_in_head: tuple[str, ...]
    restore_from_base: tuple[str, ...]
    added_since_base: tuple[str, ...]
    renamed: Mapping[str, str] = field(default_factory=dict)
    """Each base path git pairs with a head path as a rename (`git diff -M`), old to new: a moved
    file is the same code, so its base findings and base source are compared at its new path."""

    def head_path(self, base_path: str) -> str:
        """Where `base_path`'s code lives at head: its rename target, or itself."""
        return self.renamed.get(base_path, base_path)

    @property
    def base_path_of(self) -> dict[str, str]:
        """Each renamed file's head path, to the base path it was moved from."""
        return {new: old for old, new in self.renamed.items()}

    @staticmethod
    def renames(repo_root: Path, base_commit: str) -> dict[str, str]:
        """Git's rename pairs since `base_commit`, old path to new."""
        output = _run_git(
            repo_root,
            ("diff", "-M", "--diff-filter=R", "--name-status", base_commit, "--", "*.py"),
        )
        pairs: dict[str, str] = {}
        for raw_line in output.splitlines():
            _status, old, new = raw_line.strip().split("\t")
            pairs[old] = new
        return pairs

    @classmethod
    def from_repo(cls, repo_root: Path, base_commit: str) -> _GitPythonDiffChanges:
        output = _run_git(
            repo_root,
            ("diff", "--no-renames", "--name-status", base_commit, "--", "*.py"),
        )
        present: list[str] = []
        restore: list[str] = []
        added: list[str] = []
        for raw_line in output.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            raw_code, _, rel_path = line.partition("\t")
            if not raw_code or not rel_path:
                continue
            _GitDiffStatus.decode(raw_code).record(rel_path, present, restore, added)
        return cls(
            present_in_head=tuple(sorted(set(present))),
            restore_from_base=tuple(sorted(set(restore))),
            added_since_base=tuple(sorted(set(added))),
            renamed=cls.renames(repo_root, base_commit),
        )


@dataclass(frozen=True)
class SubmittedModule:
    """One exact byte sequence with the first declaring root's logical identity."""

    identity: PythonModulePathIdentity
    content: bytes
    stat: FileStat

    @classmethod
    def capture(cls, identity: PythonModulePathIdentity) -> SubmittedModule:
        return cls(identity, identity.path.read_bytes(), PythonModuleInputs.current().file_stat(identity.path))

    @cached_property
    def source_module(self) -> SourceModule:
        # read_source_text's contract is exact UTF-8 without newline translation.
        return self.for_identity(self.identity)

    def for_identity(self, identity: PythonModulePathIdentity) -> SourceModule:
        return SourceModule.from_path_identity(identity, self.content.decode())


@dataclass(frozen=True)
class SubmittedSourceRoot:
    """The complete admitted reader roster for one already resolved source root."""

    root: Path
    resolved_root: Path
    analysis_root: Path
    identities: tuple[PythonModulePathIdentity, ...]

    @classmethod
    def capture(cls, root: Path) -> SubmittedSourceRoot:
        identities = python_module_path_identities_for_roots(
            (root,), source_policy=PythonSourcePathPolicy(include_tests=True)
        )
        for identity in identities:
            # Path resolution is an input too; populate the existing identity's
            # cached projection now, rather than resolving a moved link later.
            identity.resolved_path
            identity.declared_import_root
            identity.declared_resolved_path
        return cls(
            root, root.resolve(strict=True),
            PythonModulePathIdentity.analysis_root_for_scan_root(root), identities,
        )

    @cached_property
    def _identities_by_path(self) -> dict[Path, PythonModulePathIdentity]:
        return {identity.path: identity for identity in self.identities}

    @cached_property
    def _identities_by_directory(self) -> dict[Path, tuple[PythonModulePathIdentity, ...]]:
        directories: dict[Path, list[PythonModulePathIdentity]] = {}
        for identity in self.identities:
            for parent in identity.path.parents:
                if parent != self.root and not parent.is_relative_to(self.root):
                    break
                directories.setdefault(parent, []).append(identity)
        return {path: tuple(identities) for path, identities in directories.items()}

    def identity(self, path: Path) -> PythonModulePathIdentity:
        return self._identities_by_path[path]

    def identities_beneath(self, root: Path) -> tuple[PythonModulePathIdentity, ...]:
        if root == self.root:
            return self.identities
        if root in self._identities_by_path:
            return (self._identities_by_path[root],)
        if root not in self._identities_by_directory:
            raise ValueError(f"Source subroot was not captured before submission: {root}")
        return self._identities_by_directory[root]


@dataclass(frozen=True)
class SubmittedInputReceipt:
    """Small derived status metadata; transitions do not rewrite source bytes."""

    roots: tuple[Path, ...]
    module_count: int
    source_bytes: int


@dataclass(frozen=True)
class SubmittedSourceCorpus(PythonModuleInputs):
    """Complete primary/context reader rosters, sharing one copy of each source."""

    root_sources: tuple[SubmittedSourceRoot, ...]
    files: tuple[SubmittedModule, ...]

    @classmethod
    def capture(cls, roots: Iterable[Path]) -> SubmittedSourceCorpus:
        logical_roots = tuple(dict.fromkeys(lexical_absolute_path(root) for root in roots))
        root_sources = tuple(SubmittedSourceRoot.capture(root) for root in logical_roots)
        files: dict[Path, SubmittedModule] = {}
        for root_source in root_sources:
            for identity in root_source.identities:
                if identity.resolved_path not in files:
                    files[identity.resolved_path] = SubmittedModule.capture(identity)
        return cls(root_sources, tuple(files.values()))

    @property
    def roots(self) -> tuple[Path, ...]:
        return tuple(source.root for source in self.root_sources)

    @property
    def receipt(self) -> SubmittedInputReceipt:
        return SubmittedInputReceipt(self.roots, len(self.files), sum(len(file.content) for file in self.files))

    @cached_property
    def _files_by_resolved_path(self) -> dict[Path, SubmittedModule]:
        return {file.identity.resolved_path: file for file in self.files}

    @cached_property
    def _roots_by_path(self) -> dict[Path, SubmittedSourceRoot]:
        return {source.root: source for source in self.root_sources}

    @cached_property
    def modules(self) -> tuple[SourceModule, ...]:
        return tuple(file.source_module for file in self.files)

    @cached_property
    def parsed_modules(self) -> ParsedModuleSet:
        """Parse captured bytes; no live discovery, stat or module resolution."""
        return ParsedModuleSet.of(self._parsed_module(file.identity) for file in self.files)

    @cached_property
    def _parsed_by_identity(self) -> dict[PythonModulePathIdentity, ParsedModule]:
        return {}

    def _parsed_module(self, identity: PythonModulePathIdentity) -> ParsedModule:
        parsed = self._parsed_by_identity
        if identity not in parsed:
            file = self._files_by_resolved_path[identity.resolved_path]
            parsed[identity] = file.for_identity(identity).parse()
        return parsed[identity]

    def _source_root(self, root: Path) -> SubmittedSourceRoot:
        source = next(
            (self._roots_by_path[path] for path in (root, *root.parents)
             if path in self._roots_by_path),
            None,
        )
        if source is None:
            raise ValueError(f"Source root was not captured before submission: {root}")
        return source

    @cached_property
    def _identities_by_logical_path(self) -> dict[Path, PythonModulePathIdentity]:
        return {
            identity.path: identity
            for source in self.root_sources
            for identity in source.identities
        }

    def paths(self, root: Path, policy: PythonSourcePathPolicy) -> tuple[Path, ...]:
        root = lexical_absolute_path(root)
        return tuple(
            identity.path for identity in self._source_root(root).identities_beneath(root)
            if policy.allows_file_path(identity.path)
        )

    def identity(self, path: Path, root: Path) -> PythonModulePathIdentity:
        return self._source_root(lexical_absolute_path(root)).identity(lexical_absolute_path(path))

    def read_bytes(self, path: Path) -> bytes:
        return self._files_by_resolved_path[self.normalized_path(path)].content

    def read_text(self, path: Path) -> str:
        file = self._files_by_resolved_path[self.normalized_path(path)]
        return file.source_module.source

    def file_stat(self, path: Path) -> FileStat:
        return self._files_by_resolved_path[self.normalized_path(path)].stat

    def normalized_path(self, path: Path) -> Path:
        path = lexical_absolute_path(path)
        if path in self._identities_by_logical_path:
            return self._identities_by_logical_path[path].resolved_path
        # Diagnostic paths outside the reader domain remain absolute identities;
        # this projects names, not source access. Reads still require a retained file.
        return next(
            (self._roots_by_path[root].resolved_root / path.relative_to(root)
             for root in (path, *path.parents) if root in self._roots_by_path),
            path,
        )

    def is_file(self, path: Path) -> bool:
        return lexical_absolute_path(path) in self._identities_by_logical_path

    def analysis_root(self, root: Path) -> Path:
        root = lexical_absolute_path(root)
        source = self._source_root(root)
        if root == source.root:
            return source.analysis_root
        return root.parent if self.is_file(root) else root

    def selected_modules(
        self, roots: Iterable[Path], policy: PythonSourcePathPolicy
    ) -> ParsedModuleSet:
        """Project retained root rosters; an explicitly captured root owns its roster."""
        selected: list[ParsedModule] = []
        seen: set[Path] = set()
        for selected_root in roots:
            root = lexical_absolute_path(selected_root)
            source = self._source_root(root)
            for identity in source.identities_beneath(root):
                path = identity.path
                if (
                    identity.resolved_path not in seen
                    and policy.allows_file_path(path)
                ):
                    selected.append(self._parsed_module(identity))
                    seen.add(identity.resolved_path)
        return ParsedModuleSet.of(selected)
