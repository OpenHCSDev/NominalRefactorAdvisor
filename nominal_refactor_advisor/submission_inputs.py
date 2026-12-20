"""Consumer source bytes and logical rosters captured before heavy work queues.

ReceiptJournal retains these inputs separately from its producer code. The
corpus keeps each root's own module identities: selecting repository readers
must not accidentally admit a hidden directory selected by another root.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import re
import stat
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, SubmittedAnalysisPathScope
from nominal_refactor_advisor.heavy_run_envelope import ActivatedCorpus, SubmittedInputReceipt as SubmittedInputReceipt
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory
from nominal_refactor_advisor.ast_tools import (
    FileStat,
    ParsedModule,
    ParsedModuleSet,
    PythonModuleInputs,
    SourceModule,
    python_module_path_identities_for_roots,
)
from nominal_refactor_advisor.cache_checkout import lexical_absolute_path
from nominal_refactor_advisor.json_reports import DataclassJsonReport, json_report_field_metadata, json_report_property
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.source_identity import (
    PACKAGE_INIT_FILE_NAME,
    PythonSourcePathPolicy,
    SourceRoot,
)


@dataclass(frozen=True)
class DiffInvocation(DataclassJsonReport):
    """The public diff API's actual selectors and scope options, before scope expansion."""

    requested_paths: tuple[str, ...]
    working_directory: str
    context_roots: tuple[str, ...]
    auto_context_root: bool
    class_complete: bool
    target_class_tokens: tuple[str, ...]
    use_parse_cache: bool
    cache_dir: str | None
    analysis_workers: int


@dataclass(frozen=True, kw_only=True)
class DiffInvocationFields:
    """The submitted selector authority shared by execution, receipts and reuse."""

    invocation: DiffInvocation


@dataclass(frozen=True, kw_only=True)
class SubmittedDiffSelectionFields(DiffInvocationFields):
    """The source policy and untracked roster captured for one diff invocation."""

    source_policy: PythonSourcePathPolicy
    untracked_paths: tuple[str, ...]


@dataclass(frozen=True)
class SubmittedGitRef(DataclassJsonReport):
    """Requested spelling, exact tip, submitted HEAD and its execution fork point."""

    repo_root: Path = field(metadata=json_report_field_metadata(included=False))
    requested_ref: str
    requested_tip: str
    head_commit: str
    merge_base: str

    @json_report_property(field_name='repo_root')
    def repo_root_text(self) -> str:
        return str(self.repo_root)

_GIT_TOPLEVEL_ARGS = ("rev-parse", "--show-toplevel")


def _run_git(repo_root: Path, args: Sequence[str]) -> str:
    completed = subprocess.run(
        ("git", "-C", str(repo_root), *args),
        capture_output=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr.strip() or completed.stdout.strip()).decode('utf-8')
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {completed.returncode}): {detail}"
        )
    return completed.stdout.decode('utf-8')


def capture_diff_ref(requested_paths: Sequence[Path], base_ref: str) -> SubmittedGitRef:
    """Resolve distinct requested-tip, HEAD and fork-point identities."""
    anchor = (
        ExecutionWorkingDirectory.resolve(requested_paths[0])
        if requested_paths
        else ExecutionWorkingDirectory.current()
    ).resolve()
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
    __registry__: ClassVar[Mapping[str, type[_GitDiffStatus]]]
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
    def _from_diff_output(
        cls,
        output: str,
        renamed: Mapping[str, str],
    ) -> _GitPythonDiffChanges:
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
            renamed=renamed,
        )

    @classmethod
    def from_repo(cls, repo_root: Path, base_commit: str) -> _GitPythonDiffChanges:
        output = _run_git(
            repo_root,
            ("diff", "--no-renames", "--name-status", base_commit, "--", "*.py"),
        )
        return cls._from_diff_output(output, cls.renames(repo_root, base_commit))

    @classmethod
    def from_commit_range(
        cls,
        repo_root: Path,
        base_commit: str,
        head_commit: str,
    ) -> _GitPythonDiffChanges:
        output = _run_git(
            repo_root,
            ("diff", "--no-renames", "--name-status", base_commit, head_commit, "--", "*.py"),
        )
        return cls._from_diff_output(output, {})


def _git_untracked_python_paths(repo_root: Path) -> tuple[str, ...]:
    output = _run_git(
        repo_root,
        ("ls-files", "--others", "--exclude-standard", "--", "*.py"),
    )
    return tuple(sorted({line.strip() for line in output.splitlines() if line.strip()}))


@dataclass(frozen=True)
class _DiscoveredDiffScope:
    """Changed Python files split into head and base report boundaries."""

    head_files: tuple[str, ...]
    base_files: tuple[str, ...]
    omitted_changed_files: tuple[str, ...] = field(default=(), kw_only=True)

    @property
    def changed_files(self) -> tuple[str, ...]:
        return tuple(sorted({*self.head_files, *self.base_files}))


def _filter_rel_paths_for_request(
    resolved_root: Path,
    candidates: set[str],
    explicit_dirs: Sequence[Path],
    source_policy: PythonSourcePathPolicy,
    *,
    explicit_files: frozenset[str] = frozenset(),
    require_on_disk: bool,
) -> tuple[str, ...]:
    selected: list[str] = []
    for rel_posix in sorted(candidates):
        abs_path = resolved_root / rel_posix
        if require_on_disk and not abs_path.is_file():
            continue
        if (
            explicit_dirs
            and rel_posix not in explicit_files
            and not any(
                abs_path.is_relative_to(directory) for directory in explicit_dirs
            )
        ):
            continue
        if not source_policy.allows_file_path(abs_path):
            continue
        selected.append(rel_posix)
    return tuple(selected)


def _discover_diff_scope(
    repo_root: Path,
    base_commit: str,
    requested_paths: Sequence[Path],
    source_policy: PythonSourcePathPolicy,
    *,
    git_changes: _GitPythonDiffChanges,
    untracked_paths: tuple[str, ...],
) -> _DiscoveredDiffScope:
    resolved_root = repo_root.resolve()
    explicit_files: list[str] = []
    explicit_dirs: list[Path] = []
    for raw_path in requested_paths:
        resolved = raw_path.resolve()
        if resolved.is_file():
            if resolved.suffix == ".py":
                explicit_files.append(resolved.relative_to(resolved_root).as_posix())
        elif resolved.is_dir() and resolved != resolved_root:
            explicit_dirs.append(resolved)

    all_repo_head = set(
        _filter_rel_paths_for_request(
            resolved_root,
            {*git_changes.present_in_head, *untracked_paths},
            (),
            source_policy,
            require_on_disk=True,
        )
    )
    all_repo_base = set(
        _filter_rel_paths_for_request(
            resolved_root,
            set(git_changes.restore_from_base),
            (),
            source_policy,
            require_on_disk=False,
        )
    )
    all_repo_changed = all_repo_head | all_repo_base

    if explicit_files and not explicit_dirs:
        head_files = tuple(sorted(set(explicit_files)))
        base_files = _existing_at_ref(resolved_root, base_commit, head_files)
    else:
        explicit_file_set = frozenset(explicit_files)
        head_candidates = {
            *git_changes.present_in_head,
            *untracked_paths,
            *explicit_files,
        }
        base_candidates = {
            *git_changes.restore_from_base,
            *_existing_at_ref(resolved_root, base_commit, explicit_files),
        }
        head_files = _filter_rel_paths_for_request(
            resolved_root,
            head_candidates,
            explicit_dirs,
            source_policy,
            explicit_files=explicit_file_set,
            require_on_disk=True,
        )
        base_files = _filter_rel_paths_for_request(
            resolved_root,
            base_candidates,
            explicit_dirs,
            source_policy,
            explicit_files=explicit_file_set,
            require_on_disk=False,
        )
    omitted = tuple(sorted(all_repo_changed - set(head_files) - set(base_files)))
    return _DiscoveredDiffScope(
        head_files=head_files,
        base_files=base_files,
        omitted_changed_files=omitted,
    )


def _git_show_batch(
    repo_root: Path,
    base_commit: str,
    rel_paths: Sequence[str],
) -> dict[str, str]:
    """Read exact UTF-8 blob contents at `base_commit` in one `git cat-file --batch` call."""
    if not rel_paths:
        return {}
    specs = "".join(f"{base_commit}:{path}\n" for path in rel_paths).encode("utf-8")
    completed = subprocess.run(
        ("git", "-C", str(repo_root), "cat-file", "--batch"),
        input=specs,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr.strip() or completed.stdout.strip()).decode("utf-8", errors="replace")
        raise RuntimeError(
            f"git cat-file --batch failed (exit {completed.returncode}): {detail}"
        )
    raw = memoryview(completed.stdout)
    offset = 0
    sources: dict[str, str] = {}
    for path in rel_paths:
        newline = completed.stdout.find(b"\n", offset)
        if newline < 0:
            raise RuntimeError(f"git cat-file --batch truncated before {base_commit}:{path}")
        header = bytes(raw[offset:newline]).decode("utf-8")
        offset = newline + 1
        parts = header.split(" ")
        if len(parts) != 3 or parts[1] != "blob":
            raise RuntimeError(f"git show {base_commit}:{path} failed: {header}")
        size = int(parts[2])
        end = offset + size
        if end > len(raw):
            raise RuntimeError(f"git cat-file --batch truncated body for {base_commit}:{path}")
        sources[path] = bytes(raw[offset:end]).decode("utf-8")
        offset = end + 1
    return sources


def _existing_at_ref(
    repo_root: Path,
    base_commit: str,
    rel_paths: Sequence[str],
) -> tuple[str, ...]:
    if not rel_paths:
        return ()
    output = _run_git(
        repo_root,
        ("ls-tree", "--name-only", base_commit, "--", *rel_paths),
    )
    return tuple(sorted(line.strip() for line in output.splitlines() if line.strip()))


_DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _git_changed_lines_by_file(
    repo_root: Path,
    base_commit: str,
    changed_files: Sequence[str],
    untracked_paths: Sequence[str],
) -> tuple[dict[str, frozenset[int]], frozenset[str]]:
    """Collect modified line numbers in head per changed file plus whole-file additions. Git
    pairs a moved file with its old path (`-M`), so a move writes only the lines it changed."""

    whole_files = frozenset(untracked_paths)
    tracked = tuple(path for path in changed_files if path not in whole_files)
    if not tracked:
        return {}, whole_files
    output = _run_git(
        repo_root,
        ("diff", "-M", "-U0", base_commit, "--", *tracked),
    )
    lines_by_file: dict[str, set[int]] = defaultdict(set)
    current_file = ""
    for raw_line in output.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
            continue
        if not current_file or not raw_line.startswith("@@ "):
            continue
        match = _DIFF_HUNK_RE.match(raw_line)
        if match is None:
            continue
        start = int(match.group(1))
        count_text = match.group(2)
        count = 1 if count_text is None else int(count_text)
        if count == 0:
            if start > 0:
                lines_by_file[current_file].add(start)
        else:
            lines_by_file[current_file].update(range(start, start + count))
    return (
        {path: frozenset(nums) for path, nums in lines_by_file.items()},
        whole_files,
    )


class DiffInputSelection(ABC):
    """The Git boundary is live before submission and retained during execution."""

    @classmethod
    def current(cls) -> DiffInputSelection:
        return _DIFF_INPUT_SELECTION.get()

    @abstractmethod
    def resolve(
        self, invocation: DiffInvocation, base_ref: str, policy: PythonSourcePathPolicy,
    ) -> SubmittedDiffInputs: ...


class LiveDiffInputs(DiffInputSelection):
    def resolve(
        self, invocation: DiffInvocation, base_ref: str, policy: PythonSourcePathPolicy,
    ) -> SubmittedDiffInputs:
        return SubmittedDiffInputs.capture(invocation, base_ref, policy)


@dataclass(frozen=True)
class SubmittedDiffInputs(DiffInputSelection, SubmittedDiffSelectionFields):
    """Decoded Git facts and exact UTF-8 base text captured before enqueueing."""

    submitted_ref: SubmittedGitRef
    changes: _GitPythonDiffChanges
    diff_scope: _DiscoveredDiffScope
    context_roots: tuple[Path, ...]
    head_scope: SubmittedAnalysisPathScope | None
    base_scope: SubmittedAnalysisPathScope | None
    base_sources: dict[str, str]
    changed_lines: dict[str, frozenset[int]]
    whole_files: frozenset[str]

    @classmethod
    def capture(
        cls, invocation: DiffInvocation, base_ref: str, policy: PythonSourcePathPolicy,
    ) -> SubmittedDiffInputs:
        requested = tuple(Path(path) for path in invocation.requested_paths)
        ref = capture_diff_ref(requested, base_ref)
        root, base = ref.repo_root, ref.merge_base
        changes = _GitPythonDiffChanges.from_repo(root, base)
        untracked = _git_untracked_python_paths(root)
        scope = _discover_diff_scope(
            root, base, requested, policy, git_changes=changes, untracked_paths=untracked,
        )
        context = (
            AnalysisPathScope.from_requested_roots(requested, auto_context=True).analysis_roots
            if invocation.auto_context_root and requested else ()
        ) + tuple(Path(path) for path in invocation.context_roots)

        def capture_scope(files: tuple[str, ...]) -> SubmittedAnalysisPathScope | None:
            if not files:
                return None
            return SubmittedAnalysisPathScope.capture(AnalysisPathScope.from_requested_roots(
                tuple((root / path).resolve() for path in files),
                context_roots=context, auto_context=invocation.auto_context_root,
            ))

        lines, whole = _git_changed_lines_by_file(root, base, scope.changed_files, untracked)
        base_paths = tuple(sorted({*changes.restore_from_base, *scope.base_files}))
        sources = _git_show_batch(root, base, base_paths)
        return cls(
            invocation=invocation, submitted_ref=ref, source_policy=policy,
            changes=changes, untracked_paths=untracked, diff_scope=scope,
            context_roots=context, head_scope=capture_scope(scope.head_files),
            base_scope=capture_scope(scope.base_files), base_sources=sources,
            changed_lines=lines, whole_files=whole,
        )

    @property
    def reader_roots(self) -> tuple[Path, ...]:
        """Repository and diff-scope roots that diff-base execution reads from the submitted corpus."""
        roots: list[Path] = [self.submitted_ref.repo_root, *self.context_roots]
        if self.head_scope is not None:
            roots.extend(self.head_scope.analysis_roots)
            roots.extend(self.head_scope.report_roots)
        return tuple(dict.fromkeys(roots))

    def resolve(
        self, invocation: DiffInvocation, base_ref: str, policy: PythonSourcePathPolicy,
    ) -> SubmittedDiffInputs:
        if (invocation, base_ref, policy) != (
            self.invocation, self.submitted_ref.requested_ref, self.source_policy,
        ):
            raise ValueError('Execution diff selectors differ from the submitted inputs')
        return self

    @contextmanager
    def activated(self) -> Iterator[None]:
        token = _DIFF_INPUT_SELECTION.set(self)
        try:
            yield
        finally:
            _DIFF_INPUT_SELECTION.reset(token)


_DIFF_INPUT_SELECTION: ContextVar[DiffInputSelection] = ContextVar(
    'diff_input_selection', default=LiveDiffInputs(),
)


@dataclass(frozen=True)
class SubmittedModule:
    """One exact byte sequence with the first declaring root's logical identity."""

    identity: PythonModulePathIdentity
    content: bytes
    stat: FileStat

    @classmethod
    def capture(cls, identity: PythonModulePathIdentity) -> SubmittedModule:
        with identity.path.open("rb") as stream:
            content = stream.read()
            status = os.fstat(stream.fileno())
        file_stat = FileStat(
            path=str(identity.path.absolute()),
            mtime_ns=status.st_mtime_ns,
            size=status.st_size,
        )
        return cls(identity, content, file_stat)

    @cached_property
    def source_module(self) -> SourceModule:
        # read_source_text's contract is exact UTF-8 without newline translation.
        return self.for_identity(self.identity)

    def for_identity(self, identity: PythonModulePathIdentity) -> SourceModule:
        return SourceModule.from_path_identity(identity, self.content.decode())


@dataclass(frozen=True)
class SubmittedSourceRoot(SourceRoot):
    """The complete admitted reader roster for one already resolved source root."""

    identities: tuple[PythonModulePathIdentity, ...]
    source_bases: tuple[Path, ...]

    @classmethod
    def capture(
        cls, root: Path, *, source_bases: tuple[Path, ...],
    ) -> SubmittedSourceRoot:
        identities = python_module_path_identities_for_roots(
            (root,), source_policy=PythonSourcePathPolicy(include_tests=True)
        )
        for identity in identities:
            # Path resolution is an input too; populate the existing identity's
            # cached projection now, rather than resolving a moved link later.
            identity.resolved_path
            identity.declared_import_root
            identity.declared_resolved_path
        admitted = SourceRoot.admit(root)
        return cls(
            admitted.root, admitted.resolved_root, admitted.mode, identities, source_bases,
        )

    @classmethod
    def capture_from_enclosing(
        cls,
        root: Path,
        *,
        source_bases: tuple[Path, ...],
        enclosing: SubmittedSourceRoot,
    ) -> SubmittedSourceRoot | None:
        """Project a non-hidden, non-symlinked subroot from an already-captured enclosing root."""
        try:
            relative = root.relative_to(enclosing.root)
        except ValueError:
            return None
        if not relative.parts or any(part.startswith(".") for part in relative.parts):
            return None
        admitted = SourceRoot.admit(root)
        if admitted.resolved_root != enclosing.resolved_root / relative:
            return None
        # Nested git repositories/submodules and gitignored subtrees maintain
        # their own file rosters outside the enclosing repository's git index.
        ancestor = root
        while ancestor != enclosing.root:
            if (ancestor / ".git").exists():
                return None
            ancestor = ancestor.parent
        raw: tuple[PythonModulePathIdentity, ...]
        if root in enclosing._identities_by_path:
            raw = (enclosing._identities_by_path[root],)
        elif root in enclosing._identities_by_directory:
            raw = enclosing._identities_by_directory[root]
        else:
            return None
        analysis_root = root.parent if stat.S_ISREG(admitted.mode) else root
        identities_list: list[PythonModulePathIdentity] = []
        package_dirs: dict[Path, bool] = {}
        for ident in raw:
            parent_dir = ident.path.parent
            is_pkg = package_dirs.get(parent_dir)
            if is_pkg is None:
                is_pkg = (parent_dir / PACKAGE_INIT_FILE_NAME).is_file()
                package_dirs[parent_dir] = is_pkg
            if is_pkg:
                identities_list.append(ident)
            else:
                recomputed = PythonModulePathIdentity.from_path(ident.path, analysis_root)
                recomputed.resolved_path
                recomputed.declared_import_root
                recomputed.declared_resolved_path
                identities_list.append(recomputed)
        return cls(
            admitted.root,
            admitted.resolved_root,
            admitted.mode,
            tuple(identities_list),
            source_bases,
        )

    @property
    def analysis_root(self) -> Path:
        return self.root.parent if stat.S_ISREG(self.mode) else self.root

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
class SubmittedSourceCorpus(PythonModuleInputs, ActivatedCorpus):
    """Complete primary/context reader rosters, sharing one copy of each source."""

    root_sources: tuple[SubmittedSourceRoot, ...]
    files: tuple[SubmittedModule, ...]

    def __getstate__(self) -> dict[str, object]:
        """Transport retained inputs, not derived parser/query caches, to children."""
        return {item.name: self.__dict__[item.name] for item in fields(self)}

    @classmethod
    def capture(cls, roots: Iterable[Path]) -> SubmittedSourceCorpus:
        logical_roots = tuple(dict.fromkeys(lexical_absolute_path(root) for root in roots))
        bases = {
            root: tuple(
                base.resolve(strict=True)
                for base in RepositoryQueryIndex.vendored_import_bases(root)
            )
            for root in logical_roots
        }
        for base in tuple(base for values in bases.values() for base in values):
            bases.setdefault(base, ())
        captured_by_root: dict[Path, SubmittedSourceRoot] = {}
        directory_roots: list[SubmittedSourceRoot] = []
        for root, source_bases in sorted(bases.items(), key=lambda item: len(item[0].parts)):
            projected: SubmittedSourceRoot | None = None
            for enclosing in directory_roots:
                projected = SubmittedSourceRoot.capture_from_enclosing(
                    root, source_bases=source_bases, enclosing=enclosing,
                )
                if projected is not None:
                    break
            captured_root = (
                projected
                if projected is not None
                else SubmittedSourceRoot.capture(root, source_bases=source_bases)
            )
            captured_by_root[root] = captured_root
            if stat.S_ISDIR(captured_root.mode):
                directory_roots.append(captured_root)
        root_sources = tuple(captured_by_root[root] for root in bases)
        unique_identities: list[PythonModulePathIdentity] = []
        seen_resolved: set[Path] = set()
        for root_source in root_sources:
            for identity in root_source.identities:
                if identity.resolved_path not in seen_resolved:
                    seen_resolved.add(identity.resolved_path)
                    unique_identities.append(identity)
        if len(unique_identities) >= 16:
            workers = min(16, max(4, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                captured_files = tuple(pool.map(SubmittedModule.capture, unique_identities))
        else:
            captured_files = tuple(SubmittedModule.capture(identity) for identity in unique_identities)
        return cls(root_sources, captured_files)

    def compiler_sources(self) -> Iterator[tuple[Path, bytes, FileStat]]:
        for source in self.files:
            yield source.identity.path, source.content, source.stat

    def for_baseline_providers(
        self,
        *,
        overridden_paths: frozenset[str],
        excluded_paths: frozenset[str],
        base_bytes_by_path: Mapping[str, bytes],
        exclude_tests: bool,
    ) -> SubmittedSourceCorpus:
        """Project this corpus onto immutable fork-point providers outside `overridden_paths`.

        Drops files that did not exist at the fork point (added/untracked) and non-scanned
        test files, restores fork-point bytes for modified in-repo providers, and normalizes
        `mtime_ns` to 1 so working-tree edits or touches never bust `ForkPointKey`.
        """
        retained: list[SubmittedModule] = []
        for module in self.files:
            path_str = str(module.identity.path)
            resolved_str = str(module.identity.resolved_path)
            if path_str in overridden_paths or resolved_str in overridden_paths:
                continue
            if path_str in excluded_paths or resolved_str in excluded_paths:
                continue
            if exclude_tests and PythonSourcePathPolicy.is_test_path(module.identity.path):
                continue
            content = base_bytes_by_path.get(path_str)
            if content is None:
                content = base_bytes_by_path.get(resolved_str, module.content)
            retained.append(
                SubmittedModule(
                    module.identity,
                    content,
                    FileStat(path=module.stat.path, mtime_ns=1, size=len(content)),
                )
            )
        return SubmittedSourceCorpus(self.root_sources, tuple(retained))

    @property
    def roots(self) -> tuple[Path, ...]:
        return tuple(source.root for source in self.root_sources)

    @cached_property
    def workload_digest(self) -> str:
        """Fast deterministic fingerprint of retained roots and module bytes."""
        digest = hashlib.sha256(b"nra-corpus-workload-v2\0")
        for root_source in self.root_sources:
            digest.update(
                f"R\0{root_source.root}\0{root_source.resolved_root}\0{root_source.mode}\0"
                f"{len(root_source.source_bases)}\0{len(root_source.identities)}\n".encode("utf-8")
            )
            for base in root_source.source_bases:
                digest.update(f"B\0{base}\n".encode("utf-8"))
            for identity in root_source.identities:
                digest.update(f"I\0{identity.path}\0{identity.import_name}\n".encode("utf-8"))
        for module in self.files:
            digest.update(
                f"M\0{module.identity.path}\0{module.identity.import_name}\0"
                f"{module.stat.path}\0{module.stat.mtime_ns}\0{module.stat.size}\0"
                f"{len(module.content)}\n".encode("utf-8")
            )
            digest.update(hashlib.sha256(module.content).digest())
        return digest.hexdigest()

    @property
    def receipt(self) -> SubmittedInputReceipt:
        return SubmittedInputReceipt(
            self.roots,
            len(self.files),
            sum(len(file.content) for file in self.files),
            self.workload_digest,
        )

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
        identities = {source.identity.path: source.identity for source in self.files}
        identities.update({
            identity.path: identity
            for source in self.root_sources
            for identity in source.identities
        })
        return identities

    def context_roots(self, live: Callable[[], tuple[Path, ...]]) -> tuple[Path, ...]:
        return self.roots

    @cached_property
    def _query_source_bases(self) -> tuple[Path, ...]:
        """Declared dependency roots across the complete captured reader domain."""
        return tuple(dict.fromkeys(
            base for source in self.root_sources for base in source.source_bases
        ))

    def query_reader[ReaderT](
        self,
        root: Path,
        policy: PythonSourcePathPolicy,
        live: Callable[[], ReaderT],
        captured: Callable[[tuple[SourceModule, ...], tuple[Path, ...]], ReaderT],
    ) -> ReaderT:
        self._source_root(lexical_absolute_path(root))
        return captured(
            self.selected_source_modules(self.context_roots(lambda: (root,)), policy),
            self._query_source_bases,
        )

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
        path = lexical_absolute_path(path)
        if path in self._roots_by_path:
            return stat.S_ISREG(self._roots_by_path[path].mode)
        return path in self._identities_by_logical_path

    def exists(self, path: Path) -> bool:
        path = lexical_absolute_path(path)
        self._source_root(path).identities_beneath(path)
        return True

    def is_dir(self, path: Path) -> bool:
        path = lexical_absolute_path(path)
        if path in self._roots_by_path:
            return stat.S_ISDIR(self._roots_by_path[path].mode)
        self._source_root(path).identities_beneath(path)
        return path not in self._identities_by_logical_path

    def analysis_root(self, root: Path) -> Path:
        root = lexical_absolute_path(root)
        source = self._source_root(root)
        if root == source.root:
            return source.analysis_root
        return root.parent if self.is_file(root) else root

    def _selected_identities(
        self, roots: Iterable[Path], policy: PythonSourcePathPolicy
    ) -> Iterator[PythonModulePathIdentity]:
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
                    seen.add(identity.resolved_path)
                    yield identity

    def selected_source_modules(
        self, roots: Iterable[Path], policy: PythonSourcePathPolicy
    ) -> tuple[SourceModule, ...]:
        """Project retained source texts without parsing ASTs."""
        return tuple(
            self._files_by_resolved_path[identity.resolved_path].for_identity(identity)
            for identity in self._selected_identities(roots, policy)
        )

    def selected_modules(
        self, roots: Iterable[Path], policy: PythonSourcePathPolicy
    ) -> ParsedModuleSet:
        """Project retained root rosters; an explicitly captured root owns its roster."""
        return ParsedModuleSet.of(
            self._parsed_module(identity)
            for identity in self._selected_identities(roots, policy)
        )
