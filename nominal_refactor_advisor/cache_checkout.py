"""Safe checkout-relative identities for relocatable derived caches."""

from __future__ import annotations

import io
import os
import pickle
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields as dataclass_fields
from functools import cached_property, lru_cache
from contextvars import ContextVar
from pathlib import Path, PosixPath, PurePath, PurePosixPath, PureWindowsPath, WindowsPath, PurePosixPath
from typing import BinaryIO

from nominal_refactor_advisor.scan_cache import ScanCache


@dataclass(frozen=True)
class CheckoutRoot:
    """Current filesystem facts needed by lexical checkout admission.

    Capture is deliberately uncached: changing a root between file and directory
    must invalidate an otherwise identical path query within the same scan.
    """

    path: Path
    is_file: bool

    @cached_property
    def posix_text(self) -> str:
        return self.path.as_posix()

    @cached_property
    def posix_prefix(self) -> str:
        text = self.posix_text
        return "/" if text == "/" else f"{text.rstrip('/')}/"

    @cached_property
    def resolved_posix_text(self) -> str:
        return self.path.resolve().as_posix()

    @cached_property
    def resolved_posix_prefix(self) -> str:
        text = self.resolved_posix_text
        return "/" if text == "/" else f"{text.rstrip('/')}/"

    @classmethod
    def capture(cls, root: Path | str) -> CheckoutRoot:
        path = lexical_absolute_path(root)
        return cls(path, path.is_file())

    def relative_path(self, candidate: Path) -> Path | None:
        if self.is_file:
            return Path(".") if candidate == self.path else None
        try:
            return candidate.relative_to(self.path)
        except ValueError:
            return None

    def relative_text(self, candidate_posix: str) -> str | None:
        """Fast POSIX prefix match avoiding `Path.relative_to` allocations."""
        if self.is_file:
            return "." if candidate_posix == self.posix_text else None
        prefix = self.posix_prefix
        if candidate_posix.startswith(prefix):
            return candidate_posix[len(prefix) :]
        if candidate_posix == self.posix_text:
            return "."
        return None

    def resolved_relative_text(self, resolved_candidate_posix: str) -> str | None:
        """Fallback POSIX prefix match after symlink resolution of roots or parent directories."""
        if self.is_file:
            return "." if resolved_candidate_posix == self.resolved_posix_text else None
        prefix = self.resolved_posix_prefix
        if resolved_candidate_posix.startswith(prefix):
            return resolved_candidate_posix[len(prefix) :]
        if resolved_candidate_posix == self.resolved_posix_text:
            return "."
        return None


def _resolved_candidate_forms(
    candidate_posix: str,
    roots: tuple[CheckoutRoot, ...],
) -> tuple[str, ...]:
    """Candidate spellings for symlink-mismatch fallback without dereferencing outside file symlinks."""
    forms: list[str] = [candidate_posix]
    parent_dir, sep, leaf = candidate_posix.rpartition("/")
    if sep and leaf:
        resolved_parent = Path(parent_dir or "/").resolve().as_posix()
        dir_resolved = f"/{leaf}" if resolved_parent == "/" else f"{resolved_parent.rstrip('/')}/{leaf}"
        if dir_resolved not in forms:
            forms.append(dir_resolved)
    candidate_path = Path(candidate_posix)
    if candidate_path.is_dir() or any(root.is_file for root in roots):
        full_resolved = candidate_path.resolve().as_posix()
        if full_resolved not in forms:
            forms.append(full_resolved)
    return tuple(forms)


def _admitted_checkout_text(
    candidate_posix: str,
    roots: tuple[CheckoutRoot, ...],
) -> str:
    for index, root in enumerate(roots):
        relative_text = root.relative_text(candidate_posix)
        if relative_text is not None:
            _validate_relative_text(relative_text)
            return f"{index}:{relative_text}"
    for candidate_form in _resolved_candidate_forms(candidate_posix, roots):
        for index, root in enumerate(roots):
            relative_text = root.resolved_relative_text(candidate_form)
            if relative_text is not None:
                _validate_relative_text(relative_text)
                return f"{index}:{relative_text}"
    raise CacheCheckoutPathError(f"{candidate_posix} outside every admitted root")


_NON_SIMPLE_REL_RE = re.compile(r"//|\\|\.\.|/\./|^\./|/\.$")


def _is_canonical_simple_relative(text: str) -> bool:
    if text[0] == "/" or text[-1] == "/":
        return False
    return _NON_SIMPLE_REL_RE.search(text) is None


def _is_clean_absolute_posix(raw: str) -> bool:
    if "\\" in raw or "//" in raw:
        return False
    if "/./" in raw or "/../" in raw:
        return False
    return not raw.endswith(("/.", "/.."))


@ScanCache.cached
def _absolute_path_value(absolute_text: str) -> Path:
    """Reuse immutable spelling only after the caller resolves its current cwd."""
    return Path(absolute_text)


class CacheCheckoutPathError(ValueError):
    """A cached path has no unambiguous address in the declared root slots."""


@lru_cache(maxsize=64)
def _resolved_root_info(root_text: str) -> tuple[Path, str]:
    resolved = Path(root_text).resolve()
    return resolved, resolved.as_posix().rstrip("/") + "/"


def relative_posix_path(path_text: str | Path, root: Path) -> str:
    """Return `path_text` relative to `root` in POSIX form without redundant `resolve()` syscalls."""

    raw = os.fspath(path_text)
    if not os.path.isabs(raw):
        return Path(raw).as_posix()
    raw_posix = raw.replace("\\", "/")
    resolved_root, root_prefix = _resolved_root_info(str(root))
    if ".." not in raw_posix and "/./" not in raw_posix:
        if raw_posix.startswith(root_prefix):
            return raw_posix[len(root_prefix):]
        if raw_posix == root_prefix[:-1]:
            return "."
    path = Path(raw)
    try:
        return path.resolve().relative_to(resolved_root).as_posix()
    except ValueError:
        return path.as_posix()


def presentation_root_texts(roots: tuple[Path | str, ...]) -> tuple[str, ...]:
    """Return canonical lexical absolute presentation roots without dereferencing symlinks."""

    return tuple(str(lexical_absolute_path(root)) for root in roots)


def semantic_root_labels(roots: tuple[Path | str, ...]) -> tuple[str, ...]:
    """Keep ordered reader slots and nested geometry without checkout prefixes.

    Two nested context selections can list identical files but assign different
    import names. Their relative root positions must not share a cache key.
    """

    paths = tuple(lexical_absolute_path(root) for root in roots)
    slots: dict[Path, int] = {}
    for index, path in enumerate(paths):
        slots.setdefault(path, index)
    labels = tuple(f"root:{index}" for index, _root in enumerate(paths))
    result: list[str] = []
    for index, path in enumerate(paths):
        parent = next((parent for parent in path.parents if parent in slots), None)
        label = labels[index]
        if parent is not None:
            label = f"{label}:{labels[slots[parent]]}/{path.relative_to(parent).as_posix()}"
        result.append(label)
    return tuple(result)


def inferred_checkout_roots(paths: tuple[Path, ...]) -> tuple[Path, ...]:
    """Infer one presentation root for APIs that are not given scan roots."""

    if not paths:
        return ()
    lexical_parents = tuple(str(lexical_absolute_path(path).parent) for path in paths)
    common_parent = Path(os.path.commonpath(lexical_parents))
    return (common_parent,)


def _checkout_relative_with_roots(
    path: Path | str,
    observed_roots: tuple[CheckoutRoot, ...],
) -> str:
    raw = os.fspath(path)
    if os.path.isabs(raw):
        if _is_clean_absolute_posix(raw):
            cleaned = raw.rstrip("/") if raw != "/" else "/"
            return _admitted_checkout_text(cleaned, observed_roots)
        lexical_path = lexical_absolute_path(raw)
        return _admitted_checkout_text(lexical_path.as_posix(), observed_roots)
    candidate_path = Path(raw)
    _validate_relative_text(candidate_path.as_posix())
    if len(observed_roots) != 1:
        raise CacheCheckoutPathError(
            f"relative path {candidate_path} is ambiguous across {len(observed_roots)} roots"
        )
    (root,) = observed_roots
    cwd_lexical = lexical_absolute_path(candidate_path)
    lexical_path = (
        root.path
        if root.is_file
        and (
            candidate_path == Path(root.path.name)
            or cwd_lexical == root.path
        )
        else cwd_lexical
        if not root.is_file and root.relative_path(cwd_lexical) is not None
        else lexical_absolute_path(root.path / candidate_path)
    )
    return _admitted_checkout_text(lexical_path.as_posix(), observed_roots)


def checkout_relative_path(
    path: Path | str,
    roots: tuple[Path | str, ...],
) -> str:
    """Encode a path under the current complete root set, preserving lexical links."""
    observed_roots = tuple(CheckoutRoot.capture(root) for root in roots)
    return _checkout_relative_with_roots(path, observed_roots)


def checkout_relative_paths(
    paths: Sequence[Path | str],
    roots: tuple[Path | str, ...],
) -> tuple[str, ...]:
    """Encode a batch of paths while capturing `CheckoutRoot` filesystem state once."""
    if not paths:
        return ()
    observed_roots = tuple(CheckoutRoot.capture(root) for root in roots)
    return tuple(_checkout_relative_with_roots(path, observed_roots) for path in paths)


def absolute_checkout_path(
    logical_path: str,
    roots: tuple[Path | str, ...],
) -> str:
    """Resolve a validated logical cache path under its current presentation root."""

    root_index, relative_text = _parse_logical_path(logical_path)
    if root_index >= len(roots):
        raise CacheCheckoutPathError(
            f"logical root {root_index} is absent from {len(roots)} admitted roots"
        )
    lexical_root = lexical_absolute_path(roots[root_index])
    if lexical_root.is_file():
        if relative_text != ".":
            raise CacheCheckoutPathError(
                f"file root {lexical_root} cannot admit {relative_text!r}"
            )
        return str(lexical_root)
    lexical_path = lexical_absolute_path(lexical_root / relative_text)
    try:
        lexical_path.relative_to(lexical_root)
    except ValueError as error:
        raise CacheCheckoutPathError(
            f"logical path {logical_path!r} escapes {lexical_root}"
        ) from error
    return str(lexical_path)


def rebase_checkout_path(
    path: Path | str,
    source_roots: tuple[Path | str, ...],
    target_roots: tuple[Path | str, ...],
) -> str:
    """Rebase an admitted source path onto equivalent ordered target roots."""

    if len(source_roots) != len(target_roots):
        raise CacheCheckoutPathError(
            "cached and requested checkout root counts do not match"
        )
    logical_path = checkout_relative_path(path, source_roots)
    if presentation_root_texts(source_roots) == presentation_root_texts(target_roots):
        return str(path)
    return absolute_checkout_path(logical_path, target_roots)


def _parse_logical_path(logical_path: str) -> tuple[int, str]:
    root_text, separator, relative_text = logical_path.partition(":")
    if not separator or not root_text.isdecimal():
        raise CacheCheckoutPathError(f"invalid logical cache path {logical_path!r}")
    _validate_relative_text(relative_text)
    return int(root_text), relative_text


def _validate_relative_text(relative_text: str) -> None:
    if not relative_text:
        raise CacheCheckoutPathError("empty checkout-relative path")
    if _is_canonical_simple_relative(relative_text):
        return
    relative_path = PurePosixPath(relative_text)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise CacheCheckoutPathError(f"unsafe checkout-relative path {relative_text!r}")
    if relative_text != relative_path.as_posix():
        raise CacheCheckoutPathError(
            f"non-canonical checkout-relative path {relative_text!r}"
        )


def lexical_absolute_path(path: Path | str) -> Path:
    """Canonicalize current spelling without dereferencing a source symlink."""
    return _absolute_path_value(os.path.abspath(os.fspath(path)))


@dataclass(frozen=True)
class CheckoutRelocation:
    """One checkout's paths, stored relative to it so every checkout of the tree reads them.

    A checkout is the nearest directory holding `.git` (a linked worktree holds a
    `.git` file). Derived state about a module names the module's own checkout as
    strings and paths beginning with the checkout root; stored relative and rebased
    on load, an entry computed in one worktree is the entry every other worktree at
    the same content would compute. A payload that still spells the root after
    relocation (inside a longer string, say) is not portable and stays bound to
    the checkout that wrote it.
    """

    root: Path

    @classmethod
    def containing(cls, path: Path | str) -> CheckoutRelocation | None:
        return _checkout_containing(str(lexical_absolute_path(path).parent))

    @cached_property
    def root_texts(self) -> tuple[str, ...]:
        """Lexical spelling first, then the resolved one when a link differs."""

        lexical = str(self.root)
        resolved = str(self.root.resolve())
        return (lexical,) if lexical == resolved else (lexical, resolved)

    def relative_text(self, path: Path | str) -> str:
        return f"checkout:{lexical_absolute_path(path).relative_to(self.root).as_posix()}"

    def relocate_text(self, text: str) -> str | None:
        for root in self.root_texts:
            if text.startswith(root) and (
                len(text) == len(root) or text[len(root)] == "/"
            ):
                return f"checkout:{text[len(root):]}"
        return None

    def restore_text(self, text: str) -> str:
        if text.startswith("checkout:"):
            return f"{self.root_texts[0]}{text[9:]}"
        return text

    def relative_id(self, value: object) -> tuple[object, ...] | None:
        if type(value) is str:
            text, kind = value, None
        elif isinstance(value, PurePath):
            text, kind = str(value), type(value)
        else:
            return None
        for root in self.root_texts:
            if text.startswith(root) and (
                len(text) == len(root) or text[len(root)] == "/"
            ):
                return ("checkout", kind, text[len(root) :])
        return None

    def restored(self, relative_id: tuple[object, ...]) -> object:
        marker, kind, suffix = relative_id
        if marker != "checkout" or not isinstance(suffix, str):
            raise pickle.UnpicklingError("unknown persistent checkout reference")
        text = self.root_texts[0] + suffix
        return text if kind is None else kind(text)

    def is_mentioned_in(self, data: bytes) -> bool:
        return any(root.encode("utf-8") in data for root in self.root_texts)

    def portable_dumps(self, value: object) -> tuple[bytes, bool]:
        """The relocated pickle, or the plain one when relocation leaves the root."""

        raw = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        if not self.is_mentioned_in(raw) and b"pathlib" not in raw:
            return raw, True
        buffer = io.BytesIO()
        _RelocatingPickler(buffer, self).dump(value)
        data = buffer.getvalue()
        if not self.is_mentioned_in(data):
            return data, True
        return raw, False

    _CHECKOUT_PERSISTENT_TAG: bytes = b"\x8c\x08checkout"

    def stream_needs_relocation(self, data: bytes, start: int = 0) -> bool:
        """Return whether a protocol-4/5 pickle stream carries a checkout persistent_id."""

        return data.find(self._CHECKOUT_PERSISTENT_TAG, start) != -1

    def fast_portable_dumps(
        self,
        value: object,
        file_path_types: tuple[type, ...] = (),
    ) -> bytes | None:
        """Serialize with native C pickle + dispatch_table, verifying no root text remains."""
        buffer = io.BytesIO()
        pickler = pickle.Pickler(buffer, protocol=pickle.HIGHEST_PROTOCOL)
        root_texts = self.root_texts

        def _reduce_path(path_obj: PurePath) -> tuple[object, ...]:
            text = str(path_obj)
            for root in root_texts:
                if text.startswith(root) and (
                    len(text) == len(root) or text[len(root)] == "/"
                ):
                    return (_restore_relocated_checkout_path, (type(path_obj), text[len(root):]))
            return (type(path_obj), (text,))

        dispatch: dict[type, object] = {
            Path: _reduce_path,
            PosixPath: _reduce_path,
            PurePosixPath: _reduce_path,
            WindowsPath: _reduce_path,
            PureWindowsPath: _reduce_path,
        }
        if file_path_types:
            relocate_text = self.relocate_text

            def _make_file_path_reducer(cls: type) -> object:
                field_names = _cached_dataclass_field_names(cls)
                fp_index = field_names.index("file_path")

                def _reduce_record(obj: object) -> tuple[object, ...]:
                    vals = [getattr(obj, name) for name in field_names]
                    fp_text: str = vals[fp_index]
                    rel = relocate_text(fp_text)
                    stored_fp = rel if rel is not None else fp_text
                    vals[fp_index] = stored_fp
                    return (_restore_file_path_dataclass, (cls, fp_index, stored_fp, tuple(vals)))

                return _reduce_record

            for record_type in file_path_types:
                dispatch[record_type] = _make_file_path_reducer(record_type)

        pickler.dispatch_table = dispatch  # type: ignore[assignment]
        pickler.dump(value)
        data = buffer.getvalue()
        if self.is_mentioned_in(data):
            return None
        return data

    def load_with_relocation_context(self, handle: BinaryIO) -> object:
        token = _ACTIVE_RELOCATED_PATH_LOAD.set(self)
        try:
            return pickle.load(handle)
        finally:
            _ACTIVE_RELOCATED_PATH_LOAD.reset(token)

    def load(self, handle: BinaryIO) -> object:
        token = _ACTIVE_RELOCATED_PATH_LOAD.set(self)
        try:
            return _RelocatingUnpickler(handle, self).load()
        finally:
            _ACTIVE_RELOCATED_PATH_LOAD.reset(token)

    def load_bytes(self, data: bytes) -> object:
        token = _ACTIVE_RELOCATED_PATH_LOAD.set(self)
        try:
            if not self.stream_needs_relocation(data):
                return pickle.loads(data)
            return _RelocatingUnpickler(io.BytesIO(data), self).load()
        finally:
            _ACTIVE_RELOCATED_PATH_LOAD.reset(token)


_ACTIVE_RELOCATED_PATH_LOAD: ContextVar[CheckoutRelocation | None] = ContextVar(
    "_ACTIVE_RELOCATED_PATH_LOAD",
    default=None,
)


def _restore_relocated_checkout_path(
    kind: type[PurePath],
    suffix: str,
) -> PurePath:
    relocation = _ACTIVE_RELOCATED_PATH_LOAD.get()
    if relocation is None:
        raise pickle.UnpicklingError(
            "CheckoutRelocation is required to restore a relocated checkout path"
        )
    return kind(f"{relocation.root_texts[0]}{suffix}")


@lru_cache(maxsize=None)
def _cached_dataclass_field_names(cls: type) -> tuple[str, ...]:
    return tuple(f.name for f in dataclass_fields(cls))


def _restore_file_path_dataclass(
    cls: type,
    file_path_index: int,
    file_path: str,
    values: tuple[object, ...],
) -> object:
    if file_path.startswith("checkout:"):
        relocation = _ACTIVE_RELOCATED_PATH_LOAD.get()
        if relocation is None:
            raise pickle.UnpicklingError(
                "CheckoutRelocation is required to restore a relocated file_path"
            )
        restored_fp: object = relocation.restore_text(file_path)
    else:
        restored_fp = file_path
    instance: object = object.__new__(cls)
    field_names = _cached_dataclass_field_names(cls)
    for idx, (name, value) in enumerate(zip(field_names, values, strict=True)):
        object.__setattr__(instance, name, restored_fp if idx == file_path_index else value)
    return instance


class _RelocatingPickler(pickle.Pickler):
    def __init__(self, handle: BinaryIO, relocation: CheckoutRelocation) -> None:
        super().__init__(handle, protocol=pickle.HIGHEST_PROTOCOL)
        self._relocation = relocation
        roots = relocation.root_texts
        self._root0 = roots[0]
        self._root0_len = len(roots[0])
        self._extra_roots = roots[1:]

    def persistent_id(self, obj: object) -> tuple[object, ...] | None:
        match obj:
            case str() if type(obj) is str:
                root0 = self._root0
                if obj.startswith(root0):
                    root0_len = self._root0_len
                    if len(obj) == root0_len or obj[root0_len] == "/":
                        return ("checkout", None, obj[root0_len:])
                if self._extra_roots:
                    for root in self._extra_roots:
                        if obj.startswith(root) and (
                            len(obj) == len(root) or obj[len(root)] == "/"
                        ):
                            return ("checkout", None, obj[len(root) :])
                return None
            case PurePath():
                return self._relocation.relative_id(obj)
        return None


class _RelocatingUnpickler(pickle.Unpickler):
    def __init__(self, handle: BinaryIO, relocation: CheckoutRelocation) -> None:
        super().__init__(handle)
        self._relocation = relocation

    def persistent_load(self, pid: object) -> object:
        if not isinstance(pid, tuple) or len(pid) != 3:
            raise pickle.UnpicklingError("unknown persistent reference")
        return self._relocation.restored(pid)


def checkout_identity_text(path: Path | str) -> str:
    """A path as identity: where it sits in its checkout, else as spelled. A
    relative path names no location, so it is its own identity."""

    if not Path(path).is_absolute():
        return str(path)
    checkout = CheckoutRelocation.containing(path)
    return str(path) if checkout is None else checkout.relative_text(path)


_PROJECT_ROOT_MARKERS: tuple[str, ...] = ("pyproject.toml", "setup.cfg", "setup.py")


@ScanCache.cached
def _checkout_containing(directory_text: str) -> CheckoutRelocation | None:
    directory = Path(directory_text)
    ancestors = (directory, *directory.parents)
    for candidate in ancestors:
        if (candidate / ".git").exists():
            return CheckoutRelocation(candidate)
    for candidate in ancestors:
        if any((candidate / marker).exists() for marker in _PROJECT_ROOT_MARKERS):
            return CheckoutRelocation(candidate)
    return None
