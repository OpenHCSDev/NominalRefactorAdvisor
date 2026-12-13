"""Pre-edit file-context and MRO integrity alert verb (`nra query file-context`)."""

from __future__ import annotations

import abc
import argparse
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    ClassDecl,
    DeclareAccess,
    QueryClassRecord,
    QueryModuleRecord,
    ReadAccess,
    WriteAccess,
)
from nominal_refactor_advisor.query_verbs.base import _FileTargetQueryVerb
from nominal_refactor_advisor.role_suffixes import (
    EXTERNAL_NON_FAMILY_BASES,
    VISITOR_BASE_NAMES,
    is_non_dunder_method,
    trailing_role_suffix,
)


def _query_class_non_dunder_methods(cls_rec: QueryClassRecord) -> frozenset[str]:
    return frozenset(
        member[0] for member in cls_rec.members if is_non_dunder_method(member[0])
    )


def _query_class_is_unrooted_concrete(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    if cls_rec.is_abstract or cls_rec.short_name.startswith("Test"):
        return False
    if any(
        base.rsplit(".", 1)[-1] in EXTERNAL_NON_FAMILY_BASES
        or base.rsplit(".", 1)[-1] in VISITOR_BASE_NAMES
        for base in cls_rec.raw_bases
    ):
        return False
    repo_ancs = [
        anc for anc in index.c3_mro(cls_rec.fqn)[1:] if anc in index.classes_by_fqn
    ]
    if repo_ancs or index.all_subclasses(cls_rec.fqn):
        return False
    return True


_CLOSED_MRO_STDLIB_BASES: frozenset[str] = frozenset(
    {
        "ABC",
        "Exception",
        "Generic",
        "KeyError",
        "LookupError",
        "Protocol",
        "RuntimeError",
        "TypeError",
        "ValueError",
        "object",
    }
)


_ENUM_BASE_SHORT_NAMES: frozenset[str] = frozenset(
    {"Enum", "Flag", "IntEnum", "IntFlag", "StrEnum"}
)


_DYNAMIC_EXTERNAL_BASES: frozenset[str] = frozenset(
    {"BaseModel", "Module", "Namespace"}
)


_DYNAMIC_LOOKUP_DUNDERS: frozenset[str] = frozenset(
    {"__getattr__", "__getattribute__"}
)


class _MroAlertReceiverForm(ABC, metaclass=AutoRegisterMeta):
    """How an attribute read names its receiver, and what that implies for closed-MRO checking."""

    __registry__: ClassVar[dict[str, type[_MroAlertReceiverForm]]]
    __registry_key__: ClassVar[str] = "form_name"
    form_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool: ...

    @classmethod
    @abstractmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool: ...

    @classmethod
    @abstractmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool: ...

    @classmethod
    @abstractmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None: ...

    @classmethod
    def naming(cls, owner_hint: str, recv: str) -> type[_MroAlertReceiverForm] | None:
        return next(
            (
                form
                for form in cls.__registry__.values()
                if form.names_receiver(owner_hint, recv)
            ),
            None,
        )


class _InstanceReceiverForm(_MroAlertReceiverForm):
    """`self.attr`: a subclass may supply the attribute, so only same-file closed leaves are checked."""

    form_name = "instance"

    @classmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool:
        return owner_hint == "self"

    @classmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool:
        return src_path == mod_source_path

    @classmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool:
        return _class_is_self_contained_leaf(cls_rec, index)

    @classmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None:
        return None if closed.instance_lookup_open else closed.attrs


class _ExplicitClassReceiverForm(_MroAlertReceiverForm):
    """`ClassName.attr`: resolves against ClassName's own MRO from any file, whatever its subclasses define."""

    form_name = "explicit_class"
    type_level_attrs = frozenset(
        name
        for name in dir(abc.ABCMeta)
        if not (name.startswith("__") and name.endswith("__"))
    )

    @classmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool:
        return owner_hint.rsplit(".", 1)[-1] == recv.rsplit(".", 1)[-1]

    @classmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool:
        return True

    @classmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool:
        return True

    @classmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None:
        return closed.attrs | cls.type_level_attrs


@dataclass(frozen=True)
class _MroAlertRead:
    """One attribute read whose receiver resolves to a class declared in the file under context."""

    form: type[_MroAlertReceiverForm]
    src_path: str
    lineno: int
    owner_hint: str
    attr_name: str

    @property
    def access(self) -> str:
        return f"{self.owner_hint}.{self.attr_name}"


@dataclass(frozen=True)
class _MroAlert:
    """A read of an attribute that the receiver's closed MRO never declares."""

    read: _MroAlertRead
    defining_classes: tuple[tuple[str, str], ...]

    def location(self, index: RepositoryQueryIndex, mod_source_path: str) -> str:
        if self.read.src_path == mod_source_path:
            return f"L{self.read.lineno}"
        return f"{index.relpath(self.read.src_path)}:{self.read.lineno}"

    def line_text(self, index: RepositoryQueryIndex, mod_source_path: str) -> str:
        defined_note = ""
        if self.defining_classes:
            defined_on = ", ".join(
                f"{relation} {qualname}"
                for qualname, relation in self.defining_classes[:3]
            )
            defined_note = (
                f" — defined on {defined_on} (possible edit-splicing method theft)"
            )
        return (
            f"    MRO ALERT: {self.read.access} ({self.location(index, mod_source_path)}) "
            f"missing from closed MRO{defined_note}"
        )

    def payload(self, index: RepositoryQueryIndex) -> dict[str, object]:
        return {
            "line": self.read.lineno,
            "path": index.relpath(self.read.src_path),
            "attr": self.read.attr_name,
            "access": self.read.access,
            "receiver_form": self.read.form.form_name,
            "sibling_owners": [qualname for qualname, _ in self.defining_classes],
            "defining_relations": [relation for _, relation in self.defining_classes],
        }


class _MroAlertAccessHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal handler for `QueryModuleRecord` field-access modes during MRO alert collection."""

    __registry__: ClassVar[dict[str, type[_MroAlertAccessHandler]]]
    __registry_key__: ClassVar[str] = "mode_name"
    mode_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def record(
        cls,
        *,
        attr_name: str,
        src_path: str,
        lineno: int,
        owner_hint: str,
        recv: str,
        mod_source_path: str,
        file_class_fqns: set[str],
        mro_ancestors: set[str],
        writes_by_cls: dict[str, set[str]],
        reads_by_cls: dict[str, list[_MroAlertRead]],
    ) -> None: ...


class _MroAlertWriteOrDeclareHandler(_MroAlertAccessHandler):
    @classmethod
    def record(
        cls,
        *,
        attr_name: str,
        src_path: str,
        lineno: int,
        owner_hint: str,
        recv: str,
        mod_source_path: str,
        file_class_fqns: set[str],
        mro_ancestors: set[str],
        writes_by_cls: dict[str, set[str]],
        reads_by_cls: dict[str, list[_MroAlertRead]],
    ) -> None:
        del src_path, lineno, owner_hint, mod_source_path, file_class_fqns, reads_by_cls
        if recv in mro_ancestors:
            writes_by_cls[recv].add(attr_name)


class _MroAlertWriteHandler(_MroAlertWriteOrDeclareHandler):
    mode_name = WriteAccess.label


class _MroAlertDeclareHandler(_MroAlertWriteOrDeclareHandler):
    mode_name = DeclareAccess.label


class _MroAlertReadHandler(_MroAlertAccessHandler):
    mode_name = ReadAccess.label

    @classmethod
    def record(
        cls,
        *,
        attr_name: str,
        src_path: str,
        lineno: int,
        owner_hint: str,
        recv: str,
        mod_source_path: str,
        file_class_fqns: set[str],
        mro_ancestors: set[str],
        writes_by_cls: dict[str, set[str]],
        reads_by_cls: dict[str, list[_MroAlertRead]],
    ) -> None:
        del mro_ancestors, writes_by_cls
        if recv not in file_class_fqns:
            return
        form = _MroAlertReceiverForm.naming(owner_hint, recv)
        if form is not None and form.admits_site(src_path, mod_source_path):
            reads_by_cls[recv].append(
                _MroAlertRead(form, src_path, lineno, owner_hint, attr_name)
            )


def _class_is_self_contained_leaf(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    if cls_rec.is_abstract or index.all_subclasses(cls_rec.fqn):
        return False
    if cls_rec.raw_bases or cls_rec.is_dataclass_class:
        return True
    return any(member[0] == "__init__" for member in cls_rec.members)


def _injects_subclass_attrs(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    """An `__init_subclass__` that calls `setattr` can give every descendant attributes no body declares."""

    owner = index.modules_by_name.get(cls_rec.owner_module)
    if owner is None:
        return False
    hook_scope = f"{cls_rec.fqn}.__init_subclass__"
    return any(
        site[0] == "setattr" and site[3] == hook_scope
        for site in index.call_sites_by_path.get(owner.source_path, ())
    )


@dataclass(frozen=True)
class _ClosedMro:
    """Attributes a class's MRO declares, and whether instance lookups can still reach undeclared ones."""

    attrs: frozenset[str]
    instance_lookup_open: bool


def _closed_mro(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
    writes_by_cls: dict[str, set[str]],
) -> _ClosedMro | None:
    attrs: set[str] = set()
    instance_lookup_open = False
    for anc_fqn in index.c3_mro(cls_rec.fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is not None:
            if _injects_subclass_attrs(anc, index):
                return None
            for member in anc.members:
                instance_lookup_open |= member[0] in _DYNAMIC_LOOKUP_DUNDERS
                attrs.add(member[0])
            for dc_field in anc.dataclass_fields:
                attrs.add(dc_field[0])
            attrs.update(writes_by_cls.get(anc_fqn, ()))
            continue
        short = anc_fqn.rsplit(".", 1)[-1]
        if short in _DYNAMIC_EXTERNAL_BASES:
            return None
        if short in _CLOSED_MRO_STDLIB_BASES:
            continue
        if short in _ENUM_BASE_SHORT_NAMES:
            attrs.update(("name", "value"))
            continue
        ext_mro = index.external_mro(anc_fqn)
        if not ext_mro:
            return None
        for ext_cls, _ext_src in ext_mro:
            if ext_cls.short_name in _DYNAMIC_EXTERNAL_BASES:
                return None
            for member in ext_cls.members:
                # An external `__init__` assigns instance attributes the class body never declares.
                instance_lookup_open |= member[0] in _DYNAMIC_LOOKUP_DUNDERS
                instance_lookup_open |= member[0] == "__init__"
                attrs.add(member[0])
            for dc_field in ext_cls.dataclass_fields:
                attrs.add(dc_field[0])
    return _ClosedMro(frozenset(attrs), instance_lookup_open)


def _collect_file_mro_alerts(
    mod: QueryModuleRecord,
    classes: Sequence[QueryClassRecord],
    index: RepositoryQueryIndex,
) -> dict[str, list[_MroAlert]]:
    if not classes:
        return {}
    file_class_fqns = {cls_rec.fqn for cls_rec in classes}
    mro_ancestors: set[str] = set()
    for cls_rec in classes:
        mro_ancestors.update(index.c3_mro(cls_rec.fqn))

    writes_by_cls: dict[str, set[str]] = defaultdict(set)
    reads_by_cls: dict[str, list[_MroAlertRead]] = defaultdict(list)
    accesses_by_receiver = index.field_accesses_by_receiver
    for receiver in mro_ancestors:
        for attr_name, site in accesses_by_receiver.get(receiver, ()):
            if attr_name.startswith("__") and attr_name.endswith("__"):
                continue
            src_path, lineno, _scope, mode, owner_hint, _ld, recv = site
            handler = _MroAlertAccessHandler.__registry__.get(mode)
            if handler is not None:
                handler.record(
                    attr_name=attr_name,
                    src_path=src_path,
                    lineno=lineno,
                    owner_hint=owner_hint,
                    recv=recv,
                    mod_source_path=mod.source_path,
                    file_class_fqns=file_class_fqns,
                    mro_ancestors=mro_ancestors,
                    writes_by_cls=writes_by_cls,
                    reads_by_cls=reads_by_cls,
                )

    own_attrs_by_cls: dict[str, set[str]] = {}
    for cls_rec in classes:
        own: set[str] = {m[0] for m in cls_rec.members}
        own.update(f[0] for f in cls_rec.dataclass_fields)
        own.update(writes_by_cls.get(cls_rec.fqn, ()))
        own_attrs_by_cls[cls_rec.fqn] = own

    alerts_by_cls: dict[str, list[_MroAlert]] = defaultdict(list)
    for cls_rec in classes:
        checked = [
            read
            for read in reads_by_cls.get(cls_rec.fqn, ())
            if read.form.checks_class(cls_rec, index)
        ]
        if not checked:
            continue
        closed = _closed_mro(cls_rec, index, writes_by_cls)
        if closed is None:
            continue
        subclass_fqns = {sub.fqn for sub in index.all_subclasses(cls_rec.fqn)}
        seen_sites: set[tuple[str, int, str]] = set()
        for read in sorted(
            checked,
            key=lambda item: (
                item.src_path != mod.source_path,
                item.src_path,
                item.lineno,
                item.attr_name,
            ),
        ):
            known = read.form.known_attrs(closed)
            if known is None or read.attr_name in known:
                continue
            read_site = (read.src_path, read.lineno, read.attr_name)
            if read_site in seen_sites:
                continue
            seen_sites.add(read_site)
            defining_classes = tuple(
                sorted(
                    (
                        other.local_qualname,
                        "subclass" if other.fqn in subclass_fqns else "sibling",
                    )
                    for other in classes
                    if other.fqn != cls_rec.fqn
                    and read.attr_name in own_attrs_by_cls[other.fqn]
                )
            )
            alerts_by_cls[cls_rec.fqn].append(_MroAlert(read, defining_classes))
    return alerts_by_cls


class FileContextQueryVerb(_FileTargetQueryVerb):
    verb_name = "file-context"
    help_text = "Pre-edit family context (MRO, siblings, repeated sibling methods, unrooted peers) for every class in a file"
    target_help = "Python file path or dotted module name"

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(target_name)
        if mod is None:
            return QueryResult.not_found("module/file", target_name, index.root)
        rel_file = index.relpath(mod.source_path)
        classes = sorted(mod.classes, key=lambda item: (item.start_line, item.fqn))
        mro_alerts_by_cls = _collect_file_mro_alerts(mod, classes, index)
        lines = [
            f"FILE CONTEXT {mod.import_name} ({rel_file}) — {len(classes)} class(es)"
        ]
        entries_payload: list[dict[str, object]] = []
        for cls_rec in classes:
            mro = index.c3_mro(cls_rec.fqn)
            repo_ancs = [anc for anc in mro[1:] if anc in index.classes_by_fqn]
            mro_len = 1 + len(repo_ancs)
            primary_base = ""
            concrete_subs: list[QueryClassRecord] = []
            for anc_fqn in repo_ancs:
                subs = [
                    sub
                    for sub in index.all_subclasses(anc_fqn)
                    if not sub.is_abstract
                ]
                if len(subs) >= 2:
                    primary_base = anc_fqn
                    concrete_subs = subs
                    break
            if not primary_base and repo_ancs:
                primary_base = repo_ancs[0]
                concrete_subs = [
                    sub
                    for sub in index.all_subclasses(primary_base)
                    if not sub.is_abstract
                ]
            sibling_count = len(concrete_subs)
            repeated_methods: list[str] = []
            if primary_base and sibling_count >= 2:
                base_abstract: set[str] = set()
                base_declared: set[str] = set()
                for anc_fqn in index.c3_mro(primary_base):
                    anc_rec = index.classes_by_fqn.get(anc_fqn)
                    if anc_rec is None:
                        continue
                    base_abstract.update(
                        member[0] for member in anc_rec.members if member[5]
                    )
                    base_declared.update(member[0] for member in anc_rec.members)
                by_method: dict[str, int] = defaultdict(int)
                for sub in concrete_subs:
                    for mname in _query_class_non_dunder_methods(sub):
                        by_method[mname] += 1
                for mname, count in sorted(
                    by_method.items(), key=lambda kv: (-kv[1], kv[0])
                ):
                    if count < 2:
                        continue
                    status = (
                        "abstract"
                        if mname in base_abstract
                        else ("override" if mname in base_declared else "unhooked")
                    )
                    repeated_methods.append(f"{mname} ({count}, {status})")

            unrooted_peers: list[str] = []
            suffix = trailing_role_suffix(cls_rec.short_name)
            if suffix and _query_class_is_unrooted_concrete(cls_rec, index):
                own_methods = _query_class_non_dunder_methods(cls_rec)
                if len(own_methods) >= 2:
                    for other_fqn, other in sorted(index.classes_by_fqn.items()):
                        if (
                            other_fqn == cls_rec.fqn
                            or other.owner_module == cls_rec.owner_module
                        ):
                            continue
                        if trailing_role_suffix(other.short_name) != suffix:
                            continue
                        if not _query_class_is_unrooted_concrete(other, index):
                            continue
                        shared = sorted(
                            own_methods & _query_class_non_dunder_methods(other)
                        )
                        if len(shared) >= 2:
                            unrooted_peers.append(
                                f"{other.local_qualname} ({', '.join(shared[:3])})"
                            )

            bases_text = ", ".join(cls_rec.raw_bases) if cls_rec.raw_bases else "object"
            parts = [
                f"{cls_rec.local_qualname} ({rel_file}:{cls_rec.start_line}-{cls_rec.stop_line}): "
                f"mro_len={mro_len} | bases=[{bases_text}]"
            ]
            if primary_base:
                parts.append(f"siblings={sibling_count} under {primary_base}")
            if repeated_methods:
                parts.append(
                    f"repeated_sibling_methods=[{', '.join(repeated_methods[:6])}]"
                )
            if unrooted_peers:
                parts.append(f"unrooted_peers=[{', '.join(unrooted_peers[:4])}]")
            lines.append("  " + " | ".join(parts))
            ordered_members = sorted(cls_rec.members, key=lambda m: (m[2], m[0]))
            if ordered_members:
                member_preview = ", ".join(
                    f"{m[0]}:{m[2]}" for m in ordered_members[:16]
                )
                extra_members = (
                    f" (+{len(ordered_members) - 16} more)"
                    if len(ordered_members) > 16
                    else ""
                )
                lines.append(
                    f"    members ({len(ordered_members)}): {member_preview}{extra_members}"
                )
            cls_alerts = mro_alerts_by_cls.get(cls_rec.fqn, [])
            lines.extend(
                alert.line_text(index, mod.source_path) for alert in cls_alerts[:8]
            )
            entries_payload.append(
                {
                    "fqn": cls_rec.fqn,
                    "line": cls_rec.start_line,
                    "end_line": cls_rec.stop_line,
                    "mro_length": mro_len,
                    "direct_bases": list(cls_rec.raw_bases),
                    "primary_base": primary_base,
                    "sibling_count": sibling_count,
                    "repeated_sibling_methods": repeated_methods[:8],
                    "unrooted_peers": unrooted_peers[:4],
                    "mro_alerts": [alert.payload(index) for alert in cls_alerts],
                    "members": [
                        {
                            "name": m[0],
                            "kind": m[1],
                            "line": m[2],
                            "signature": m[3],
                        }
                        for m in ordered_members
                    ],
                }
            )
        top_symbols = sorted(
            (sym for sym in mod.symbols if not sym.declares(ClassDecl)),
            key=lambda s: (s.start_line, s.local_qualname),
        )
        if top_symbols:
            lines.append(f"  top-level symbols ({len(top_symbols)}):")
            for sym in top_symbols[:30]:
                lines.append(
                    f"    {sym.local_qualname} [{sym.decl_kind}] "
                    f"({rel_file}:{sym.start_line}-{sym.stop_line})  :: {sym.call_sig}"
                )
            if len(top_symbols) > 30:
                lines.append(f"    ... +{len(top_symbols) - 30} more")
        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "file": rel_file,
                "classes": entries_payload,
                "top_level_symbols": [
                    {
                        "name": sym.local_qualname,
                        "fqn": sym.fqn,
                        "kind": sym.decl_kind,
                        "line": sym.start_line,
                        "end_line": sym.stop_line,
                        "signature": sym.call_sig,
                    }
                    for sym in top_symbols
                ],
            },
        )
