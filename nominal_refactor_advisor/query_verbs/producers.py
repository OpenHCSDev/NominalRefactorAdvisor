"""Owned factory and external producer lookup verb (`nra query producers`)."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    CallableDecl,
    _is_receiver_param_name,
    is_public_concrete_callable,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_verbs.base import SubtreeScoped


@dataclass(frozen=True)
class ProducerReportRow(QueryReportRow):
    """Shared identity and source location for `nra query producers` report rows."""

    name: str


@dataclass(frozen=True)
class OwnedFactoryRow(ProducerReportRow):
    """One `@classmethod`/`@staticmethod` factory or direct constructor on a target type."""

    kind: str
    owner: str
    signature: str
    caller_count: int
    consumer_modules: tuple[str, ...]


@dataclass(frozen=True)
class ExternalProducerRow(ProducerReportRow):
    """One external function or method returning the target type."""

    signature: str
    called_factories: tuple[str, ...]


def _is_owned_factory_member(
    member_name: str,
    kind: str,
    is_abs: bool,
    is_callable: bool,
) -> bool:
    if not is_public_concrete_callable(member_name, is_abs=is_abs, is_callable=is_callable):
        return False
    return kind in {"classmethod", "staticmethod"}


def _return_annotation_names_type(signature: str, type_short_name: str) -> bool:
    if "->" not in signature:
        return False
    ret_part = signature.rsplit("->", 1)[-1].strip()
    if not ret_part:
        return False
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ret_part)
    return type_short_name in tokens


class ProducersQueryVerb(SubtreeScoped):
    verb_name = "producers"
    help_text = (
        "List every factory/sampler producing a domain type and group callers by consumer module"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Target class name or dotted qualname")
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict caller/external-producer reporting to relative subtree prefix(es)")
        ResultLimit.add_argument(parser, default=40, what="Max rows per section")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        matches = index.find_classes(args.target)
        if not matches:
            return QueryResult.not_found(
                "class",
                args.target,
                index.root,
                suggestions=index.suggest_classes(args.target),
            )
        if len(matches) > 1:
            return QueryResult.ambiguous_classes(
                index, args.target, matches, exit_code=1
            )

        target = matches[0]
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        subclasses = index.all_subclasses(target.fqn)
        family_fqns = frozenset({target.fqn, *(sub.fqn for sub in subclasses)})
        family_short_names = frozenset(
            {target.short_name, *(sub.short_name for sub in subclasses)}
        )

        # 1. Collect owned @classmethod / @staticmethod factories across C3 MRO.
        seen_factory_names: set[str] = set()
        factory_meta: list[tuple[str, str, str, str, str]] = []
        for anc_fqn in index.c3_mro(target.fqn):
            anc_rec = classes_by_fqn.get(anc_fqn)
            if not anc_rec:
                continue
            anc_mod = modules_by_name.get(anc_rec.owner_module)
            anc_rel = index.relpath(anc_mod.source_path) if anc_mod else anc_rec.owner_module
            for m_name, kind, lineno, sig, is_abs, is_callable in anc_rec.members:
                if (
                    m_name in seen_factory_names
                    or not _is_owned_factory_member(m_name, kind, is_abs, is_callable)
                ):
                    continue
                seen_factory_names.add(m_name)
                factory_meta.append(
                    (m_name, kind, anc_rec.short_name, f"{anc_rel}:{lineno}", sig)
                )

        target_mod = modules_by_name.get(target.owner_module)
        target_rel = (
            index.relpath(target_mod.source_path) if target_mod else target.owner_module
        )

        # 2. Scan call sites across the repo to attribute calls to owned factories & direct construction.
        calls_by_path = index.call_sites_by_path
        factory_caller_modules: dict[str, Counter[str]] = defaultdict(Counter)
        consumer_module_factories: dict[str, Counter[str]] = defaultdict(Counter)
        scope_called_factories: dict[tuple[str, str], set[str]] = defaultdict(set)

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if callee_leaf in family_short_names:
                    factory_caller_modules["__init__"][rel_path] += 1
                    consumer_module_factories[rel_path][f"{callee_leaf}(...)"] += 1
                    scope_called_factories[(mod.source_path, scope)].add(
                        f"{callee_leaf}(...)"
                    )
                    continue
                if callee_leaf in seen_factory_names:
                    owner_part = dotted.rsplit(".", 1)[0] if "." in dotted else ""
                    owner_tail = owner_part.rsplit(".", 1)[-1] if owner_part else ""
                    if owner_tail in family_short_names or _is_receiver_param_name(owner_tail):
                        if _is_receiver_param_name(owner_tail) and mod.import_name != target.owner_module:
                            continue
                        factory_caller_modules[callee_leaf][rel_path] += 1
                        consumer_module_factories[rel_path][callee_leaf] += 1
                        scope_called_factories[(mod.source_path, scope)].add(
                            f"{target.short_name}.{callee_leaf}"
                        )

        owned_rows: list[OwnedFactoryRow] = [
            OwnedFactoryRow(
                name="__init__",
                location=f"{target_rel}:{target.start_line}",
                kind="constructor",
                owner=target.short_name,
                signature=f"{target.short_name}(...)",
                caller_count=sum(factory_caller_modules["__init__"].values()),
                consumer_modules=tuple(sorted(factory_caller_modules["__init__"])),
            )
        ]
        for m_name, kind, owner_short, loc, sig in factory_meta:
            counts = factory_caller_modules.get(m_name, Counter())
            owned_rows.append(
                OwnedFactoryRow(
                    name=m_name,
                    location=loc,
                    kind=kind,
                    owner=owner_short,
                    signature=sig,
                    caller_count=sum(counts.values()),
                    consumer_modules=tuple(sorted(counts)),
                )
            )
        owned_rows.sort(key=lambda r: (-r.caller_count, r.name))

        # 3. External functions/methods returning -> TargetType.
        external_producers: list[ExternalProducerRow] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(rel_path, subtrees):
                continue
            for sym in mod.symbols:
                if not sym.declares(CallableDecl):
                    continue
                if _return_annotation_names_type(sym.call_sig, target.short_name):
                    scope_key = (mod.source_path, f"{mod.import_name}.{sym.local_qualname}")
                    called = tuple(sorted(scope_called_factories.get(scope_key, ())))
                    external_producers.append(
                        ExternalProducerRow(
                            name=sym.fqn,
                            location=f"{rel_path}:{sym.start_line}",
                            signature=sym.call_sig,
                            called_factories=called,
                        )
                    )
            for cls_rec in mod.classes:
                if cls_rec.fqn in family_fqns:
                    continue
                for m_name, _kind, lineno, sig, is_abs, is_callable in cls_rec.members:
                    if not is_callable or is_abs:
                        continue
                    if _return_annotation_names_type(sig, target.short_name):
                        scope_key = (
                            mod.source_path,
                            f"{mod.import_name}.{cls_rec.local_qualname}.{m_name}",
                        )
                        called = tuple(
                            sorted(scope_called_factories.get(scope_key, ()))
                        )
                        external_producers.append(
                            ExternalProducerRow(
                                name=f"{cls_rec.short_name}.{m_name}",
                                location=f"{rel_path}:{lineno}",
                                signature=sig,
                                called_factories=called,
                            )
                        )
        external_producers.sort(key=lambda r: (r.location, r.name))

        limit = args.limit
        lines = [
            f"PRODUCERS {target.fqn}  ({target_rel}:{target.start_line})",
            (
                f"  owned_factories={len(owned_rows)} | "
                f"external_producers={len(external_producers)} | "
                f"consumer_modules={len(consumer_module_factories)}"
            ),
            "",
            f"OWNED FACTORIES ({len(owned_rows)}):",
        ]
        shown_owned = limit.take(owned_rows)
        for row in shown_owned:
            mods_preview = ", ".join(row.consumer_modules[:4])
            extra = (
                f" (+{len(row.consumer_modules) - 4})"
                if len(row.consumer_modules) > 4
                else ""
            )
            mod_note = f"  callers=[{mods_preview}{extra}]" if row.consumer_modules else ""
            lines.append(
                f"  [{row.kind}] {row.owner}.{row.name}  ({row.location})  "
                f"calls={row.caller_count}{mod_note}"
            )

        lines.append("")
        lines.append(f"EXTERNAL PRODUCERS (-> {target.short_name}) ({len(external_producers)}):")
        shown_ext = limit.take(external_producers)
        for ext_row in shown_ext:
            via = (
                f"  via=[{', '.join(ext_row.called_factories)}]"
                if ext_row.called_factories
                else ""
            )
            lines.append(f"  {ext_row.name}  ({ext_row.location}){via}")
        lines.extend(limit.more(len(external_producers), "  "))

        lines.append("")
        lines.append(f"CONSUMER MODULES ({len(consumer_module_factories)}):")
        consumer_items = sorted(
            consumer_module_factories.items(),
            key=lambda item: (-sum(item[1].values()), item[0]),
        )
        shown_consumers = limit.take(consumer_items)
        for mod_rel, counter in shown_consumers:
            summary = ", ".join(
                f"{fname} x{cnt}"
                for fname, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
            )
            lines.append(f"  {mod_rel} -> {summary}")
        lines.extend(limit.more(len(consumer_items), "  "))

        return QueryResult.from_lines(
            lines,
            {
                "target": target.fqn,
                "location": f"{target_rel}:{target.start_line}",
                "owned_factories": [r.to_payload() for r in owned_rows],
                "external_producers": [r.to_payload() for r in external_producers],
                "consumer_modules": {
                    mod_rel: dict(counter) for mod_rel, counter in consumer_items
                },
            },
        )
