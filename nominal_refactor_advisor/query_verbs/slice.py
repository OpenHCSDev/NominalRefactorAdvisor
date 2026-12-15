from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.codemod_arguments import ExtractArguments
from nominal_refactor_advisor.query_index import (
    QueryResult,
    RepositoryQueryIndex,
    _tarjan_sccs,
)
from nominal_refactor_advisor.query_records import (
    ClassDecl,
    QueryModuleRecord,
    QuerySymbolRecord,
)
from nominal_refactor_advisor.query_verbs.base import PlanEmittingQueryMixin, _FileTargetQueryVerb


def _semantic_extract_filename(symbols: tuple[str, ...], stem: str, scc_id: int, used: set[str]) -> str:
    """Derive a clean snake_case target filename from the primary root symbol."""

    primary = symbols[0].lstrip("_") if symbols else ""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", primary)
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", snake).lower()
    snake = re.sub(r"[^a-z0-9_]+", "_", snake).strip("_")
    base = snake or f"{stem}_scc{scc_id}"
    candidate = f"{base}.py"
    if candidate in used:
        candidate = f"{base}_scc{scc_id}.py"
    used.add(candidate)
    return candidate


@dataclass(frozen=True, slots=True)
class _SliceSccRecord:
    """Typed strongly-connected-component summary for `nra query slice`."""

    scc_id: int
    symbols: tuple[str, ...]
    lines: int
    external_refs: int
    deps: tuple[int, ...]
    is_leaf: bool

    def to_payload(self) -> dict[str, object]:
        return {
            "id": self.scc_id,
            "symbols": list(self.symbols),
            "lines": self.lines,
            "external_refs": self.external_refs,
            "deps": list(self.deps),
            "is_leaf": self.is_leaf,
        }


@dataclass(frozen=True)
class ModuleDeclarationGraph:
    """A module's slice roots, attached handlers and dependency components."""

    symbols: dict[str, QuerySymbolRecord]
    handlers: dict[str, list[QuerySymbolRecord]]
    edges: dict[str, set[str]]
    sccs: list[tuple[str, ...]]
    scc_index: dict[str, int]

    @classmethod
    def of(cls, mod: QueryModuleRecord) -> ModuleDeclarationGraph:
        sym_by_name: dict[str, QuerySymbolRecord] = {}
        attached_handlers: dict[str, list[QuerySymbolRecord]] = defaultdict(list)
        for sym in mod.symbols:
            if sym.registered_owner:
                attached_handlers[sym.registered_owner].append(sym)
            elif "." not in sym.local_qualname:
                sym_by_name[sym.local_qualname] = sym

        local_names = frozenset(sym_by_name)
        edges: dict[str, set[str]] = {name: set() for name in local_names}
        for name, sym in sym_by_name.items():
            combined_refs = set(sym.free_names)
            for handler in attached_handlers.get(name, ()):
                combined_refs.update(handler.free_names)
            for dep in combined_refs:
                if dep in local_names and dep != name:
                    edges[name].add(dep)

        sccs = _tarjan_sccs(list(local_names), edges)
        scc_index: dict[str, int] = {}
        for idx, scc in enumerate(sccs):
            for name in scc:
                scc_index[name] = idx
        return cls(sym_by_name, dict(attached_handlers), edges, sccs, scc_index)

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(symbol.fqn for symbol in self.symbols.values() if symbol.declares(ClassDecl))


class SliceQueryVerb(PlanEmittingQueryMixin, _FileTargetQueryVerb):
    verb_name = "slice"
    help_text = "Intra-module declaration SCCs & extractable closures for monolith carving"
    target_help = "Dotted module name or file path"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--min-lines",
            type=int,
            default=1,
            help="Only show SCCs with at least this many total lines (default: 1)",
        )
        parser.add_argument(
            "--full-sccs",
            action="store_true",
            help="List every symbol in each SCC instead of truncating after 6",
        )
        parser.add_argument(
            "--emit-plan",
            action="store_true",
            help="Emit a JSON plan (`{'steps': [...]}`) of leaf-SCC extractions pipeable into `nra codemod chain --plan -`",
        )
        parser.add_argument(
            "--dest-dir",
            default=None,
            help="Destination directory for extracted slice modules when --emit-plan is set (default: source module directory)",
        )

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(target)
        if not mod:
            return QueryResult.not_found(
                "module",
                target,
                index.root,
                suggestions=index.suggest_modules(target),
            )

        graph = ModuleDeclarationGraph.of(mod)
        sym_by_name = graph.symbols
        attached_handlers = graph.handlers
        local_names = frozenset(sym_by_name)
        edges = graph.edges
        sccs = graph.sccs
        scc_index = graph.scc_index

        ext_caller_counts: dict[str, int] = defaultdict(int)
        mod_prefix = f"{mod.import_name}."
        refs_by_path = index.references_by_path
        for other in index.modules:
            if other.import_name == mod.import_name:
                continue
            for target_sym, _line, _scope, _role, _expr in refs_by_path.get(
                other.source_path, ()
            ):
                if target_sym.startswith(mod_prefix):
                    top_sym = target_sym[len(mod_prefix) :].split(".", 1)[0]
                    if top_sym in local_names:
                        ext_caller_counts[top_sym] += 1

        rel_file = index.relpath(mod.source_path)
        total_lines = sum(
            s.stop_line - s.start_line + 1
            for s in mod.symbols
            if s.registered_owner or "." not in s.local_qualname
        )
        lines = [
            f"SLICE {mod.import_name} ({rel_file})",
            f"  declarations: {len(sym_by_name)} (+{sum(len(v) for v in attached_handlers.values())} @register handlers), {len(sccs)} SCCs (bottom-up leaf order), ~{total_lines} decl lines",
        ]
        scc_records: list[_SliceSccRecord] = []
        for idx, scc in enumerate(sccs):
            scc_lines = sum(
                sym_by_name[n].stop_line
                - sym_by_name[n].start_line
                + 1
                + sum(
                    h.stop_line - h.start_line + 1
                    for h in attached_handlers.get(n, ())
                )
                for n in scc
            )
            if scc_lines < args.min_lines:
                continue
            dep_sccs = tuple(
                sorted(
                    {
                        scc_index[d]
                        for n in scc
                        for d in edges[n]
                        if scc_index[d] != idx
                    }
                )
            )
            ext_refs = sum(ext_caller_counts.get(n, 0) for n in scc)
            if args.full_sccs or len(scc) <= 6:
                head_names = ", ".join(scc)
            else:
                head_names = f"{', '.join(scc[:6])} (+{len(scc) - 6} more)"
            deps_tag = (
                f"deps=[{','.join(f'#{d}' for d in dep_sccs)}]"
                if dep_sccs
                else "LEAF"
            )
            lines.append(
                f"  #{idx:<2d} ({len(scc):2d} sym, {scc_lines:4d}L, {ext_refs:3d} ext refs, {deps_tag}): {head_names}"
            )
            scc_records.append(
                _SliceSccRecord(
                    scc_id=idx,
                    symbols=tuple(scc),
                    lines=scc_lines,
                    external_refs=ext_refs,
                    deps=dep_sccs,
                    is_leaf=not dep_sccs,
                )
            )

        scc_payloads = [rec.to_payload() for rec in scc_records]
        extract_example: str | None = None
        if scc_records:
            leaf_sccs = [item for item in scc_records if item.is_leaf]
            sample_scc = max(
                leaf_sccs or scc_records,
                key=lambda item: item.lines,
            )
            sample_syms = sample_scc.symbols
            if sample_syms:
                roots_arg = ",".join(sample_syms[:4])
                src_path = Path(index.module_source_path(mod.import_name))
                dst_hint = src_path.with_name(f"{src_path.stem}_slice.py").as_posix()
                extract_example = ExtractArguments.example_command(
                    source=str(src_path),
                    destination=dst_hint, roots=roots_arg, root=str(index.root),
                )
                lines.append("")
                lines.append(
                    "Next (dry-run first, add --apply to write; zero TIME-3 re-export shims):"
                )
                lines.append(f"  {extract_example}")
                lines.append(
                    "Python (multi-stage, zero JSON): from nominal_refactor_advisor.codemod import "
                    "extract_symbol_closure, relocate_module, run_codemod"
                )

        if args.emit_plan:
            src_path = Path(index.module_source_path(mod.import_name)).resolve()
            dest_dir = (
                Path(args.dest_dir).resolve()
                if args.dest_dir
                else src_path.parent
            )
            in_dep_counts: dict[int, int] = defaultdict(int)
            for idx_other, scc_other in enumerate(sccs):
                for n in scc_other:
                    for tgt in edges.get(n, ()):
                        tgt_idx = scc_index[tgt]
                        if tgt_idx != idx_other:
                            in_dep_counts[tgt_idx] += 1
            leaf_sccs = [rec for rec in scc_records if rec.is_leaf and rec.symbols]
            candidates = leaf_sccs or [
                rec
                for rec in scc_records
                if rec.symbols
                and in_dep_counts.get(rec.scc_id, 0) == 0
                and len(rec.deps) <= 2
                and len(rec.symbols) <= 10
            ]
            extractable_sccs = sorted(
                candidates,
                key=lambda rec: (-rec.lines, rec.scc_id),
            )
            used_names: set[str] = {src_path.name}
            steps = [
                [
                    "extract",
                    str(src_path),
                    str(
                        (
                            dest_dir
                            / _semantic_extract_filename(
                                rec.symbols, src_path.stem, rec.scc_id, used_names
                            )
                        ).resolve()
                    ),
                    "--roots",
                    ",".join(rec.symbols),
                ]
                for rec in extractable_sccs
            ]
            plan_payload: dict[str, object] = {"steps": steps}
            return QueryResult.from_lines([json.dumps(plan_payload, indent=2)], plan_payload)

        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "file": rel_file,
                "declaration_count": len(sym_by_name),
                "scc_count": len(sccs),
                "sccs": scc_payloads,
                "extract_example_command": extract_example,
            },
        )
