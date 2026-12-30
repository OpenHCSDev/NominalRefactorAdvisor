"""`nra query indirection` — global typed indirection graph & boundary audit."""

from __future__ import annotations
from nominal_refactor_advisor.query_options import filter_read_only_plan_steps

import argparse
from collections.abc import Sequence

from nominal_refactor_advisor.indirection_graph import IndirectionGraphReport, analyze
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb


class IndirectionQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'indirection'
    help_text = (
        'Analyze global multi-hop callable indirection chains, *args/**kwargs and guard relays, '
        '@cached_property/field delegation facades, and C_B boundary protections'
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument('--limit', type=int, default=25, help='Maximum rows per section (default: 25; 0 = all)')
        parser.add_argument(
            '--show-protected',
            action='store_true',
            help='Include C_B / string-entrypoint / cost-inflation protected indirection boundaries',
        )
        parser.add_argument(
            '--emit-plan',
            '--emit-chain',
            dest='emit_plan',
            action='store_true',
            help='Emit a JSON codemod chain plan for contractible indirection targets',
        )
        parser.add_argument(
            '--fast-only',
            action='store_true',
            help='Emit --fast-only (zero-mypy) collapse-indirection steps in --emit-plan / --emit-chain output',
        )

    @classmethod
    def execute_for_siblings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        return cls._run(index, args, siblings=siblings)

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        return cls._run(index, args, siblings=())

    @classmethod
    def _run(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        *,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        subtrees = cls.scoped_subtrees(args)
        report = analyze(index, subtrees=subtrees, siblings=siblings)
        limit = int(args.limit)

        if bool(args.emit_plan):
            fast_only = bool(args.fast_only)
            raw_ro = tuple(args.read_only_paths)
            all_chains = report.contractible_chains
            if raw_ro:
                allowed = frozenset(filter_read_only_plan_steps(index, [c.chain_step(fast_only=fast_only) for c in all_chains], raw_ro))
                all_chains = tuple(c for c in all_chains if c.chain_step(fast_only=fast_only) in allowed)
            chains = all_chains[:limit] if limit > 0 else all_chains
            steps = [list(chain.chain_step(fast_only=fast_only)) for chain in chains]
            payload = {
                'root': str(index.root),
                'steps': steps,
                'step_count': len(steps),
                'estimated_net_loc': sum(c.cost.net_loc for c in chains),
                'estimated_net_chars': sum(c.cost.net_chars for c in chains),
            }
            return QueryResult.from_lines([repr(payload)], payload)

        lines = cls._render_lines(report, limit=limit, show_protected=bool(args.show_protected))
        return QueryResult.from_lines(lines, report.to_payload())

    @staticmethod
    def _render_lines(
        report: IndirectionGraphReport,
        *,
        limit: int,
        show_protected: bool,
    ) -> list[str]:
        contractible = report.contractible_chains
        multi_hop = [c for c in contractible if c.hop_count >= 2]
        tot_loc = sum(c.cost.net_loc for c in contractible)
        tot_chars = sum(c.cost.net_chars for c in contractible)
        lines: list[str] = [
            f'INDIRECTION GRAPH root={report.root} ({report.module_count} modules)',
            (
                f'  summary: nodes={len(report.nodes)} | recursion_sccs={len(report.sccs)} | '
                f'chains={len(report.chains)} (multi_hop={len(report.multi_hop_chains)}) | '
                f'contractible={len(contractible)} (multi_hop={len(multi_hop)}, '
                f'est_net_loc={tot_loc:+d}, est_net_chars={tot_chars:+d}) | '
                f'delegate_facades={len(report.delegate_facades)} | '
                f'hierarchy_hops={len(report.hierarchy_hops)} | module_relays={len(report.module_relays)}'
            ),
        ]

        shown_chains = contractible[:limit] if limit > 0 else contractible
        if shown_chains:
            lines.append('')
            lines.append(f'1. CONTRACTIBLE INDIRECTION CHAINS (showing {len(shown_chains)}/{len(contractible)}, strictly net_loc < 0 & net_chars < 0):')
            for c in shown_chains:
                hop_str = ' -> '.join(f'{n.local_qualname}[{n.edge.edge_kind}]' for n in c.nodes)
                lines.append(
                    f'  [{c.hop_count}-hop | {c.cost.rewritten_call_count} call(s) | '
                    f'net {c.cost.net_loc:+d}L / {c.cost.net_chars:+d}c] '
                    f'{c.root.rel_path}:{c.root.start_line}  {hop_str} -> {c.sink_fqn or c.sink_display}'
                )
                lines.append(f'      Next: {c.cli_command(report.root)}')

        shown_facades = report.delegate_facades[:limit] if limit > 0 else report.delegate_facades
        if shown_facades:
            lines.append('')
            lines.append(f'2. DELEGATION FACADES (showing {len(shown_facades)}/{len(report.delegate_facades)}):')
            for fac in shown_facades:
                via = f'@cached_property self.{fac.delegate_attr}' if fac.delegate_is_cached_property else f'self.{fac.delegate_attr}'
                lines.append(
                    f'  {fac.class_fqn} ({fac.rel_path}:{fac.nodes[0].start_line}) via {via}: '
                    f'{len(fac.contractible_nodes)}/{fac.total_methods} contractible '
                    f'(est {fac.estimated_net_loc:+d}L / {fac.estimated_net_chars:+d}c), '
                    f'{len(fac.protected_nodes)} C_B/cost-protected'
                )

        if show_protected:
            protected = report.protected_chains
            shown_prot = protected[:limit] if limit > 0 else protected
            lines.append('')
            lines.append(f'3. PROTECTED BOUNDARIES (showing {len(shown_prot)}/{len(protected)}):')
            for c in shown_prot:
                reasons = '; '.join(p.format_reason() for p in c.protections[:2])
                lines.append(
                    f'  {c.root.rel_path}:{c.root.start_line}  {c.root.fqn} [{c.root.edge.edge_kind}]  {reasons}'
                )

        return lines

    @classmethod
    def suppresses_read_footer(cls, args): return bool(args.emit_plan)
