from __future__ import annotations
import ast
import copy
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, cast
from nominal_refactor_advisor.ast_field_decoders import variadic_parameters
from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.carrier_collapse import CarrierCollapseCallEdge, CarrierCollapseParticipant, ClosedCarrierCollapseComponent
from nominal_refactor_advisor.carrier_expansion import DeclaredCarrierExpansionBuilder
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.parameter_conveyor import ClosedParameterConveyorComponentBuilder
from nominal_refactor_advisor.quoted_reference import DeclaredInterpreter, ModuleReferenceScope
from nominal_refactor_advisor.refactors.class_base import ClassAuthorityReferenceProof
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.source_index import AstTargetDigest


class _NameLoadToAttrTransformer(ast.NodeTransformer):
    def __init__(self, carrier_name: str, fields_by_param: Mapping[str, str]) -> None:
        self._carrier_name, self._fields_by_param = carrier_name, fields_by_param

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if (field_name := self._fields_by_param.get(node.id)) is None or not isinstance(node.ctx, ast.Load): return node
        return ast.copy_location(ast.Attribute(value=ast.Name(id=self._carrier_name, ctx=ast.Load()), attr=field_name, ctx=ast.Load()), node)


@dataclass(frozen=True)
class _ParticipantRewrite:
    participant: CarrierCollapseParticipant
    target: AstTargetDigest
    node: ast.FunctionDef | ast.AsyncFunctionDef
    fields_by_param: dict[str, str]
    carrier_param: str
    carrier_annotation: ast.expr

    def rewritten_arguments_source(self) -> str:
        args = copy.deepcopy(self.node.args)
        mapped = frozenset(self.fields_by_param)
        pos = (*args.posonlyargs, *args.args)
        kept_pos = [(p, d) for p, d in zip(pos, (*(None for _ in range(len(pos) - len(args.defaults))), *args.defaults), strict=True) if p.arg not in mapped]
        posonly_n = sum(p.arg not in mapped for p in args.posonlyargs)
        args.posonlyargs = [p for p, _ in kept_pos[:posonly_n]]
        args.args = [p for p, _ in kept_pos[posonly_n:]]
        args.defaults = [d for _, d in kept_pos if d is not None]
        kept_kw = [(p, d) for p, d in zip(args.kwonlyargs, args.kw_defaults, strict=True) if p.arg not in mapped]
        args.kwonlyargs = [*(p for p, _ in kept_kw), ast.arg(arg=self.carrier_param, annotation=self.carrier_annotation)]
        args.kw_defaults = [*(d for _, d in kept_kw), None]
        return ast.unparse(args)


@dataclass(frozen=True)
class _ClosedCarrierCollapseSourceRewrite:
    context: CodemodSourceSnapshot
    component: ClosedCarrierCollapseComponent
    rationale: str
    _nested_scope_types: ClassVar[tuple[type[ast.AST], ...]] = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def __post_init__(self) -> None: self.component.require_rewrite_authority()

    @cached_property
    def geometries(self) -> dict[str, SourceTextGeometry]:
        return {p: SourceTextGeometry(src) for p, src in self.context.sources_by_file_path.items()}

    @cached_property
    def authority_target(self) -> ResolvedClassTarget:
        sym = self.component.authority.class_symbol
        matches = tuple(t for t in self.context.source_index.targets_matching_repository_symbol(sym) if t.node_kind.is_class)
        if len(matches) != 1: raise ValueError(f'Carrier authority {sym!r} has {len(matches)} source targets')
        if not isinstance((node := self.context.ast_target_nodes_by_id.get(matches[0].target_id)), ast.ClassDef): raise ValueError(f'Carrier authority {sym!r} has no class node')
        return ResolvedClassTarget.from_digest(matches[0], node)

    @cached_property
    def participant_rewrites(self) -> tuple[_ParticipantRewrite, ...]:
        rewrites: list[_ParticipantRewrite] = []
        stem = '_'.join(CLASS_NAME_ALGEBRA.ordered_tokens(self.component.authority.class_symbol.rsplit('.', 1)[-1])) or 'carrier'
        auth_name = self.authority_target.name
        for participant in self.component.participants:
            decl = participant.declaration
            matches = tuple(t for t in self.context.source_index.ast_targets if t.node_kind.is_function_like and t.file_path == participant.context.file_path and t.qualname == decl.identity.qualname and t.line == decl.line)
            if len(matches) != 1: raise ValueError(f'Participant {participant.symbol!r} has {len(matches)} source targets')
            target = matches[0]
            if not isinstance((node := self.context.ast_target_nodes_by_id.get(target.target_id)), (ast.FunctionDef, ast.AsyncFunctionDef)): raise ValueError(f'Participant {participant.symbol!r} has no function node')
            geom = self.geometries[target.file_path]
            if geom.span_contains_comment(geom.function_parameter_span(node)): raise ValueError(f'Participant {node.name!r} has comments inside its signature')
            if any(isinstance(n, self._nested_scope_types) for n in walk_function_body_nodes(node.body)): raise ValueError(f'Participant {node.name!r} contains nested lexical scopes')
            if node.type_comment is not None: raise ValueError(f'Participant {node.name!r} has a function type comment')
            fields_by_param = {pname: fname for fname, pname in self.component.field_mapping_by_participant[participant.symbol]}
            mapped = frozenset(fields_by_param)
            occupied = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *variadic_parameters(node.args)) if a.arg not in mapped}
            occupied.update(n.id for n in walk_function_body_nodes(node.body) if isinstance(n, ast.Name) and n.id not in mapped)
            occupied.update(participant.context.flow.mutations_by_root_name.keys() - mapped)
            carrier_param = require_fresh_declaration_name(stem, occupied, kind='carrier parameter', alternatives=('carrier',))
            ann: ast.expr = ast.Name(id=auth_name, ctx=ast.Load()) if ModuleReferenceScope(self.context.module_nodes_by_file_path[target.file_path]).resolves(auth_name, node.lineno, annotation=True, interpreter=DeclaredInterpreter.of(Path(target.file_path))) else ast.Constant(value=auth_name)
            rewrites.append(_ParticipantRewrite(participant, target, node, fields_by_param, carrier_param, ann))
        return tuple(rewrites)

    def source_edits(self) -> tuple[NominalSourceEdit, ...]:
        by_sym = {rw.participant.symbol: rw for rw in self.participant_rewrites}
        carrier_params = {sym: rw.carrier_param for sym, rw in by_sym.items()}
        call_spans: dict[str, list[SourceTextSpan]] = defaultdict(list)
        repls: dict[str, list[SourceTextSpanReplacement]] = defaultdict(list)
        for edge in self.component.edges:
            rep = self._call_replacement(edge, by_sym, carrier_params)
            fp = edge.resolved_call.context.file_path
            call_spans[fp].append(SourceTextSpan(rep.start_offset, rep.end_offset))
            repls[fp].append(rep)
        for rw in self.participant_rewrites:
            geom = self.geometries[rw.target.file_path]
            pspan = geom.function_parameter_span(rw.node)
            repls[rw.target.file_path].append(SourceTextSpanReplacement.from_offsets(start_offset=pspan.start_offset, end_offset=pspan.end_offset, replacement_source=rw.rewritten_arguments_source()))
            excluded = tuple(call_spans.get(rw.target.file_path, ()))
            for node in walk_function_body_nodes(rw.node.body):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in rw.fields_by_param:
                    so, eo = geom.byte_span_offsets(SourceByteSpan.require_node(node))
                    if not any(sp.start_offset <= so and eo <= sp.end_offset for sp in excluded):
                        repls[rw.target.file_path].append(SourceTextSpanReplacement.from_offsets(start_offset=so, end_offset=eo, replacement_source=f'{rw.carrier_param}.{rw.fields_by_param[node.id]}'))
        imports = {(rw.target.file_path, src): ModuleImportMutation.from_source(file_path=rw.target.file_path, import_source=src, rationale=self.rationale or 'Import the nominal carrier used by a collapsed signature.') for rw in self.participant_rewrites if (src := ClassAuthorityReferenceProof.from_context(self.context, self.authority_target, rw.target.file_path).required_import_source(self.context)) is not None}
        return (*imports.values(), *(edit for fp, rlist in sorted(repls.items()) for edit in self.geometries[fp].physical_edits(file_path=fp, replacements=rlist, rationale=self.rationale or 'Replace a closed flat parameter component with its existing nominal carrier.')))

    def _call_replacement(self, edge: CarrierCollapseCallEdge, by_sym: dict[str, _ParticipantRewrite], carrier_params: dict[str, str]) -> SourceTextSpanReplacement:
        rc = edge.resolved_call
        fp, span = rc.context.file_path, rc.call.source_span
        geom = self.geometries[fp]
        so, eo = geom.byte_span_offsets(span)
        if geom.span_contains_comment(SourceTextSpan(so, eo)): raise ValueError(f'Component call at {fp}:{rc.call.line} contains comments')
        matches = tuple(n for n in ast.walk(self.context.module_nodes_by_file_path[fp]) if isinstance(n, ast.Call) and SourceByteSpan.from_node(n) == span)
        if len(matches) != 1: raise ValueError(f'Component call span in {fp!r} resolved to {len(matches)} nodes')
        rewritten = copy.deepcopy(matches[0])
        mapped = frozenset(pn for _, pn in edge.field_mapping)
        pos_names = tuple(p.name for p in rc.call_signature.parameters if p.kind.accepts_positional and not p.kind.variadic)
        rewritten.args = [a for i, a in enumerate(rewritten.args) if i >= len(pos_names) or pos_names[i] not in mapped]
        rewritten.keywords = [kw for kw in rewritten.keywords if kw.arg not in mapped]
        for src_sym in edge.carrier_source_participant_symbols:
            rw = by_sym[src_sym]
            xf = _NameLoadToAttrTransformer(rw.carrier_param, rw.fields_by_param)
            rewritten.args = [cast(ast.expr, xf.visit(a)) for a in rewritten.args]
            rewritten.keywords = [ast.keyword(arg=kw.arg, value=cast(ast.expr, xf.visit(kw.value))) for kw in rewritten.keywords]
        rewritten.keywords.append(ast.keyword(arg=carrier_params[edge.callee_symbol], value=edge.carrier_value_reference(carrier_params).as_expression()))
        return SourceTextSpanReplacement.from_offsets(start_offset=so, end_offset=eo, replacement_source=ast.unparse(rewritten))


@dataclass(frozen=True, kw_only=True)
class CarrierCollapseOperationABC(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, authority_target, _ = self.target_node_from_context(snapshot)
        if not authority_target.node_kind.is_class: raise ValueError('carrier-collapse authority target must be a class')
        if not (components := self.current_components_for_authority(snapshot, authority_target)): raise ValueError(f'Authority {authority_target.qualname!r} has no current carrier-collapse components')
        for component in components: component.require_rewrite_authority()
        return tuple(edit for component in components for edit in _ClosedCarrierCollapseSourceRewrite(context=snapshot, component=component, rationale=self.rationale).source_edits())

    @abstractmethod
    def current_components_for_authority(self, snapshot: CodemodSourceSnapshot, authority_target: AstTargetDigest) -> tuple[ClosedCarrierCollapseComponent, ...]: raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class CollapseClosedParameterConveyorOperation(CarrierCollapseOperationABC):
    def current_components_for_authority(self, snapshot: CodemodSourceSnapshot, authority_target: AstTargetDigest) -> tuple[ClosedCarrierCollapseComponent, ...]:
        sym = snapshot.source_index.symbol_for_target(authority_target)
        return tuple(c for c in ClosedParameterConveyorComponentBuilder.from_modules(snapshot.parsed_modules).assessed_components() if c.authority.class_symbol == sym)


@dataclass(frozen=True, kw_only=True)
class CollapseDeclaredCarrierExpansionOperation(CarrierCollapseOperationABC):
    def current_components_for_authority(self, snapshot: CodemodSourceSnapshot, authority_target: AstTargetDigest) -> tuple[ClosedCarrierCollapseComponent, ...]:
        sym = snapshot.source_index.symbol_for_target(authority_target)
        return tuple(a for a in DeclaredCarrierExpansionBuilder.from_modules(snapshot.parsed_modules).assessed_components() if a.component.carrier_class_symbol == sym)
