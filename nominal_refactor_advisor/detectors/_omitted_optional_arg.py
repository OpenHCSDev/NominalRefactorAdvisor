from __future__ import annotations
import ast
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, collect_family_items, suspend_cyclic_gc
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactModuleClassHeader, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.codemod_runtime import FindingRecipeActionKey, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.omitted_optional_arg import OptionalKwargMethodCatalog, PassAvailableOptionalArgOperation, PassAvailableOptionalArgProof, _OptionalKwargMethod, _block_always_exits, _calls_in_statement_without_nested_defs, _collect_class_self_attrs, _explicit_keyword_names, _extract_target_names, _function_parameter_names, _header_calls, _is_class_or_static_method, _is_test_path, _none_narrowed_binding, _optional_none_kwonly_names, _reference_parts, _statement_assigned_targets
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
CompactOptionalArgCall = declare_record('CompactOptionalArgCall', [('enclosing_class_symbol', 'str'), ('has_self', 'bool'), ('has_cls', 'bool'), ('in_init', 'bool'), ('receiver_parts', 'tuple[str, ...]'), ('method_name', 'str'), ('passed_keywords', 'frozenset[str]'), ('bound_locals', 'frozenset[str]'), ('bound_init_self_attrs', 'frozenset[str]'), ('excluded_self_attrs', 'frozenset[str]'), ('assigned_locals', 'frozenset[str]'), ('assigned_self_attrs', 'frozenset[str]')], _bases=(RestatingSite,), namespace={'targets_enclosing_class': lambda self: bool(self.enclosing_class_symbol) and len(self.receiver_parts) == 1 and ((self.receiver_parts[0] == 'self' and self.has_self) or (self.receiver_parts[0] == 'cls' and self.has_cls))})
OmittedOptionalArgProjectionSite = declare_record('OmittedOptionalArgProjectionSite', [('module_name', 'str'), ('methods', 'tuple[_OptionalKwargMethod, ...]'), ('direct_self_attrs', 'tuple[tuple[str, frozenset[str]], ...]'), ('calls', 'tuple[CompactOptionalArgCall, ...]')], _bases=(RestatingSite,))
OmittedOptionalArgProjectionModule = declare_record('OmittedOptionalArgProjectionModule', [('sites', 'tuple[OmittedOptionalArgProjectionSite, ...]')], _bases=(RestatingSiteModule,))
OptionalKwargMethodCatalogSite = declare_record('OptionalKwargMethodCatalogSite', [('methods', 'tuple[_OptionalKwargMethod, ...]')], _bases=(RestatingSite,))
OptionalKwargMethodCatalogModule = declare_record('OptionalKwargMethodCatalogModule', [('sites', 'tuple[OptionalKwargMethodCatalogSite, ...]')], _bases=(RestatingSiteModule,))
_COMPOUND_STMT_TYPES: tuple[type[ast.AST], ...] = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)

def _walk_omitted_arg_block(statements: Sequence[ast.stmt], *, file_path: str, function_name: str, caller_symbol: str, enclosing_class_symbol: str, has_self: bool, has_cls: bool, in_init: bool, bound_locals: frozenset[str], bound_init_self_attrs: frozenset[str], excluded_self_attrs: frozenset[str], out: list[CompactOptionalArgCall]) -> None:
    cur_locals, cur_init_self, cur_excluded_self = (set(bound_locals), set(bound_init_self_attrs), set(excluded_self_attrs))
    def _record(calls: Sequence[ast.Call], al: frozenset[str], asa: frozenset[str]) -> None:
        for call in calls:
            if not isinstance(call.func, ast.Attribute) or not (method_name := call.func.attr) or method_name.startswith('_') or method_name == function_name or not (parts := _reference_parts(call.func.value)) or (passed_kw := _explicit_keyword_names(call)) is None: continue
            out.append(CompactOptionalArgCall(file_path=file_path, lineno=call.lineno, symbol=caller_symbol, group=caller_symbol, detail=(*parts, method_name), enclosing_class_symbol=enclosing_class_symbol, has_self=has_self, has_cls=has_cls, in_init=in_init, receiver_parts=parts, method_name=method_name, passed_keywords=passed_kw, bound_locals=frozenset(cur_locals), bound_init_self_attrs=frozenset(cur_init_self), excluded_self_attrs=frozenset(cur_excluded_self), assigned_locals=al, assigned_self_attrs=asa))
    def _spawn(sub_stmts: Sequence[ast.stmt], bl: frozenset[str], bis: frozenset[str], ex: frozenset[str]) -> None:
        if sub_stmts: _walk_omitted_arg_block(sub_stmts, file_path=file_path, function_name=function_name, caller_symbol=caller_symbol, enclosing_class_symbol=enclosing_class_symbol, has_self=has_self, has_cls=has_cls, in_init=in_init, bound_locals=bl, bound_init_self_attrs=bis, excluded_self_attrs=ex, out=out)
    for stmt in statements:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Attribute) and _reference_parts(target.value) == ('self',): cur_init_self.discard(target.attr); cur_excluded_self.add(target.attr)
                else: cur_locals.difference_update(_extract_target_names(target))
        elif isinstance(stmt, ast.If):
            al, asa = _statement_assigned_targets(stmt)
            _record(_header_calls(stmt), al, asa)
            sl, sis, sex = (frozenset(cur_locals | al), frozenset(cur_init_self), frozenset(cur_excluded_self))
            tl, ta = _none_narrowed_binding(stmt.test, on_true=True)
            fl, fa = _none_narrowed_binding(stmt.test, on_true=False)
            _spawn(stmt.body, sl - ({tl} if tl else set()), sis - ({ta} if ta else set()), sex | ({ta} if ta else set()))
            _spawn(stmt.orelse, sl - ({fl} if fl else set()), sis - ({fa} if fa else set()), sex | ({fa} if fa else set()))
            if _block_always_exits(stmt.body):
                if fl: cur_locals.discard(fl)
                if fa: cur_init_self.discard(fa); cur_excluded_self.add(fa)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
            al, asa = _statement_assigned_targets(stmt)
            _record(_header_calls(stmt), al, asa)
            sl, sis, sex = (frozenset(cur_locals | al), frozenset(cur_init_self), frozenset(cur_excluded_self))
            blocks: Sequence[Sequence[ast.stmt]] = (stmt.body, *(h.body for h in stmt.handlers), stmt.orelse, stmt.finalbody) if isinstance(stmt, ast.Try) else (stmt.body,) if isinstance(stmt, (ast.With, ast.AsyncWith)) else (stmt.body, stmt.orelse)
            for block in blocks: _spawn(block, sl, sis, sex)
        else:
            al, asa = _statement_assigned_targets(stmt)
            _record(_calls_in_statement_without_nested_defs(stmt), al, asa)
            cur_locals.update(al)
            if in_init: cur_init_self.update(asa); cur_excluded_self.difference_update(asa)

def _iter_shallow_class_defs(node: ast.AST, prefix: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], ast.ClassDef]]:
    for child in ast.iter_child_nodes(node):
        if (ct := type(child)) is ast.ClassDef:
            assert isinstance(child, ast.ClassDef)
            next_prefix = (*prefix, child.name)
            yield (next_prefix, child)
            yield from _iter_shallow_class_defs(child, next_prefix)
        elif ct in _COMPOUND_STMT_TYPES: yield from _iter_shallow_class_defs(child, prefix)

def _collect_module_optional_kwarg_methods(parsed_module: ParsedModule) -> list[_OptionalKwargMethod]:
    if _is_test_path(parsed_module.file_path) or ('classmethod' not in (source := parsed_module.source) and 'staticmethod' not in source) or 'None' not in source: return []
    methods: list[_OptionalKwargMethod] = []
    for qualname_parts, class_node in _iter_shallow_class_defs(parsed_module.module, ()):
        class_symbol = f"{parsed_module.module_name}.{'.'.join(qualname_parts)}"
        for item in class_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.decorator_list and item.args.kwonlyargs and not item.name.startswith('_') and _is_class_or_static_method(item) and (kw_names := _optional_none_kwonly_names(item)):
                methods.append(_OptionalKwargMethod(owner_symbol=class_symbol, owner_file_path=parsed_module.file_path, owner_line=item.lineno, method_name=item.name, optional_kwonly_names=kw_names))
    return methods

class OmittedOptionalArgProjectionFamily(RestatingSiteFamily[OmittedOptionalArgProjectionModule]):
    item_type = OmittedOptionalArgProjectionModule
    focused_report_local_only = False
    cache_payload_max_bytes = 500000
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OmittedOptionalArgProjectionSite]:
        if _is_test_path(parsed_module.file_path): return
        methods: list[_OptionalKwargMethod] = []
        direct_self_attrs: list[tuple[str, frozenset[str]]] = []
        calls: list[CompactOptionalArgCall] = []
        def _walk(stmts: Sequence[ast.stmt], class_stack: list[str], prefix_stack: list[str]) -> None:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    class_stack.append(node.name); prefix_stack.append(node.name)
                    direct_self_attrs.append((f"{parsed_module.module_name}.{'.'.join(class_stack)}", _collect_class_self_attrs(node)))
                    _walk(node.body, class_stack, prefix_stack)
                    prefix_stack.pop(); class_stack.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    enclosing_cls = f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else ''
                    if class_stack and len(prefix_stack) == len(class_stack) and node.decorator_list and node.args.kwonlyargs and not node.name.startswith('_') and _is_class_or_static_method(node) and (kw_names := _optional_none_kwonly_names(node)):
                        methods.append(_OptionalKwargMethod(owner_symbol=enclosing_cls, owner_file_path=parsed_module.file_path, owner_line=node.lineno, method_name=node.name, optional_kwonly_names=kw_names))
                    if not node.name.startswith('test_'):
                        all_pos = (*node.args.posonlyargs, *node.args.args)
                        first_p = all_pos[0].arg if enclosing_cls and all_pos else ''
                        _walk_omitted_arg_block(node.body, file_path=parsed_module.file_path, function_name=node.name, caller_symbol=f"{''.join((f'{p}.' for p in prefix_stack))}{node.name}", enclosing_class_symbol=enclosing_cls, has_self=first_p == 'self', has_cls=first_p == 'cls', in_init=node.name == '__init__', bound_locals=_function_parameter_names(node), bound_init_self_attrs=frozenset(), excluded_self_attrs=frozenset(), out=calls)
                    prefix_stack.append(node.name)
                    _walk(node.body, class_stack, prefix_stack)
                    prefix_stack.pop()
                elif isinstance(node, _COMPOUND_STMT_TYPES):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): _walk((child,), class_stack, prefix_stack)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): _walk(child.body, class_stack, prefix_stack)
        _walk(parsed_module.module.body, [], [])
        if methods or direct_self_attrs or calls:
            yield OmittedOptionalArgProjectionSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), module_name=parsed_module.module_name, methods=tuple(methods), direct_self_attrs=tuple(direct_self_attrs), calls=tuple(calls))

class OptionalKwargMethodCatalogFamily(RestatingSiteFamily[OptionalKwargMethodCatalogModule]):
    item_type = OptionalKwargMethodCatalogModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OptionalKwargMethodCatalogSite]:
        if (methods := _collect_module_optional_kwarg_methods(parsed_module)):
            yield OptionalKwargMethodCatalogSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), methods=tuple(methods))

class OmittedOptionalCapabilityArgDetector(SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    module_projection_families = (OmittedOptionalArgProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.OMITTED_OPTIONAL_CAPABILITY_ARG, 'Class capability call omits optional kwarg already bound in caller scope (IMPL-12)', 'Calling a class/static capability helper without forwarding an optional `= None` keyword argument that is already bound locally or on `self` silently degrades behavior to the fallback path.', 'either pass the already-bound argument explicitly or derive the capability on the receiver base class', 'class-resolved `@classmethod`/`@staticmethod` call omitting a keyword-only `= None` parameter already definitely bound in the caller', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.METHOD_ROLE,))
    def _findings_from_calls(self, *, caller_modules: Sequence[OmittedOptionalArgProjectionModule], methods_map: dict[tuple[str, str], _OptionalKwargMethod], direct_self_map: dict[str, frozenset[str]], class_projections: Sequence[CompactModuleClassHeader], class_index: CompactClassFamilyIndex, includes_path: Callable[[Path], bool] | None=None) -> list[RefactorFinding]:
        if not methods_map: return []
        method_names = frozenset((name for _, name in methods_map))
        class_resolver = CompactClassReferenceResolver.from_index(class_projections, class_index)
        catalog = OptionalKwargMethodCatalog(methods=methods_map, direct_self_attrs=direct_self_map)
        owned_self_cache: dict[str, frozenset[str]] = {}
        findings: list[RefactorFinding] = []
        for mod in caller_modules:
            for proj in mod.sites:
                for call in proj.calls:
                    if call.method_name not in method_names: continue
                    if call.targets_enclosing_class(): receiver_symbol = call.enclosing_class_symbol
                    else:
                        if not (resolved := class_resolver.symbol_for(module_name=proj.module_name, reference_parts=call.receiver_parts)) or resolved not in class_index.classes_by_symbol: continue
                        receiver_symbol = resolved
                    if not (mi := catalog.resolve_method(class_index, receiver_symbol, call.method_name)) or (includes_path is not None and not (includes_path(Path(call.file_path)) or includes_path(Path(mi.owner_file_path)))): continue
                    if call.in_init: avail_self = call.bound_init_self_attrs
                    elif call.enclosing_class_symbol: avail_self = owned_self_cache.setdefault(call.enclosing_class_symbol, catalog.owned_self_attrs(class_index, call.enclosing_class_symbol)) - call.excluded_self_attrs
                    else: avail_self = frozenset()
                    for pn in mi.optional_kwonly_names:
                        if pn in call.passed_keywords or pn in call.assigned_locals or pn in call.assigned_self_attrs: continue
                        src = pn if pn in call.bound_locals else f'self.{pn}' if call.has_self and pn in avail_self else None
                        if src is not None: findings.append(self.build_finding(f'`{call.symbol}` calls `{mi.method_name}` on `{mi.owner_symbol}` without `{pn}={src}` even though `{src}` is already bound in scope (IMPL-12); forward `{pn}={src}` or derive it on the receiver.', (SourceLocation(call.file_path, call.lineno, f'{call.symbol}.{pn}'), SourceLocation(mi.owner_file_path, mi.owner_line, f'{mi.owner_symbol}.{mi.method_name}'))))
        return findings
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        arg_modules = OmittedOptionalArgProjectionFamily.modules_in(projections_by_family)
        methods_map = {(m.owner_symbol, m.method_name): m for mod in arg_modules for proj in mod.sites for m in proj.methods}
        direct_self_map = {cs: attrs for mod in arg_modules for proj in mod.sites for cs, attrs in proj.direct_self_attrs}
        return self._findings_from_calls(caller_modules=arg_modules, methods_map=methods_map, direct_self_map=direct_self_map, class_projections=CompactModuleClassProjectionFamily.modules_in(projections_by_family), class_index=CompactClassFamilyIndex.require(context))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := [m for m in modules.modules if includes_path(m.path)]): return []
        target_paths = frozenset((m.file_path for m in target_modules))
        catalog_candidates = tuple((m for m in modules.modules if not _is_test_path(m.file_path) and ('classmethod' in m.source or 'staticmethod' in m.source) and 'None' in m.source))
        methods_map: dict[tuple[str, str], _OptionalKwargMethod] = {}
        if catalog_candidates:
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(catalog_candidates, OptionalKwargMethodCatalogFamily)
                for m in catalog_candidates:
                    for mp in collect_family_items(m, OptionalKwargMethodCatalogFamily):
                        for s in mp.sites:
                            for method in s.methods: methods_map[method.owner_symbol, method.method_name] = method
        if not methods_map: return []
        target_method_names = {m.method_name for m in methods_map.values() if m.owner_file_path in target_paths}
        all_method_names = frozenset((name for _, name in methods_map))
        caller_candidates: list[ParsedModule] = [m for m in target_modules if not _is_test_path(m.file_path) and any((n in m.source for n in all_method_names))]
        seen_paths = {m.file_path for m in caller_candidates}
        if target_method_names:
            for m in modules:
                if m.file_path not in seen_paths and not _is_test_path(m.file_path) and any((n in m.source for n in target_method_names)):
                    caller_candidates.append(m); seen_paths.add(m.file_path)
        if not caller_candidates: return []
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(caller_candidates, OmittedOptionalArgProjectionFamily)
            caller_modules = tuple((p for m in caller_candidates for p in collect_family_items(m, OmittedOptionalArgProjectionFamily)))
            matching_calls = [(proj.file_path, call) for mod in caller_modules for proj in mod.sites for call in proj.calls if call.method_name in all_method_names]
            if not matching_calls: return []
            enclosing_classes = {call.enclosing_class_symbol for _, call in matching_calls if call.enclosing_class_symbol}
            class_projections = CompactModuleClassHeader.from_modules(modules.modules) if any((not call.targets_enclosing_class() for _, call in matching_calls)) else ()
            class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        direct_self_map = {cs: attrs for mod in caller_modules for proj in mod.sites for cs, attrs in proj.direct_self_attrs}
        if enclosing_classes and (needed_files := {ac.file_path for cs in enclosing_classes if cs in class_index.classes_by_symbol for anc in class_index.ancestor_symbols(cs) if (ac := class_index.classes_by_symbol.get(anc)) is not None and ac.symbol not in direct_self_map}):
            by_file = {m.file_path: m for m in modules}
            for fp in needed_files:
                if (am := by_file.get(fp)) is not None:
                    for qp, cn in _iter_shallow_class_defs(am.module, ()): direct_self_map[f"{am.module_name}.{'.'.join(qp)}"] = _collect_class_self_attrs(cn)
        return self._normalize_findings(self._findings_from_calls(caller_modules=caller_modules, methods_map=methods_map, direct_self_map=direct_self_map, class_projections=class_projections, class_index=class_index, includes_path=includes_path), config)
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return () if not finding.evidence else FindingRecipeActionKey.from_finding_file_subjects(finding, (((c := finding.evidence[0]).file_path, f'{c.symbol}@{c.line}'),))
    missing_context_reason: ClassVar[str] = 'omitted optional arg synthesis needs source context and call/callee locations'
    min_evidence_count = 2
    missing_evidence_reason = 'omitted optional arg synthesis needs source context and call/callee locations'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        call_loc = finding.evidence[0]
        file_path, param_name = (call_loc.file_path, call_loc.symbol.rsplit('.', 1)[-1])
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(file_path, call_loc.line, call_loc.line)
        target = SourceRewriteTarget(target_id=enclosing.target_id) if enclosing is not None else SourceRewriteTarget(file_path=file_path)
        proof = PassAvailableOptionalArgProof.proved(snapshot, target, call_loc.line, param_name)
        op = PassAvailableOptionalArgOperation(target=target, call_line=call_loc.line, param_name=param_name)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=proof.rationale()).with_proved_operation(op, snapshot))
__all__ = ('CompactOptionalArgCall', 'OmittedOptionalArgProjectionModule', 'OmittedOptionalArgProjectionSite', 'OmittedOptionalArgProjectionFamily', 'OmittedOptionalCapabilityArgDetector')
