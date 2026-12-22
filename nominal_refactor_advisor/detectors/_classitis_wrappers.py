from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, CompactModuleIdentity, ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.compound_classitis import WrapperTowerCandidate, find_wrapper_tower_candidates
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassRepositoryContext, DetectorConfig, SingleProjectionSpecDetector, finding_spec_template, path_outside_scope as _outside_scope
from nominal_refactor_advisor.detectors._class_overlap import FocusedClassOverlapDetectorBase
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_mixin import _base_simple_name, _is_dataclass_decorator
from nominal_refactor_advisor.refactors.collapse_namespace_class import CollapseNamespaceClassOperation, collect_module_namespace_class_bindings, inspect_namespace_class_node, namespace_class_refs_are_safe, top_level_class_defs_by_line
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder
from nominal_refactor_advisor.refactors.collapse_wrapper import CollapseSingleCallerWrapperOperation, CollapseWrapperTowerOperation, WrapperCollapseMode, screen_single_caller_wrapper_candidate
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_TRIVIAL_WRAPPER_BASES: frozenset[str] = frozenset({'object', 'Generic'})
_LIFECYCLE_ONLY_METHODS: frozenset[str] = frozenset({'__init__', '__post_init__', '__repr__', '__eq__', '__hash__'})
_OPEN_EXTENSION_NAME_MARKERS: tuple[str, ...] = ('Extension', 'Plugin', 'Hook')
_EXCLUDED_BASE_NAMES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'Protocol', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'Exception', 'BaseException', 'NamedTuple', 'TypedDict'})
SingleCallerWrapperCandidate = declare_record('SingleCallerWrapperCandidate', [('class_name', 'str'), ('line', 'int'), ('method_count', 'int')])
NamespaceClassCandidate = declare_record('NamespaceClassCandidate', [('constant_count', 'int'), ('own_member_names', 'tuple[str, ...]')], _bases=(SingleCallerWrapperCandidate,))
UppercaseCallSite = declare_record('UppercaseCallSite', [('called_name', 'str'), ('line', 'int'), ('enclosing_scope', 'str')], slots=True)
ClassitisWrapperModuleProjection = declare_record('ClassitisWrapperModuleProjection', [('is_test_module', 'bool'), ('namespace_candidates', 'tuple[NamespaceClassCandidate, ...]'), ('wrapper_candidates', 'tuple[SingleCallerWrapperCandidate, ...]'), ('imported_symbols', 'tuple[tuple[str, str], ...]'), ('imported_modules', 'tuple[str, ...]'), ('uppercase_calls', 'tuple[UppercaseCallSite, ...]'), ('non_import_upper_refs', 'tuple[tuple[str, str], ...]'), ('accessed_attrs', 'frozenset[str]')], _bases=(CompactModuleIdentity,))

def _looks_like_class_name(name: str) -> bool: return bool((s := name.lstrip('_'))) and s[0].isupper()

def _resolve_relative_import_module(current_module: str, file_path: str, module: str | None, level: int) -> str:
    if level <= 0: return module or ''
    parts = current_module.split('.') if current_module else []
    pkg_parts = parts if Path(file_path).name == '__init__.py' else parts[:-1]
    if (drop := level - 1) > len(pkg_parts): return module or ''
    base = pkg_parts[:len(pkg_parts) - drop] if drop else pkg_parts
    return '.'.join((*base, module)) if module else '.'.join(base)

def _collect_module_facts(root: ast.AST, module_name: str, file_path: str) -> tuple[set[tuple[str, str]], set[str], list[UppercaseCallSite], set[tuple[str, str]], set[str]]:
    imported_symbols: set[tuple[str, str]] = set()
    imported_modules: set[str] = set()
    uppercase_calls: list[UppercaseCallSite] = []
    non_import_upper_refs: set[tuple[str, str]] = set()
    accessed_attrs: set[str] = set()
    scope_stack: list[str] = []
    def _scope() -> str: return f"{module_name}.{'.'.join(scope_stack)}" if scope_stack else module_name
    def _record_ann(expr: ast.expr | None) -> None:
        if expr is None: return
        sc = _scope()
        for n in ast.walk(expr):
            if isinstance(n, ast.Name) and _looks_like_class_name(n.id): non_import_upper_refs.add((n.id, sc))
            elif isinstance(n, ast.Attribute) and _looks_like_class_name(n.attr): non_import_upper_refs.add((n.attr, sc))
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Import(): imported_modules.update((a.name for a in node.names))
            case ast.ImportFrom():
                if (resolved := _resolve_relative_import_module(module_name, file_path, node.module, node.level)): imported_modules.add(resolved)
                for a in node.names:
                    if a.name != '*':
                        imported_symbols.add((a.name, resolved))
                        if resolved: imported_modules.add(f'{resolved}.{a.name}')
            case ast.ClassDef():
                for child in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)): _visit(child)
                scope_stack.append(node.name)
                for stmt in node.body: _visit(stmt)
                scope_stack.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list: _visit(dec)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *(x for x in (node.args.vararg, node.args.kwarg) if x)): _record_ann(arg.annotation)
                _record_ann(node.returns)
                for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x)): _visit(d)
                scope_stack.append(node.name)
                for stmt in node.body: _visit(stmt)
                scope_stack.pop()
            case ast.AnnAssign():
                _record_ann(node.annotation)
                _visit(node.target)
                if node.value: _visit(node.value)
            case ast.Call():
                if _looks_like_class_name((called := ExpressionReference.decoded(node.func).terminal_name or '')): uppercase_calls.append(UppercaseCallSite(called, node.lineno, _scope()))
                visit_children(node, _visit)
            case ast.Name():
                if _looks_like_class_name(node.id): non_import_upper_refs.add((node.id, _scope()))
            case ast.Attribute():
                accessed_attrs.add(node.attr)
                if _looks_like_class_name(node.attr): non_import_upper_refs.add((node.attr, _scope()))
                _visit(node.value)
            case _: visit_children(node, _visit)
    _visit(root)
    return (imported_symbols, imported_modules, uppercase_calls, non_import_upper_refs, accessed_attrs)

class ClassitisWrapperModuleFamily(CollectedFamily[ClassitisWrapperModuleProjection]):
    item_type = ClassitisWrapperModuleProjection
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ClassitisWrapperModuleProjection]:
        fp, mod_name = (parsed_module.file_path, parsed_module.module_name)
        is_test = is_test_module_path(fp)
        exported: frozenset[str] = frozenset() if is_test else frozenset(_AllExportFinder.in_module(parsed_module.module).all_names)
        ns_cands: list[NamespaceClassCandidate] = []
        wrap_cands: list[SingleCallerWrapperCandidate] = []
        if not is_test:
            for cls_node in top_level_class_defs_by_line(parsed_module.module).values():
                if cls_node.name in exported: continue
                if not cls_node.keywords and all((_base_simple_name(b) in _TRIVIAL_WRAPPER_BASES for b in cls_node.bases)) and all((_is_dataclass_decorator(d) for d in cls_node.decorator_list)):
                    if (mcount := sum((1 for s in cls_node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name not in _LIFECYCLE_ONLY_METHODS))) >= 1:
                        wrap_cands.append(SingleCallerWrapperCandidate(cls_node.name, cls_node.lineno, mcount))
                if (insp := inspect_namespace_class_node(cls_node)).ok and namespace_class_refs_are_safe(parsed_module.module, parsed_module.source, class_name=cls_node.name, local_names=frozenset({cls_node.name}), module_aliases=frozenset(), own_member_names=frozenset((own_names := tuple((m.name for m in insp.members)))), excluded_node_ids=frozenset({id(cls_node)})):
                    ns_cands.append(NamespaceClassCandidate(cls_node.name, cls_node.lineno, insp.method_count, insp.constant_count, own_names))
        imp_syms, imp_mods, up_calls, up_refs, attrs = _collect_module_facts(parsed_module.module, mod_name, fp)
        return [ClassitisWrapperModuleProjection(fp, mod_name, is_test, tuple(ns_cands), tuple(wrap_cands), tuple(sorted(imp_syms)), tuple(sorted(imp_mods)), tuple(up_calls), tuple(sorted(up_refs)), frozenset(attrs))]

def _load_parsed_file(file_path: str, cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None]) -> tuple[str, ast.Module, dict[int, ast.ClassDef]] | None:
    if file_path in cache: return cache[file_path]
    try:
        src = Path(file_path).read_text(encoding='utf-8')
        tree = ast.parse(src, filename=file_path)
        cache[file_path] = (loaded := (src, tree, top_level_class_defs_by_line(tree)))
        return loaded
    except (OSError, SyntaxError, UnicodeDecodeError):
        cache[file_path] = None
        return None

def _has_excluded_base_or_ancestry(cls_symbol: str, class_index: CompactClassFamilyIndex) -> bool:
    def _is_excl(idx: CompactIndexedClass) -> bool:
        return idx.simple_name in _EXCLUDED_BASE_NAMES or any((b.rsplit('.', 1)[-1] in _EXCLUDED_BASE_NAMES for b in idx.declared_base_names)) or any((r.source_parts and r.source_parts[-1] in _EXCLUDED_BASE_NAMES for r in idx.base_references))
    return any((sym.rsplit('.', 1)[-1] in _EXCLUDED_BASE_NAMES or ((idx := class_index.class_for(sym)) is not None and _is_excl(idx)) for sym in (cls_symbol, *class_index.ancestor_symbols(cls_symbol))))

_ClassitisWrapperDetector = declare_member('_ClassitisWrapperDetector', (SingleProjectionSpecDetector[ClassitisWrapperModuleProjection],), primary_projection_family=ClassitisWrapperModuleFamily)

class StatelessNamespaceClassDetector(_ClassitisWrapperDetector, ClassTargetFindingRecipeSynthesizer):
    detector_id = 'stateless_namespace_class'
    recipe_reason = 'Un-nest stateless namespace-bag class into module-level functions and constants.'
    collapse_operation_type = CollapseNamespaceClassOperation
    finding_spec = finding_spec_template(PatternId.STATELESS_NAMESPACE_CLASS, 'Stateless namespace-bag class restates module scope without inheritance', 'A top-level class with zero bases, zero subclasses, and zero instance state that only groups `@staticmethod`/`@classmethod` methods and constants supplies no inheritance edge. Un-nest it into module-level functions and constants with `nra codemod collapse-namespace-class` (Paper1 Thm 4.6).', 'module-level functions and constants (`nra codemod collapse-namespace-class`)', 'a top-level zero-base stateless namespace-bag class with zero subclasses', (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[ClassitisWrapperModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        proj_by_mod = {p.module_name: p for p in projections}
        importers_by_symbol: dict[tuple[str, str], set[str]] = defaultdict(set)
        importers_by_module: dict[str, set[str]] = defaultdict(set)
        for p in projections:
            for sym_name, src_mod in p.imported_symbols:
                if src_mod: importers_by_symbol[src_mod, sym_name].add(p.module_name)
            for imp_mod in p.imported_modules: importers_by_module[imp_mod].add(p.module_name)
        parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None] = {}
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda p: (p.file_path, p.module_name)):
            if proj.is_test_module or not proj.namespace_candidates: continue
            for cand in proj.namespace_candidates:
                if class_index.descendant_symbols((cls_sym := f'{proj.module_name}.{cand.class_name}')) or _has_excluded_base_or_ancestry(cls_sym, class_index): continue
                cand_imps = (importers_by_symbol.get((proj.module_name, cand.class_name), set()) | importers_by_module.get(proj.module_name, set())) - {proj.module_name}
                involved = (proj.file_path, *(proj_by_mod[m].file_path for m in cand_imps if m in proj_by_mod))
                if _outside_scope(involved, in_scope_paths): continue
                own_names, reexported_by, safe = (frozenset(cand.own_member_names), set(), True)
                for imp_mod in sorted(cand_imps):
                    if (ip := proj_by_mod.get(imp_mod)) is None: continue
                    if (loaded := _load_parsed_file(ip.file_path, parsed_cache)) is None:
                        safe = False
                        break
                    imp_src, imp_tree, _ = loaded
                    if cand.class_name not in imp_src: continue
                    if (b := collect_module_namespace_class_bindings(imp_tree, module_name=ip.module_name, file_path=ip.file_path, source_module=proj.module_name, class_name=cand.class_name)).refusal:
                        safe = False
                        break
                    if b.local_names: reexported_by.add(ip.module_name)
                    if (b.local_names or b.module_aliases) and not namespace_class_refs_are_safe(imp_tree, imp_src, class_name=cand.class_name, local_names=b.local_names, module_aliases=b.module_aliases, own_member_names=own_names):
                        safe = False
                        break
                if safe and not any((importers_by_symbol.get((rm, cand.class_name)) for rm in reexported_by)):
                    matches.append((f"`{cand.class_name}` is a stateless namespace-bag class ({cand.method_count} method(s){(f' and {cand.constant_count} constant(s)' if cand.constant_count else '')}, zero bases, zero subclasses): un-nest it into module-level functions and constants via `nra codemod collapse-namespace-class {proj.file_path} {cand.class_name}`.", (SourceLocation(proj.file_path, cand.line, cand.class_name),)))
        return matches

class SingleCallerWrapperDetector(_ClassitisWrapperDetector, ClassTargetFindingRecipeSynthesizer):
    detector_id = 'single_caller_wrapper'
    recipe_reason = 'Fold single-caller wrapper class onto its sole owner or module-level functions.'
    collapse_operation_type = CollapseSingleCallerWrapperOperation
    finding_spec = finding_spec_template(PatternId.SINGLE_CALLER_WRAPPER, 'Single-caller wrapper class adds indirection without shared inheritance', 'A zero-base, zero-subclass wrapper class instantiated from only one caller scope (either an owner-bound delegate attribute or an ephemeral single-caller helper) adds class boilerplate without shared inheritance. Fold it onto its sole owner or module functions with `nra codemod collapse-single-caller-wrapper` (Paper1 Thm 4.6).', 'methods folded onto the sole owner or module-level functions (`nra codemod collapse-single-caller-wrapper`)', 'a zero-base, zero-subclass class instantiated from a single caller scope', (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[ClassitisWrapperModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        proj_by_mod = {p.module_name: p for p in projections}
        importers_by_symbol: dict[tuple[str, str], set[str]] = defaultdict(set)
        calls_by_name: dict[str, list[tuple[str, UppercaseCallSite]]] = defaultdict(list)
        refs_by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for p in projections:
            for sym_name, src_mod in p.imported_symbols:
                if src_mod: importers_by_symbol[src_mod, sym_name].add(p.module_name)
            for call in p.uppercase_calls: calls_by_name[call.called_name].append((p.module_name, call))
            for ref_name, sc in p.non_import_upper_refs: refs_by_name[ref_name].append((p.module_name, sc))
        parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None] = {}
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda p: (p.file_path, p.module_name)):
            if proj.is_test_module or not proj.wrapper_candidates: continue
            for cand in proj.wrapper_candidates:
                cls_sym = f'{proj.module_name}.{cand.class_name}'
                if any((m in cand.class_name for m in _OPEN_EXTENSION_NAME_MARKERS)) or ((idx := class_index.class_for(cls_sym)) is not None and idx.is_abstract) or class_index.descendant_symbols(cls_sym) or _has_excluded_base_or_ancestry(cls_sym, class_index): continue
                importers = importers_by_symbol.get((proj.module_name, cand.class_name), set())
                allowed = importers | {proj.module_name}
                ctors = [(m, c) for m, c in calls_by_name.get(cand.class_name, ()) if m in allowed and not (c.enclosing_scope == cls_sym or c.enclosing_scope.startswith(f'{cls_sym}.'))]
                if len((caller_scopes := {(m, c.enclosing_scope) for m, c in ctors})) != 1: continue
                caller_mod, caller_scope = next(iter(caller_scopes))
                if (caller_proj := proj_by_mod.get(caller_mod)) is None or caller_proj.is_test_module or any((im != caller_mod for im in importers)) or any((rm != caller_mod for rm, rsc in refs_by_name.get(cand.class_name, ()) if rm in allowed and not (rsc == cls_sym or rsc.startswith(f'{cls_sym}.')))) or _outside_scope((proj.file_path, caller_proj.file_path), in_scope_paths): continue
                call_lines = tuple(sorted({c.line for _, c in ctors}))
                if (w_loaded := _load_parsed_file(proj.file_path, parsed_cache)) is None or (c_loaded := _load_parsed_file(caller_proj.file_path, parsed_cache)) is None or (wnode := w_loaded[2].get(cand.line)) is None: continue
                if (mode := screen_single_caller_wrapper_candidate(wrapper_node=wnode, wrapper_module_tree=w_loaded[1], caller_tree=c_loaded[1], caller_lines_of_calls=call_lines, wrapper_simple=cand.class_name)) is None: continue
                if (needle := mode.external_attr_needle()) and any((o.file_path not in {proj.file_path, caller_proj.file_path} and needle in o.accessed_attrs for o in projections)): continue
                matches.append((f'`{cand.class_name}` is a single-caller wrapper ({mode.summary_label(caller_scope)}; {cand.method_count} method(s)): fold it onto its sole owner or module functions via `nra codemod collapse-single-caller-wrapper {proj.file_path} {cand.class_name}`.', (SourceLocation(proj.file_path, cand.line, cand.class_name), SourceLocation(caller_proj.file_path, call_lines[0], caller_scope))))
        return matches

class CompoundWrapperTowerDetector(FocusedClassOverlapDetectorBase[WrapperTowerCandidate], ClassTargetFindingRecipeSynthesizer):
    detector_id = 'compound_wrapper_tower'
    recipe_reason = 'Collapse compound-named single-inheritance wrapper tower into one flat multiple-inheritance class and delete intermediate wrappers (Paper 1 Fig. 10, Thm 4.6).'
    collapse_operation_type = CollapseWrapperTowerOperation
    finding_spec = finding_spec_template(PatternId.COMPOUND_WRAPPER_TOWER, 'Compound-named single-inheritance wrapper tower can collapse to flat multiple inheritance', 'A linear single-inheritance chain of compound-named forwarding wrappers whose added constituents match existing orthogonal providers inflates class count without lowering the outside-pair floor. Collapse the tower into one flat multiple-inheritance class with `nra codemod collapse-wrapper-tower` (Paper1 Fig. 10, Thm 4.6, Prop 4.2).', 'wrapper tower collapsed into flat multiple inheritance (`nra codemod collapse-wrapper-tower`)', 'two or more monotonically compound-named single-inheritance forwarding wrappers over orthogonal providers', (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    finding_renderer = CandidateFindingRenderer(summary=lambda c: f"Wrapper tower `{c.base.simple_name} -> {', '.join((i.simple_name for i in c.intermediate_wrappers))} -> {c.leaf.simple_name}` (score={c.combined_score:.2f}, est -{c.estimated_loc_saved} LOC) collapses to flat MI `class {c.leaf.simple_name}({', '.join((r.simple_name for r in (c.base, *c.matched_providers)))})`.", evidence=lambda c: (SourceLocation(c.leaf.file_path, c.leaf.line, c.leaf.qualname), *(SourceLocation(i.file_path, i.line, i.qualname) for i in c.intermediate_wrappers), *(SourceLocation(p.file_path, p.line, p.qualname) for p in c.matched_providers)))
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[WrapperTowerCandidate, ...]:
        verdicts = self._verdicts_for_compact_context(context)
        candidates = find_wrapper_tower_candidates(verdicts.class_index, class_uses=verdicts.uses, declared_c3=verdicts)
        return candidates if (t := context.focused_class_symbols) is None else tuple((c for c in candidates if c.leaf.symbol in t or any((l.symbol in t for l in c.layers))))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (t := self._focused_target_symbols(modules, includes_path)): return []
        projs = tuple((CompactModuleClassProjectionFamily._required_module_projection(m) if m.has_family_batch(CompactModuleClassProjectionFamily) else CompactModuleClassProjectionFamily.collect(m)[0] for m in modules))
        idx = CompactClassFamilyIndex.from_modules(tuple(modules))
        verdicts = ClassOverlapVerdicts(projs, idx)
        return [self._finding_for_candidate(c) for c in find_wrapper_tower_candidates(idx, class_uses=verdicts.uses, declared_c3=verdicts) if c.leaf.symbol in t or any((l.symbol in t for l in c.layers))]

__all__ = ('CompoundWrapperTowerDetector', 'ClassitisWrapperModuleFamily', 'ClassitisWrapperModuleProjection', 'NamespaceClassCandidate', 'SingleCallerWrapperCandidate', 'SingleCallerWrapperDetector', 'StatelessNamespaceClassDetector', 'UppercaseCallSite')
