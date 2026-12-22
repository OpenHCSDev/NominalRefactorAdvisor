from __future__ import annotations
import ast
from collections.abc import Callable, Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import AstFreeCollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import SingleProjectionSpecDetector, finding_spec_template, path_outside_scope as _path_outside_scope
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_mixin import _base_simple_name, _declares_open_extension_attr
from nominal_refactor_advisor.refactors.collapse_protocol import CollapseProtocolOperation, _AllExportFinder, _AnyReferenceFinder, _ContractBodyInspector, _StructuralSatisfierIndex, _is_protocol_class, _is_thin_module_boilerplate, _minimal_inheritance_roots, _mro_member_sets_for_class, _structural_satisfiers, evaluate_collapse_protocol_finding
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.semantic_match import as_ast
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
_PROTOCOL_BASE_NAME = 'Protocol'
_PROTECTED_FILENAMES = frozenset({'__init__.py', '__main__.py'})
ProtocolDeclRecord = declare_record('ProtocolDeclRecord', [('qualname', 'str'), ('simple_name', 'str'), ('line', 'int'), ('required_methods', 'frozenset[str]'), ('required_attrs', 'frozenset[str]'), ('is_generic', 'bool'), ('has_same_module_ref', 'bool'), ('is_thin_contract_module', 'bool')], _bases=(FastSlottedState,), slots=True)
RedundantProtocolModuleProjection = declare_record('RedundantProtocolModuleProjection', [('file_path', 'str'), ('module_name', 'str'), ('is_test', 'bool'), ('imported_modules', 'frozenset[str]'), ('imported_names_by_module', 'tuple[tuple[str, frozenset[str]], ...]'), ('bare_imported_modules', 'frozenset[str]'), ('referenced_names', 'frozenset[str]'), ('protocols', 'tuple[ProtocolDeclRecord, ...]')], _bases=(FastSlottedState,), slots=True)

class RedundantProtocolModuleFamily(AstFreeCollectedFamily[RedundantProtocolModuleProjection]):
    item_type = RedundantProtocolModuleProjection
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[RedundantProtocolModuleProjection]:
        if (tree_mod := as_ast(parsed_module.module, ast.Module)) is None: return []
        mod_name = parsed_module.module_name
        imported_mods, bare_mods, ref_names = (set(), set(), set())
        imported_names: dict[str, set[str]] = {}
        parts = mod_name.split('.')
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.Import(names=aliases):
                    for a in aliases:
                        imported_mods.add(a.name)
                        bare_mods.add(a.name)
                case ast.ImportFrom(level=lvl, module=mod, names=aliases):
                    base_mod = (mod or '') if lvl == 0 else '.'.join([*(parts[:-lvl] if lvl <= len(parts) else ()), *((mod,) if mod else ())])
                    if not base_mod: return
                    imported_mods.add(base_mod)
                    bucket = imported_names.setdefault(base_mod, set())
                    for a in aliases:
                        bucket.add(a.name)
                        imported_mods.add(f'{base_mod}.{a.name}')
                case ast.Name(id=nid): ref_names.add(nid)
                case ast.Attribute(attr=attr, value=val):
                    ref_names.add(attr)
                    _visit(val)
                case _: visit_children(node, _visit)
        _visit(tree_mod)
        all_excluded = _AllExportFinder.in_module(tree_mod).excluded_ids()
        top_classes = [s for s in tree_mod.body if isinstance(s, ast.ClassDef)]
        proto_classes = [c for c in top_classes if any((_base_simple_name(b) == _PROTOCOL_BASE_NAME for b in c.bases))]
        thin_module = Path(parsed_module.file_path).name not in _PROTECTED_FILENAMES and bool(top_classes) and len(proto_classes) == len(top_classes) and all((_is_thin_module_boilerplate(s) for s in tree_mod.body if not isinstance(s, ast.ClassDef)))
        protocols: list[ProtocolDeclRecord] = []
        for cls_node in proto_classes:
            inspector = _ContractBodyInspector.inspect(cls_node)
            ref_finder = _AnyReferenceFinder(cls_node.name, all_excluded | {id(cls_node)})
            ref_finder.visit(tree_mod)
            is_gen = bool(cls_node.type_params) or any((isinstance(b, ast.Subscript) and _base_simple_name(b.value) in {_PROTOCOL_BASE_NAME, 'Generic'} for b in cls_node.bases))
            protocols.append(ProtocolDeclRecord(qualname=cls_node.name, simple_name=cls_node.name, line=cls_node.lineno, required_methods=frozenset(inspector.required_methods), required_attrs=frozenset(inspector.required_attrs), is_generic=is_gen, has_same_module_ref=ref_finder.found, is_thin_contract_module=thin_module))
        return [RedundantProtocolModuleProjection(file_path=parsed_module.file_path, module_name=mod_name, is_test=is_test_module_path(parsed_module.file_path), imported_modules=frozenset(imported_mods), imported_names_by_module=tuple(((m, frozenset(ns)) for m, ns in sorted(imported_names.items()))), bare_imported_modules=frozenset(bare_mods), referenced_names=frozenset(ref_names), protocols=tuple(protocols))]

class RedundantProtocolDetector(SingleProjectionSpecDetector[RedundantProtocolModuleProjection], ClassTargetFindingRecipeSynthesizer):
    detector_id = 'redundant_protocol'
    recipe_reason = 'Collapse dead or single-owner Protocol directly onto its real owner.'
    collapse_operation_type = CollapseProtocolOperation
    primary_projection_family = RedundantProtocolModuleFamily
    finding_spec = finding_spec_template(PatternId.REDUNDANT_PROTOCOL, 'Dead or single-owner Protocol / thin contract class', 'A Protocol with zero references (dead) or exactly one minimal covering concrete/parent owner that is acyclically importable adds contract ceremony without polymorphism. Rewrite annotations directly to the real owner and delete the Protocol (and its emptied thin contract module) via `CollapseProtocolOperation`.', 'annotations rewritten to the real owner and ceremony Protocol / thin module deleted', 'a dead or single-owner acyclic Protocol class', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[RedundantProtocolModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        if not (proto_projs := [p for p in projections if not p.is_test and p.protocols]): return []
        candidate_pairs: list[tuple[RedundantProtocolModuleProjection, ProtocolDeclRecord, str]] = []
        if in_scope_paths:
            in_scope_ancs: set[str] = set()
            in_scope_members: list[tuple[frozenset[str], frozenset[str]]] = []
            for sym, cdecl in class_index.classes_by_symbol.items():
                if cdecl.file_path not in in_scope_paths or is_test_module_path(cdecl.file_path): continue
                in_scope_ancs.update(class_index.ancestor_symbols(sym))
                if not _is_protocol_class(cdecl, class_index):
                    all_m, call_m = _mro_member_sets_for_class(class_index, sym)
                    if call_m: in_scope_members.append((all_m, call_m))
            for proj in proto_projs:
                in_scope = proj.file_path in in_scope_paths
                for proto in proj.protocols:
                    if (psym := class_index.symbol_for(file_path=proj.file_path, qualname=proto.qualname)) is None: continue
                    if in_scope or psym in in_scope_ancs or (not proto.is_generic and proto.required_methods and len((req_all := (proto.required_methods | proto.required_attrs))) >= 2 and any((proto.required_methods.issubset(cm) and req_all.issubset(am) for am, cm in in_scope_members))):
                        candidate_pairs.append((proj, proto, psym))
        else:
            candidate_pairs = [(p, pr, psym) for p in proto_projs for pr in p.protocols if (psym := class_index.symbol_for(file_path=p.file_path, qualname=pr.qualname)) is not None]
        if not candidate_pairs: return []
        known_mods = frozenset((p.module_name for p in projections))
        match_cache: dict[str, str] = {}
        def _match_mod(raw: str) -> str:
            if (cached := match_cache.get(raw)) is not None: return cached
            if raw in known_mods: res = raw
            else:
                res, dot = ('', raw.find('.'))
                while dot != -1:
                    if (suf := raw[dot + 1:]) in known_mods:
                        res = suf
                        break
                    dot = raw.find('.', dot + 1)
            match_cache[raw] = res
            return res
        adj = {p.module_name: frozenset((m for r in p.imported_modules if (m := _match_mod(r)))) for p in projections}
        reach_cache: dict[str, frozenset[str]] = {}
        def _reaches(start: str, target: str) -> bool:
            if start == target: return True
            if (reached := reach_cache.get(start)) is None:
                visited, stack = (set(), list(adj.get(start, ())))
                while stack:
                    if (cur := stack.pop()) not in visited:
                        visited.add(cur)
                        stack.extend(adj.get(cur, ()))
                reached = reach_cache[start] = frozenset(visited)
            return target in reached
        importers_all: dict[tuple[str, str], set[str]] = {}
        importers_prod: dict[tuple[str, str], set[str]] = {}
        bare_importers: dict[str, set[str]] = {}
        for p in projections:
            for src_mod, names in p.imported_names_by_module:
                rsrc = _match_mod(src_mod) or src_mod
                for n in names:
                    importers_all.setdefault((rsrc, n), set()).add(p.module_name)
                    if not p.is_test: importers_prod.setdefault((rsrc, n), set()).add(p.module_name)
            for bm in p.bare_imported_modules: bare_importers.setdefault(_match_mod(bm) or bm, set()).add(p.module_name)
        proj_by_mod = {p.module_name: p for p in projections}
        sat_box: list[_StructuralSatisfierIndex] = []
        def _get_sat() -> _StructuralSatisfierIndex:
            if not sat_box: sat_box.append(_StructuralSatisfierIndex(class_index))
            return sat_box[0]
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj, proto, psym in candidate_pairs:
            if (pcls := class_index.classes_by_symbol.get(psym)) is None or any(((a := class_index.classes_by_symbol.get(s)) is not None and _declares_open_extension_attr(a) for s in (psym, *class_index.ancestor_symbols(psym)))): continue
            ref_all = set(importers_all.get((proj.module_name, proto.simple_name), ()))
            ref_all.update((bm for bm in bare_importers.get(proj.module_name, ()) if (bp := proj_by_mod.get(bm)) is not None and proto.simple_name in bp.referenced_names))
            if proto.has_same_module_ref: ref_all.add(proj.module_name)
            explicit_descs = [ds for ds in class_index.descendant_symbols(psym) if (dc := class_index.classes_by_symbol.get(ds)) is not None and not is_test_module_path(dc.file_path)]
            if not ref_all and not explicit_descs:
                if not _path_outside_scope((proj.file_path,), in_scope_paths):
                    thin = ' (deletes emptied thin contract module)' if proto.is_thin_contract_module else ''
                    matches.append((f'`{proto.qualname}` is an unreferenced dead Protocol with 0 references and 0 subclasses across scanned sources; delete it via `CollapseProtocolOperation`{thin}.', (SourceLocation(proj.file_path, proto.line, proto.qualname),)))
                continue
            if proto.is_generic or (osym := self._unique_owner_symbol(class_index, psym, proto, explicit_descs, _get_sat)) is None or _path_outside_scope((proj.file_path, (ocls := class_index.classes_by_symbol[osym]).file_path), in_scope_paths): continue
            prod_refs = set(importers_prod.get((proj.module_name, proto.simple_name), ())) | ({proj.module_name} if proto.has_same_module_ref else set())
            if any((rm != ocls.module_name and _reaches(ocls.module_name, rm) for rm in prod_refs)): continue
            thin = ' and deletes the emptied thin contract module' if proto.is_thin_contract_module and not proto.has_same_module_ref else ''
            matches.append((f'`{proto.qualname}` is a single-owner Protocol whose sole covering owner is `{ocls.qualname}` (`{ocls.module_name}`); rewrite annotations directly to `{ocls.simple_name}` and delete `{proto.qualname}` via `CollapseProtocolOperation`{thin}.', (SourceLocation(proj.file_path, proto.line, proto.qualname), SourceLocation(ocls.file_path, ocls.line, ocls.qualname))))
        return matches
    @staticmethod
    def _unique_owner_symbol(class_index: CompactClassFamilyIndex, proto_sym: str, proto: ProtocolDeclRecord, explicit_descendants: Sequence[str], get_satisfier_index: Callable[[], _StructuralSatisfierIndex]) -> str | None:
        has_struct = bool(proto.required_methods) and len(proto.required_methods | proto.required_attrs) >= 2
        if explicit_descendants:
            if len((roots := _minimal_inheritance_roots(class_index, explicit_descendants))) != 1: return None
            lineage = frozenset((roots[0], *class_index.descendant_symbols(roots[0])))
            return None if has_struct and any((s not in lineage for s in _structural_satisfiers(class_index, proto_sym, proto.required_methods, proto.required_attrs, satisfier_index=get_satisfier_index()))) else roots[0]
        return roots[0] if has_struct and len((roots := _minimal_inheritance_roots(class_index, _structural_satisfiers(class_index, proto_sym, proto.required_methods, proto.required_attrs, satisfier_index=get_satisfier_index())))) == 1 else None

RedundantProtocolFindingRecipeSynthesizer = declare_member('RedundantProtocolFindingRecipeSynthesizer', (PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer), target_detector_types=classmethod(lambda cls: (RedundantProtocolDetector,)), evaluate_recipe_for_finding=lambda self, finding, context=None: self.rejected_evaluation('collapsing a redundant protocol requires source context', (NeededInput.PROOF,)) if context is None else evaluate_collapse_protocol_finding(self, finding, context))
