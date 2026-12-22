from __future__ import annotations
import ast
import collections.abc
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
import typing
from unittest.mock import AsyncMock, MagicMock, Mock, NonCallableMagicMock, NonCallableMock
from nominal_refactor_advisor.annotation_semantics import TYPING_MODULES
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact, ParsedModuleSet
from nominal_refactor_advisor.call_binding import CompactCallArgument, CompactFunctionSignature, CompactKeywordArgument
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_families.parsed_index import build_class_family_index
from nominal_refactor_advisor.class_identity_observations import QualifiedNames
from nominal_refactor_advisor.class_index import ClassDeclaration, ClassDeclarationIndex, CompactClassFamilyIndex, CompactModuleClassProjectionFamily, ModuleTopLevelFunctions, module_import_aliases
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CompactMultiProjectionCandidateDetector, CompactProjectionGroups, DetectorConfig, finding_spec_template
from nominal_refactor_advisor.false_distinction_observations import SiblingTestModules
from nominal_refactor_advisor.foreign_family import AssignmentStatement, FunctionDefinition
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import LineSymbolObservationMixin, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import TestContractInheritanceConcept
from nominal_refactor_advisor.refactors.fake_stand_in import InheritDeclaredContractOperation
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceLineActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

def _qnames(*objs: object) -> frozenset[str]: return frozenset((f'{getattr(o, "__module__", "")}.{getattr(o, "__qualname__", "")}' for o in objs))

_ABC_QUALIFIED_BASES = frozenset({'abc.ABC'})
_ABC_METACLASSES = frozenset({'abc.ABCMeta'})
_PROTOCOL_QUALIFIED_BASES = frozenset((f'{m}.Protocol' for m in TYPING_MODULES))
_PROTOCOL_IGNORED_METHODS = frozenset({'__init__', '__new__', '__subclasshook__', '__init_subclass__', '__class_getitem__'})
_PROTOCOL_IGNORED_ATTRIBUTES = frozenset({'__slots__', '__annotations__', '__doc__', '__orig_bases__', '__parameters__', '__protocol_attrs__'})
_FAKE_CONSTRUCTORS = _qnames(SimpleNamespace, Mock, MagicMock, AsyncMock, NonCallableMock, NonCallableMagicMock)
_RECORDING_MOCKS = _qnames(Mock, MagicMock, AsyncMock)
_BUILTIN_COLLECTIONS = _qnames(tuple, list, set, frozenset, dict)
_STATICMETHOD_DECS = _qnames(staticmethod)
_CLASSMETHOD_DECS = _qnames(classmethod)
_RECORDING_MOCK_INTERFACE = frozenset((n for n in dir(AsyncMock) if not n.startswith('_')))
_CALLBACK_MOCK_KEYWORDS = frozenset({'return_value', 'side_effect', 'wraps', 'name'})
_TYPE_CASTS = _qnames(typing.cast)
_CALLABLE_ANNOTATIONS = frozenset((f'{m}.Callable' for m in (*TYPING_MODULES, collections.abc.__name__)))
_NON_NOMINAL_TYPE_NAMES = frozenset({'builtins.object', *(f'{m}.Any' for m in TYPING_MODULES)})
_SEQUENCE_CONTAINERS = frozenset({'builtins.list', 'builtins.tuple', 'builtins.set', 'builtins.frozenset', *(f'{m}.{n}' for m in (*TYPING_MODULES, collections.abc.__name__) for n in ('Sequence', 'MutableSequence', 'Iterable', 'Collection', 'AbstractSet', 'MutableSet', 'List', 'Tuple', 'Set', 'FrozenSet'))})
_MAPPING_CONTAINERS = frozenset({'builtins.dict', *(f'{m}.{n}' for m in (*TYPING_MODULES, collections.abc.__name__) for n in ('Mapping', 'MutableMapping', 'Dict'))})
_CLASSVAR_ANNOTATIONS = frozenset((f'{m}.ClassVar' for m in TYPING_MODULES))
_KW_ONLY_ANNOTATIONS = frozenset({'dataclasses.KW_ONLY'})
_OPTIONAL_NAMES = frozenset((f'{m}.Optional' for m in TYPING_MODULES))
_UNION_NAMES = frozenset((f'{m}.Union' for m in TYPING_MODULES))
FakeUse = declare_record('FakeUse', [('line', 'int'), ('role', 'str')])
FakeStandInCandidate = declare_record('FakeStandInCandidate', [('file_path', 'str'), ('line', 'int'), ('symbol', 'str'), ('fake', 'str'), ('uses', 'tuple[FakeUse, ...]')], _bases=(LineSymbolObservationMixin,))
FakeStandInModuleSite = declare_record('FakeStandInModuleSite', [('module_name', 'str'), ('is_test', 'bool')], _bases=(RestatingSite,))
_Callee = tuple[str, CompactFunctionSignature | None, ParsedModule, str | None, dict[str, ParsedModule] | None]

def _declared_class_member_names(decl: ast.ClassDef, *, include_init_attributes: bool) -> frozenset[str]:
    members: set[str] = set()
    for stmt in decl.body:
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                if name not in _PROTOCOL_IGNORED_METHODS: members.add(name)
                if include_init_attributes and name == '__init__' and (pos := (*stmt.args.posonlyargs, *stmt.args.args)):
                    sn = pos[0].arg
                    for ch in ast.walk(stmt):
                        match ch:
                            case ast.Assign(targets=tgts): members.update((t.attr for t in tgts if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == sn and t.attr not in _PROTOCOL_IGNORED_ATTRIBUTES))
                            case ast.AnnAssign(target=ast.Attribute(value=ast.Name(id=on), attr=an)) if on == sn and an not in _PROTOCOL_IGNORED_ATTRIBUTES: members.add(an)
            case ast.AnnAssign(target=ast.Name(id=name)) if name not in _PROTOCOL_IGNORED_ATTRIBUTES: members.add(name)
            case ast.Assign(targets=tgts): members.update((t.id for t in tgts if isinstance(t, ast.Name) and t.id not in _PROTOCOL_IGNORED_ATTRIBUTES))
    return frozenset(members)

def _class_calls_inherited_init(node: ast.ClassDef) -> bool:
    inits = tuple((d for d in FunctionDefinition.within(node.body) if d.name == '__init__'))
    return not inits or any((isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == '__init__' for s in inits[-1].body for c in ast.walk(s)))

def _bind_call_arguments(sig: CompactFunctionSignature | None, call: ast.Call) -> Iterator[tuple[str | None, ast.expr]]:
    args = (*call.args, *(kw.value for kw in call.keywords))
    if sig is None or not (binding := sig.bind(tuple((CompactCallArgument(a, isinstance(a, ast.Starred)) for a in call.args)), tuple((CompactKeywordArgument(kw.arg, kw.value) for kw in call.keywords)))).is_exact:
        yield from ((None, a) for a in args)
        return
    for p in sig.parameters:
        if (b := binding.argument_for(p.name)) is not None: yield from ((p.name, v) for v in b.values)

def _annotation_members(names: QualifiedNames, ann: ast.expr) -> Iterator[ast.expr | None]:
    match ann:
        case ast.Constant(value=str(text)): yield from _annotation_members(names, ast.parse(text, mode='eval').body)
        case ast.Constant(value=None): yield None
        case ast.BinOp(left=l, op=ast.BitOr(), right=r):
            yield from _annotation_members(names, l)
            yield from _annotation_members(names, r)
        case ast.Subscript(value=head, slice=inner) if (qn := names.qualified(head)) in _OPTIONAL_NAMES or qn in _UNION_NAMES:
            for item in inner.elts if isinstance(inner, ast.Tuple) else (inner,): yield from _annotation_members(names, item)
            if qn in _OPTIONAL_NAMES: yield None
        case _: yield ann

def _is_callable_annotation(names: QualifiedNames, ann: ast.expr) -> bool:
    ms = tuple(_annotation_members(names, ann))
    return any((m is not None for m in ms)) and all((m is None or names.qualified(m) in _CALLABLE_ANNOTATIONS for m in ms))

def _declared_nominal_types(names: QualifiedNames, ann: ast.expr, *, allow_containers: bool=False) -> frozenset[str]:
    types: set[str] = set()
    for m in _annotation_members(names, ann):
        if m is None: continue
        if isinstance(m, ast.Subscript):
            if (hn := names.qualified(m.value)) and hn not in _NON_NOMINAL_TYPE_NAMES: types.add(hn)
            if allow_containers and hn in _SEQUENCE_CONTAINERS:
                for it in m.slice.elts if isinstance(m.slice, ast.Tuple) else (m.slice,):
                    if not (isinstance(it, ast.Constant) and it.value is Ellipsis): types.update(_declared_nominal_types(names, it, allow_containers=True))
            elif allow_containers and hn in _MAPPING_CONTAINERS and isinstance(m.slice, ast.Tuple) and len(m.slice.elts) == 2:
                types.update(_declared_nominal_types(names, m.slice.elts[1], allow_containers=True))
        elif (qn := names.qualified(m)) and qn not in _NON_NOMINAL_TYPE_NAMES: types.add(qn)
    return frozenset(types)

@dataclass(frozen=True)
class _ModuleClassDefs(ParsedModuleFact):
    by_qualname_and_line: dict[tuple[str, int], ast.ClassDef]
    by_line: dict[int, ast.ClassDef]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> _ModuleClassDefs:
        by_ql, by_ln = ({}, {})
        def _walk(node: ast.AST, prefix: str) -> None:
            if isinstance(node, ast.ClassDef):
                q = f'{prefix}.{node.name}' if prefix else node.name
                by_ql[q, node.lineno] = node
                by_ln.setdefault(node.lineno, node)
                for s in node.body: _walk(s, q)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nxt = f'{prefix}.{node.name}.<locals>' if prefix else f'{node.name}.<locals>'
                for s in node.body: _walk(s, nxt)
            else:
                for ch in ast.iter_child_nodes(node): _walk(ch, prefix)
        for s in parsed_module.module.body: _walk(s, '')
        return cls(by_ql, by_ln)

class _LazyParsedModuleMap(Mapping[str, ParsedModule]):
    def __init__(self, sites_by_name: dict[str, FakeStandInModuleSite], loaded: dict[str, ParsedModule]) -> None:
        self._sites_by_name, self._loaded = (sites_by_name, loaded)
    def __contains__(self, key: object) -> bool: return key in self._sites_by_name
    def __len__(self) -> int: return len(self._sites_by_name)
    def __iter__(self) -> Iterator[str]: return iter(self._sites_by_name)
    def __getitem__(self, key: str) -> ParsedModule:
        if (ex := self._loaded.get(key)) is not None: return ex
        site = self._sites_by_name[key]
        fp = Path(site.file_path)
        parsed = ParsedModule(path=fp, module_name=site.module_name, module=ast.Module(body=[], type_ignores=[]), source=fp.read_text(encoding='utf-8'))
        parsed.release_transient_ast_caches()
        self._loaded[key] = parsed
        return parsed
    def release_all(self) -> None:
        for p in self._loaded.values(): p.release_transient_ast_caches()
        self._loaded.clear()

@dataclass(frozen=True)
class _ProductionScope:
    index: ClassDeclarationIndex[typing.Any]
    modules_by_name: Mapping[str, ParsedModule]
    all_modules_by_name: Mapping[str, ParsedModule]
    import_aliases_by_module_name: Mapping[str, Mapping[str, str]]
    _member_cache: dict[tuple[str, str], tuple[ClassDeclaration, FunctionDefinition | None] | None] = field(default_factory=dict, repr=False, compare=False)
    _init_cache: dict[str, str | None] = field(default_factory=dict, repr=False, compare=False)
    _fn_cache: dict[str, _Callee | None] = field(default_factory=dict, repr=False, compare=False)
    _dc_sig_cache: dict[str, tuple[CompactFunctionSignature | None, dict[str, ParsedModule] | None]] = field(default_factory=dict, repr=False, compare=False)
    @classmethod
    def of(cls, modules: ParsedModuleSet) -> _ProductionScope:
        ci = build_class_family_index(modules)
        return cls(ci, {m.module_name: m for m in modules if not SiblingTestModules.repository_test(m)}, {m.module_name: m for m in modules}, ci.import_aliases_by_module_name)
    @classmethod
    def from_compact_index(cls, index: CompactClassFamilyIndex, sites: Sequence[FakeStandInModuleSite], aliases: Mapping[str, Mapping[str, str]]) -> tuple[_ProductionScope, _LazyParsedModuleMap]:
        loaded: dict[str, ParsedModule] = {}
        all_map = _LazyParsedModuleMap({s.module_name: s for s in sites}, loaded)
        return (cls(index, _LazyParsedModuleMap({s.module_name: s for s in sites if not s.is_test}, loaded), all_map, aliases), all_map)
    def class_node(self, rec: ClassDeclaration) -> ast.ClassDef | None:
        return None if (owner := self.all_modules_by_name.get(rec.module_name)) is None else (defs := owner.fact(_ModuleClassDefs)).by_qualname_and_line.get((rec.qualname, rec.line)) or defs.by_line.get(rec.line)
    def declares(self, sym: str) -> bool: return (r := self.index.classes_by_symbol.get(sym)) is not None and r.module_name in self.modules_by_name
    def typed(self, sym: str) -> bool: return self.declares(sym) or any((self.declares(a) for a in self.index.ancestor_symbols(sym)))
    def member(self, sym: str, name: str) -> tuple[ClassDeclaration, FunctionDefinition | None] | None:
        if (key := (sym, name)) in self._member_cache: return self._member_cache[key]
        res: tuple[ClassDeclaration, FunctionDefinition | None] | None = None
        for osym in (sym, *self.index.ancestor_symbols(sym)):
            if (rec := self.index.classes_by_symbol.get(osym)) is None or name not in rec.member_binding_names: continue
            rnode = self.class_node(rec)
            defs = tuple((d for d in FunctionDefinition.within(rnode.body) if d.name == name)) if rnode is not None else ()
            res = (rec, defs[-1] if defs else None)
            break
        self._member_cache[key] = res
        return res
    def initializer(self, sym: str) -> str | None:
        if sym in self._init_cache: return self._init_cache[sym]
        res = next((r.qualname for osym in (sym, *self.index.ancestor_symbols(sym)) if (r := self.index.classes_by_symbol.get(osym)) is not None and r.module_name in self.modules_by_name and ('__init__' in r.member_binding_names or r.dataclass_declaration.generates_construction)), None)
        self._init_cache[sym] = res
        return res
    def function(self, qname: str) -> _Callee | None:
        if qname in self._fn_cache: return self._fn_cache[qname]
        cur, res = qname, None
        for _ in range(4):
            mod_name, _, name = cur.rpartition('.')
            if (mod := self.modules_by_name.get(mod_name)) is None: break
            if (defn := mod.fact(ModuleTopLevelFunctions).functions.get(name)) is not None:
                res = (cur, CompactFunctionSignature.from_arguments(defn.args), mod, None, None)
                break
            if (reexp := mod.fact(QualifiedNames).imports.get(name)) is None: break
            cur = reexp
        self._fn_cache[qname] = res
        return res

@dataclass
class _TestModuleFakeFlow:
    module: ParsedModule
    scope: _ProductionScope
    uses: dict[ast.Call, list[FakeUse]] = field(default_factory=lambda: defaultdict(list))
    _carried_cache: dict[tuple[int, bool], frozenset[ast.Call]] = field(default_factory=dict, repr=False, compare=False)
    _binding_carried_cache: dict[tuple[int, str], frozenset[ast.Call]] = field(default_factory=dict, repr=False, compare=False)
    @cached_property
    def references(self) -> ClassSymbolResolutionAuthority:
        return ClassSymbolResolutionAuthority(parsed_module=self.module, import_aliases=module_import_aliases(self.module), known_symbols=self.scope.index.known_symbols, unique_symbols_by_name=self.scope.index.unique_symbols_by_name, allow_unique_unqualified=False, import_aliases_by_module_name=self.scope.import_aliases_by_module_name)
    @cached_property
    def qualified_names(self) -> QualifiedNames: return self.module.fact(QualifiedNames)
    @cached_property
    def node_indices(self) -> dict[ast.AST, int]: return {n: i for i, n in enumerate(self.module.syntax_index.depth_first_nodes)}
    @cached_property
    def name_indices_by_span(self) -> dict[tuple[int, int, str], int]: return {(n.lineno, n.col_offset, n.id): i for i, n in self.module.syntax_index.indexed_nodes_of_type(ast.Name)}
    def owner_index(self, node: ast.AST) -> int: return (idx := self.module.syntax_index).scopes[idx.scope_ids[self.node_indices[node]]].owner_node_index
    @cached_property
    def bound_values(self) -> dict[tuple[int, str], tuple[ast.expr, ...]]:
        vals: dict[tuple[int, str], list[ast.expr]] = defaultdict(list)
        for node in self.module.syntax_index.depth_first_nodes:
            if (stmt := AssignmentStatement.decoded(node)) is not None and stmt.value is not None:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name): vals[self.owner_index(node), tgt.id].append(stmt.value)
        return {k: tuple(v) for k, v in vals.items()}
    @cached_property
    def bound_annotations(self) -> dict[tuple[int, str], ast.expr]:
        anns: dict[tuple[int, str], ast.expr] = {}
        for node in self.module.syntax_index.depth_first_nodes:
            match node:
                case ast.arg(arg=name, annotation=ast.expr() as ann): anns[self.owner_index(node), name] = ann
                case ast.AnnAssign(target=ast.Name(id=name), annotation=ann): anns[self.owner_index(node), name] = ann
        return anns
    @cached_property
    def local_classes(self) -> dict[tuple[int, str], ast.ClassDef]: return {(self.owner_index(n), n.name): n for n in self.module.syntax_index.depth_first_nodes if isinstance(n, ast.ClassDef)}
    def binding_key(self, name: ast.Name) -> tuple[int, str] | None:
        if (ni := self.node_indices.get(name)) is None and (ni := self.name_indices_by_span.get((name.lineno, name.col_offset, name.id))) is None: return None
        idx = self.module.syntax_index
        sc = idx.scopes[idx.scope_ids[ni]]
        return next((k for owner in dict.fromkeys((sc.owner_node_index, *reversed(sc.function_node_indices), 0)) if (k := (owner, name.id)) in self.bound_values or k in self.bound_annotations or k in self.local_classes), None)
    def class_symbol(self, ref: ast.expr) -> str | None: return s if (s := self.references.symbol_for_node(ref)) in self.scope.index.classes_by_symbol else None
    def local_class(self, ref: ast.expr) -> ast.ClassDef | None: return self.local_classes.get(k) if isinstance(ref, ast.Name) and (k := self.binding_key(ref)) is not None else None
    def class_is_fake(self, ref: ast.expr) -> bool: return not self.scope.typed(s) if (s := self.class_symbol(ref)) is not None else (d := self.local_class(ref)) is not None and not any((self.production_typed(b) for b in d.bases))
    def production_typed(self, ref: ast.expr) -> bool: return self.scope.typed(s) if (s := self.class_symbol(ref)) is not None else (d := self.local_class(ref)) is not None and any((self.production_typed(b) for b in d.bases))
    @cached_property
    def fake_constructions(self) -> frozenset[ast.Call]:
        return frozenset((call for _, call in self.module.syntax_index.indexed_nodes_of_type(ast.Call) if self.references.imported_name_for_node(call.func) in _FAKE_CONSTRUCTORS or self.class_is_fake(call.func)))
    def carried(self, expr: ast.AST, visiting: frozenset[tuple[int, str]]=frozenset(), *, held: bool=False) -> frozenset[ast.Call]:
        if not self.fake_constructions: return frozenset()
        if not visiting and (cached := self._carried_cache.get((id(expr), held))) is not None: return cached
        res: frozenset[ast.Call] = frozenset()
        match expr:
            case ast.Call(args=args, keywords=kws) if expr in self.fake_constructions:
                inner = self._carried_all((*args, *(kw.value for kw in kws)), visiting, held=True)
                res = inner if held else inner | {expr}
            case ast.Call(func=fn, args=[*_, val]) if self.references.imported_name_for_node(fn) in _TYPE_CASTS: res = self.carried(val, visiting, held=held)
            case ast.Call(func=fn, args=args, keywords=kws) if self.qualified_names.qualified(fn) in _BUILTIN_COLLECTIONS: res = self._carried_all((*args, *(kw.value for kw in kws)), visiting, held=held)
            case ast.Name(ctx=ast.Load()):
                if (k := self.binding_key(expr)) is not None and k not in visiting:
                    if not visiting and (bc := self._binding_carried_cache.get(k)) is not None: res = bc
                    else:
                        res = self._carried_all(self.bound_values.get(k, ()), visiting | {k}, held=False)
                        if not visiting: self._binding_carried_cache[k] = res
            case ast.Lambda(body=it) | ast.Starred(value=it) | ast.NamedExpr(value=it) | ast.GeneratorExp(elt=it) | ast.ListComp(elt=it) | ast.SetComp(elt=it) | ast.DictComp(value=it): res = self.carried(it, visiting, held=held)
            case ast.Tuple(elts=its) | ast.List(elts=its) | ast.Set(elts=its) | ast.Dict(values=its) | ast.BoolOp(values=its): res = self._carried_all(its, visiting, held=held)
            case ast.IfExp(body=b, orelse=o): res = self._carried_all((b, o), visiting, held=held)
        if not visiting: self._carried_cache[id(expr), held] = res
        return res
    def _carried_all(self, exprs: Sequence[ast.AST | None], visiting: frozenset[tuple[int, str]], *, held: bool) -> frozenset[ast.Call]:
        return frozenset().union(*(self.carried(e, visiting, held=held) for e in exprs if e is not None))
    def instance_symbol(self, ref: ast.expr) -> str | None:
        match ref:
            case ast.Call(func=ast.Attribute(value=fn, attr='__new__')) | ast.Call(func=fn): return s if (s := self.class_symbol(fn)) is not None and self.scope.typed(s) else None
            case ast.Name():
                if (k := self.binding_key(ref)) is None: return None
                if (ann := self.bound_annotations.get(k)) is not None: return s if (s := self.class_symbol(ann)) is not None and self.scope.typed(s) else None
                syms = {self.instance_symbol(v) if isinstance(v, ast.Call) else None for v in self.bound_values.get(k, ())}
                return next(iter(syms)) if len(syms) == 1 and isinstance(next(iter(syms)), str) else None
        return None
    def callee(self, func: ast.expr) -> _Callee | None:
        if (csym := self.class_symbol(func)) is not None: return self.constructor(csym)
        if isinstance(func, ast.Attribute):
            if (oc := self.class_symbol(func.value)) is not None: return self.method(oc, func.attr, through_class=True)
            if (ic := self.instance_symbol(func.value)) is not None: return self.method(ic, func.attr, through_class=False)
        return None if (qn := self.references.imported_name_for_node(func)) is None else self.scope.function(qn)
    def constructor(self, sym: str) -> _Callee | None:
        if (found := self.scope.member(sym, '__init__')) is not None:
            rec, defn = found
            return None if rec.module_name not in self.scope.modules_by_name else (self.scope.index.classes_by_symbol[sym].qualname, None if defn is None else CompactFunctionSignature.from_arguments(defn.args).without_leading_parameters(1), self.scope.modules_by_name[rec.module_name], None, None)
        if not self.scope.declares(sym): return None
        rec = self.scope.index.classes_by_symbol[sym]
        sig, powners = self._dataclass_signature(sym)
        return (rec.qualname, sig, self.scope.modules_by_name[rec.module_name], None, powners)
    def _dataclass_signature(self, sym: str) -> tuple[CompactFunctionSignature | None, dict[str, ParsedModule] | None]:
        if sym in self.scope._dc_sig_cache: return self.scope._dc_sig_cache[sym]
        if (rec := self.scope.index.classes_by_symbol.get(sym)) is None or not rec.dataclass_declaration.generates_construction:
            self.scope._dc_sig_cache[sym] = (None, None)
            return (None, None)
        ordered: dict[str, tuple[ast.arg, bool, bool, ParsedModule]] = {}
        for asym in reversed((sym, *self.scope.index.ancestor_symbols(sym))):
            if (anc := self.scope.index.classes_by_symbol.get(asym)) is None or not anc.dataclass_declaration.generates_construction or (amod := self.scope.all_modules_by_name.get(anc.module_name)) is None or (anode := self.scope.class_node(anc)) is None: continue
            anames = amod.fact(QualifiedNames)
            kw_sec = any((isinstance(d, ast.Call) and any((kw.arg == 'kw_only' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)) for d in anode.decorator_list))
            for stmt in anode.body:
                if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name) or (aqn := anames.qualified(stmt.annotation.value if isinstance(stmt.annotation, ast.Subscript) else stmt.annotation)) in _CLASSVAR_ANNOTATIONS: continue
                if aqn in _KW_ONLY_ANNOTATIONS:
                    kw_sec = True
                    continue
                if isinstance(stmt.value, ast.Call) and any((kw.arg == 'init' and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in stmt.value.keywords)):
                    ordered.pop(stmt.target.id, None)
                    continue
                fkw = kw_sec or (isinstance(stmt.value, ast.Call) and any((kw.arg == 'kw_only' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in stmt.value.keywords)))
                fdef = any((any((kw.arg in {'default', 'default_factory'} for kw in v.keywords)) if isinstance(v, ast.Call) and isinstance(v.func, (ast.Name, ast.Attribute)) and (v.func.id if isinstance(v.func, ast.Name) else v.func.attr) == 'field' else True for v in optional_values(stmt)))
                ordered[stmt.target.id] = (ast.arg(arg=stmt.target.id, annotation=stmt.annotation), fkw, fdef, amod)
        if not ordered:
            self.scope._dc_sig_cache[sym] = (None, None)
            return (None, None)
        pos_args, pos_defs, kw_args, kw_defs, powners, seen_def = ([], [], [], [], {}, False)
        for name, (anode, is_kw, is_def, omod) in ordered.items():
            powners[name] = omod
            if is_kw:
                kw_args.append(anode)
                kw_defs.append(ast.Constant(value=None) if is_def else None)
            else:
                if seen_def and not is_def:
                    self.scope._dc_sig_cache[sym] = (None, None)
                    return (None, None)
                pos_args.append(anode)
                if is_def:
                    seen_def = True
                    pos_defs.append(ast.Constant(value=None))
        res = (CompactFunctionSignature.from_arguments(ast.arguments(posonlyargs=[], args=pos_args, vararg=None, kwonlyargs=kw_args, kw_defaults=kw_defs, kwarg=None, defaults=pos_defs)), powners)
        self.scope._dc_sig_cache[sym] = res
        return res
    def method(self, sym: str, name: str, *, through_class: bool) -> _Callee | None:
        if (found := self.scope.member(sym, name)) is None: return None
        rec, defn = found
        if (owner := self.scope.modules_by_name.get(rec.module_name)) is None or defn is None: return None
        sig = CompactFunctionSignature.from_arguments(defn.args)
        decs = {owner.fact(QualifiedNames).qualified(d) for d in defn.decorator_list}
        lbl = f'{rec.qualname}.{name}'
        if decs & _STATICMETHOD_DECS: return (lbl, sig, owner, None, None)
        if decs & _CLASSMETHOD_DECS or not through_class: return (lbl, sig.without_leading_parameters(1), owner, None, None)
        return (lbl, sig, owner, sig.parameters[0].name if sig.parameters else None, None)
    @staticmethod
    def _param_owner(callee: _Callee, param: str) -> ParsedModule: return callee[4].get(param, callee[2]) if callee[4] is not None else callee[2]
    @staticmethod
    def _param_ann(callee: _Callee, param: str) -> str | None: return None if callee[1] is None else callee[1].annotations_by_name.get(param)
    def _is_direct_fake(self, fake: ast.Call, value: ast.expr) -> bool: return value is fake or (isinstance(value, ast.Name) and (k := self.binding_key(value)) is not None and fake in self.bound_values.get(k, ()))
    def _sym_skips_init(self, sym: str) -> bool:
        rec = self.scope.index.classes_by_symbol.get(sym)
        return (rnode := (self.scope.class_node(rec) if rec is not None else None)) is not None and not _class_calls_inherited_init(rnode) and self.scope.initializer(sym) is not None
    def _local_skips_init(self, decl: ast.ClassDef) -> bool: return not _class_calls_inherited_init(decl) and any(((bs := self.class_symbol(b)) is not None and self.scope.initializer(bs) is not None for b in decl.bases))
    def inherited_qualified_bases(self, ref: ast.expr, visiting: frozenset[str]=frozenset()) -> frozenset[str]:
        if (sym := self.class_symbol(ref)) is not None:
            if sym in visiting or (rec := self.scope.index.classes_by_symbol.get(sym)) is None or self._sym_skips_init(sym): return frozenset()
            omod = self.scope.all_modules_by_name.get(rec.module_name)
            onames = omod.fact(QualifiedNames) if omod is not None else self.qualified_names
            bases, seen = (set(), visiting | {sym})
            for asym in (sym, *self.scope.index.ancestor_symbols(sym)):
                if (arec := self.scope.index.classes_by_symbol.get(asym)) is None: continue
                if arec.module_name not in self.scope.modules_by_name and self._sym_skips_init(asym): return frozenset()
                amod = self.scope.all_modules_by_name.get(arec.module_name)
                anames = amod.fact(QualifiedNames) if amod is not None else onames
                if (anode := self.scope.class_node(arec)) is None: continue
                for b in anode.bases:
                    if (q := anames.qualified(b)): bases.add(q)
                    if asym == sym and amod is self.module and q not in seen and (loc := self.local_class(b)) is not None: bases.update(self._local_bases(loc, seen))
            return frozenset(bases)
        return frozenset() if (decl := self.local_class(ref)) is None else self._local_bases(decl, visiting)
    def _local_bases(self, decl: ast.ClassDef, visiting: frozenset[str]) -> frozenset[str]:
        if (mk := f'<local>:{decl.lineno}:{decl.name}') in visiting or self._local_skips_init(decl): return frozenset()
        bases, seen = (set(), visiting | {mk})
        for b in decl.bases:
            if (q := self.qualified_names.qualified(b)): bases.add(q)
            if (nsym := self.class_symbol(b)) is not None:
                if not (nb := self.inherited_qualified_bases(b, seen)) and not self.scope.declares(nsym) and self._sym_skips_init(nsym): return frozenset()
                bases.update(nb)
            elif (nloc := self.local_class(b)) is not None:
                if self._local_skips_init(nloc): return frozenset()
                bases.update(self._local_bases(nloc, seen))
        return frozenset(bases)
    def _is_protocol_symbol(self, sym: str) -> bool:
        if sym not in self.scope.index.classes_by_symbol: return False
        for asym in (sym, *self.scope.index.ancestor_symbols(sym)):
            if (arec := self.scope.index.classes_by_symbol.get(asym)) is None or (amod := self.scope.all_modules_by_name.get(arec.module_name)) is None or (anode := self.scope.class_node(arec)) is None: continue
            anames = amod.fact(QualifiedNames)
            if any((anames.qualified(b.value if isinstance(b, ast.Subscript) else b) in _PROTOCOL_QUALIFIED_BASES for b in anode.bases)): return True
        return False
    def _is_stateless_production_abc(self, sym: str) -> bool:
        if (rec := self.scope.index.classes_by_symbol.get(sym)) is None or rec.module_name not in self.scope.modules_by_name or '.' in rec.qualname or self._is_protocol_symbol(sym) or self.scope.initializer(sym) is not None: return False
        has_abc = False
        for asym in (sym, *self.scope.index.ancestor_symbols(sym)):
            if (arec := self.scope.index.classes_by_symbol.get(asym)) is None: continue
            if '__init_subclass__' in arec.member_binding_names: return False
            if (amod := self.scope.all_modules_by_name.get(arec.module_name)) is None or (anode := self.scope.class_node(arec)) is None: continue
            anames = amod.fact(QualifiedNames)
            for kw in anode.keywords:
                if kw.arg == 'metaclass':
                    if anames.qualified(kw.value) in _ABC_METACLASSES: has_abc = True
                    else: return False
            if any((anames.qualified(b.value if isinstance(b, ast.Subscript) else b) in _ABC_QUALIFIED_BASES for b in anode.bases)): has_abc = True
        return has_abc
    def _abc_required_members(self, sym: str) -> frozenset[str]:
        abstract, concrete = (set(), set())
        for asym in (sym, *self.scope.index.ancestor_symbols(sym)):
            if (arec := self.scope.index.classes_by_symbol.get(asym)) is None or (anode := self.scope.class_node(arec)) is None: continue
            amod = self.scope.all_modules_by_name.get(arec.module_name)
            anames = amod.fact(QualifiedNames) if amod is not None else None
            for stmt in FunctionDefinition.within(anode.body):
                if any(((anames is not None and anames.qualified(d) == 'abc.abstractmethod') or (isinstance(d, ast.Name) and d.id == 'abstractmethod') or (isinstance(d, ast.Attribute) and d.attr == 'abstractmethod') for d in stmt.decorator_list)):
                    if stmt.name not in concrete: abstract.add(stmt.name)
                else: concrete.add(stmt.name)
        return frozenset(abstract)
    def _protocol_required_members(self, sym: str) -> frozenset[str]:
        req: set[str] = set()
        for asym in (sym, *self.scope.index.ancestor_symbols(sym)):
            if (arec := self.scope.index.classes_by_symbol.get(asym)) is not None and (anode := self.scope.class_node(arec)) is not None: req.update(_declared_class_member_names(anode, include_init_attributes=False))
        return frozenset(req)
    def _declared_class_members(self, ref: ast.expr, visiting: frozenset[str]=frozenset()) -> frozenset[str]:
        if (sym := self.class_symbol(ref)) is not None:
            if sym in visiting or sym not in self.scope.index.classes_by_symbol: return frozenset()
            members, seen = (set(), visiting | {sym})
            for asym in (sym, *self.scope.index.ancestor_symbols(sym)):
                if (arec := self.scope.index.classes_by_symbol.get(asym)) is None or (anode := self.scope.class_node(arec)) is None: continue
                members.update(_declared_class_member_names(anode, include_init_attributes=True))
                if asym == sym and self.scope.all_modules_by_name.get(arec.module_name) is self.module:
                    for b in anode.bases:
                        if (loc := self.local_class(b)) is not None: members.update(self._local_members(loc, seen))
            return frozenset(members)
        return frozenset() if (decl := self.local_class(ref)) is None else self._local_members(decl, visiting)
    def _local_members(self, decl: ast.ClassDef, visiting: frozenset[str]) -> frozenset[str]:
        if (mk := f'<local>:{decl.lineno}:{decl.name}') in visiting: return frozenset()
        members, seen = (set(_declared_class_member_names(decl, include_init_attributes=True)), visiting | {mk})
        for b in decl.bases:
            if self.class_symbol(b) is not None: members.update(self._declared_class_members(b, seen))
            elif (nloc := self.local_class(b)) is not None: members.update(self._local_members(nloc, seen))
        return frozenset(members)
    def satisfies_declared_contract(self, fake: ast.Call, value: ast.expr, callee: _Callee, param: str) -> bool:
        if self.references.imported_name_for_node(fake.func) in _FAKE_CONSTRUCTORS or (ann := self._param_ann(callee, param)) is None: return False
        try: aexpr = ast.parse(ann, mode='eval').body
        except SyntaxError: return False
        if not (expected := _declared_nominal_types(self._param_owner(callee, param).fact(QualifiedNames), aexpr, allow_containers=not self._is_direct_fake(fake, value))): return False
        if self.inherited_qualified_bases(fake.func) & expected: return True
        return bool((prov := self._declared_class_members(fake.func)) and any((self._is_protocol_symbol(s) and (req := self._protocol_required_members(s)) and req <= prov for s in expected)))
    @cached_property
    def contract_inheritance_matches(self) -> dict[tuple[int, str], tuple[str, int, str, str, str]]:
        idx = self.module.syntax_index
        cands_by_fake: dict[ast.Call, set[str]] = defaultdict(set)
        blocked: set[ast.Call] = set()
        for node in idx.depth_first_nodes:
            if not isinstance(node, ast.Call) or node in self.fake_constructions or (callee := self.callee(node.func)) is None: continue
            for param, val in _bind_call_arguments(callee[1], node):
                if not (fakes := self.carried(val)) or (param is not None and (ann := self._param_ann(callee, param)) is not None and _is_callable_annotation(self._param_owner(callee, param).fact(QualifiedNames), ast.parse(ann, mode='eval').body)): continue
                for fake in fakes:
                    if param is not None and self.satisfies_declared_contract(fake, val, callee, param): continue
                    if param is None or self.references.imported_name_for_node(fake.func) in _FAKE_CONSTRUCTORS or (ann := self._param_ann(callee, param)) is None:
                        blocked.add(fake)
                        continue
                    try: aexpr = ast.parse(ann, mode='eval').body
                    except SyntaxError:
                        blocked.add(fake)
                        continue
                    abcs = tuple((s for s in _declared_nominal_types(self._param_owner(callee, param).fact(QualifiedNames), aexpr, allow_containers=not self._is_direct_fake(fake, val)) if self._is_stateless_production_abc(s)))
                    if len(abcs) != 1: blocked.add(fake)
                    else: cands_by_fake[fake].add(abcs[0])
        matches: dict[tuple[int, str], tuple[str, int, str, str, str]] = {}
        for fake, csyms in cands_by_fake.items():
            if fake in blocked or len(csyms) != 1: continue
            csym, = csyms
            req, prov = (self._abc_required_members(csym), self._declared_class_members(fake.func))
            if not req <= prov or (not req and not (prov & self._protocol_required_members(csym))): continue
            if (tsym := self.class_symbol(fake.func)) is not None:
                trec = self.scope.index.classes_by_symbol.get(tsym)
                tnode = self.scope.class_node(trec) if trec is not None else None
                if trec is None or tnode is None or trec.module_name in self.scope.modules_by_name or tnode.bases or tnode.keywords: continue
                tfp, tln, tname = (trec.file_path, trec.line, trec.simple_name)
            else:
                if (lcls := self.local_class(fake.func)) is None or lcls.bases or lcls.keywords: continue
                tfp, tln, tname = (self.module.file_path, lcls.lineno, lcls.name)
            crec = self.scope.index.classes_by_symbol[csym]
            if (ni := self.node_indices.get(fake)) is not None: matches[fake.lineno, idx.lexical_symbol(ni)] = (tfp, tln, tname, crec.file_path, crec.simple_name)
        return matches
    def is_callback_mock(self, call: ast.Call) -> bool:
        if self.references.imported_name_for_node(call.func) not in _RECORDING_MOCKS or call.args: return False
        kws = {kw.arg for kw in call.keywords}
        if not kws <= _CALLBACK_MOCK_KEYWORDS: return False
        keys = frozenset((k for k, vs in self.bound_values.items() if call in vs))
        reads = tuple((p.attr for ni, n in self.module.syntax_index.indexed_nodes_of_type(ast.Name) if self.binding_key(n) in keys and isinstance((p := self.module.syntax_index.parent_node(ni)), ast.Attribute))) if keys else ()
        return not any((r not in _RECORDING_MOCK_INTERFACE for r in reads)) and bool(kws or reads)
    def candidates(self) -> Iterator[FakeStandInCandidate]:
        idx = self.module.syntax_index
        if self.fake_constructions:
            for node in idx.depth_first_nodes:
                if isinstance(node, ast.Call):
                    if node not in self.fake_constructions and (callee := self.callee(node.func)) is not None:
                        for param, val in _bind_call_arguments(callee[1], node):
                            if not (fakes := self.carried(val)) or (param is not None and (ann := self._param_ann(callee, param)) is not None and _is_callable_annotation(self._param_owner(callee, param).fact(QualifiedNames), ast.parse(ann, mode='eval').body)): continue
                            role = f'passed as self to `{callee[0]}`' if param is not None and param == callee[3] else f'passed as `{param}` to `{callee[0]}`' if param is not None else f'passed to `{callee[0]}`'
                            for fake in fakes:
                                if not (param is not None and self.satisfies_declared_contract(fake, val, callee, param)): self.uses[fake].append(FakeUse(node.lineno, role))
                elif (stmt := AssignmentStatement.decoded(node)) is not None and stmt.value is not None:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Attribute) and (((s := (self.instance_symbol(tgt.value) or self.class_symbol(tgt.value))) is not None and self.scope.typed(s)) or self.references.imported_name_for_node(tgt.value) in self.scope.modules_by_name):
                            for fake in self.carried(stmt.value): self.uses[fake].append(FakeUse(tgt.lineno, f'stored as `{tgt.attr}` on production `{ast.unparse(tgt.value)}`'))
            for fake, uses in self.uses.items():
                if not self.is_callback_mock(fake): yield FakeStandInCandidate(file_path=self.module.file_path, line=fake.lineno, symbol=idx.lexical_symbol(self.node_indices[fake]), fake=f'{ast.unparse(fake.func)}()', uses=tuple(dict.fromkeys(uses)))
        for node in self.local_classes.values():
            skipped = next((init for b in node.bases if (s := self.class_symbol(b)) is not None and (init := self.scope.initializer(s)) is not None), None)
            if skipped is None or _class_calls_inherited_init(node): continue
            inits = tuple((d for d in FunctionDefinition.within(node.body) if d.name == '__init__'))
            yield FakeStandInCandidate(file_path=self.module.file_path, line=node.lineno, symbol=idx.lexical_symbol(self.node_indices[node]), fake=f"class {node.name}({', '.join(map(ast.unparse, node.bases))})", uses=(FakeUse(inits[-1].lineno, f'its `__init__` skips `{skipped}.__init__`'),))

class FakeStandInProjectionFamily(RestatingSiteFamily[RestatingSiteModule]):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[FakeStandInModuleSite]: yield FakeStandInModuleSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), module_name=parsed_module.module_name, is_test=SiblingTestModules.repository_test(parsed_module))

class FakeStandInDetector(CompactMultiProjectionCandidateDetector[FakeStandInCandidate], PrimaryEvidenceLineActionKeysMixin, SourceContextFindingRecipeSynthesizer, TestContractInheritanceConcept):
    supports_focused_report_scope = True
    module_projection_families = (FakeStandInProjectionFamily, CompactModuleClassProjectionFamily)
    compact_shared_group_context_builder = staticmethod(CompactClassFamilyIndex.from_projection_groups)
    finding_spec = finding_spec_template(PatternId.TEST_FAKE_STAND_IN, 'Test fake standing in for a production object', 'A SimpleNamespace, MagicMock, or Mock is used where the code expects a production type. The test cannot reach states the production object would, and changes to the production type leave the test green on unreachable state (Corollary 4.10: passing runs cannot reveal shape).', 'AST pattern: fake constructor call passed to, used as self for, or stored on a production function, method, or object', 'a fake constructor in a test file passed to or used as a production object', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tests := tuple((m for m in modules if includes_path(m.path) and SiblingTestModules.repository_test(m)))): return []
        scope = _ProductionScope.of(modules)
        return [self._finding_for_candidate(c) for c in sorted((c for m in tests for c in _TestModuleFakeFlow(m, scope).candidates()), key=lambda i: (i.file_path, i.line, i.fake))]
    def _candidates_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> Sequence[FakeStandInCandidate]:
        all_sites = tuple((s for m in FakeStandInProjectionFamily.modules_in(projections_by_family) for s in m.sites))
        if not (test_sites := tuple((s for s in all_sites if s.is_test))): return ()
        scope, loader = _ProductionScope.from_compact_index(typing.cast(CompactClassFamilyIndex, context or CompactClassFamilyIndex.from_projection_groups(projections_by_family)), all_sites, {p.module_name: dict(p.import_aliases) for p in CompactModuleClassProjectionFamily.modules_in(projections_by_family)})
        cands: list[FakeStandInCandidate] = []
        try:
            for site in test_sites:
                tmod = loader[site.module_name]
                try: cands.extend(_TestModuleFakeFlow(tmod, scope).candidates())
                finally: tmod.release_transient_ast_caches()
        finally: loader.release_all()
        return tuple(sorted(cands, key=lambda i: (i.file_path, i.line, i.fake)))
    def _candidate_items(self, modules: ParsedModuleSet, config: DetectorConfig) -> Sequence[FakeStandInCandidate]:
        scope = _ProductionScope.of(modules)
        return tuple(sorted((c for m in modules if m.module_name not in scope.modules_by_name for c in _TestModuleFakeFlow(m, scope).candidates()), key=lambda i: (i.file_path, i.line, i.fake)))
    def _finding_for_candidate(self, c: FakeStandInCandidate) -> RefactorFinding:
        return self.build_finding(f"`{c.fake}` in `{c.symbol}` stands in for a production object: {c.uses[0].role}{(f' (+{len(c.uses) - 1} more site(s))' if len(c.uses) > 1 else '')}; build the production object instead.", (SourceLocation(c.file_path, c.line, c.symbol), *(SourceLocation(c.file_path, u.line, u.role) for u in c.uses[:5])))
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (ev := finding.primary_evidence) is None: return self.rejected_evaluation('fake stand-in finding has no primary source evidence', (NeededInput.PROOF,))
        scope = context.retained_operation_derivation(('fake_stand_in_scope',), lambda: _ProductionScope.of(ParsedModuleSet.of((context.parsed_module_for_source_path(p) for p in sorted(context.source_file_paths)))))
        if (m := context.retained_operation_derivation(('fake_stand_in_flow', ev.file_path), lambda: _TestModuleFakeFlow(context.parsed_module_for_source_path(ev.file_path), scope)).contract_inheritance_matches.get((ev.line, ev.subject_symbol))) is None:
            return self.rejected_evaluation('test stand-in does not satisfy a stateless production ABC contract; build the production object or declare a conforming subclass in source', (NeededInput.SOURCE_CHANGE,))
        tfp, tln, tname, cfp, cname = m
        if (target := next((d for d in context.source_index.target_by_id.values() if d.node_kind is AstTargetNodeKind.CLASS and d.file_path == tfp and d.line == tln and d.name == tname), None)) is None:
            return self.rejected_evaluation(f'could not index test class `{tname}` at {tfp}:{tln}', (NeededInput.PROOF,))
        op = InheritDeclaredContractOperation(target=SourceRewriteTarget(target_id=target.target_id), contract_file_path=cfp, contract_name=cname, rationale='')
        op.source_edits(context)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-inherit-declared-contract', reason=f'Inherit stateless production contract `{cname}` on `{tname}`.').with_operation(op))

__all__ = ('FakeStandInCandidate', 'FakeStandInDetector', 'FakeUse')
