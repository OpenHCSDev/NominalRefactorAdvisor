from __future__ import annotations
import ast
import builtins
import dataclasses
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_projection import EXIT_STATEMENT_NODES, SCOPE_DECLARATION_NODES, CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import FunctionDefinitionNode, ParsedModule, ParsedModuleFact, ParsedModuleSet, ParsedModuleSetFact
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.class_mro import NativeMroBase, native_root_type
from nominal_refactor_advisor.class_overlap import ClassReceiverBound
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.foreign_family import AssignmentStatement, LiteralSequence, NestedScope
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.semantic_match import name_id
from nominal_refactor_advisor.source_identity import source_path_is_package_init

_STDLIB_BASES_CHECKS: Mapping[str, Callable[[dict[str, tuple[str, ...]]], bool]] = {
    'abc.update_abstractmethods': lambda _orders: True,
    'dataclasses._add_slots': lambda _orders: True,
    'typing._generic_init_subclass': lambda orders: 'typing.Generic' not in orders and 'typing_extensions.Generic' not in orders,
    'typing.__init_subclass__': lambda orders: 'typing.Protocol' not in orders and 'typing_extensions.Protocol' not in orders,
}
BASES_ATTRIBUTES = frozenset(('__bases__', '__orig_bases__'))
_KEY_EXTRACTOR_ATTRIBUTE = '__key_extractor__'
_AUTO_REGISTER_METACLASS_SYMBOLS = frozenset(('metaclass_registry.AutoRegisterMeta', 'metaclass_registry.auto_register.AutoRegisterMeta'))
_MODULE_RETURNING_CALL_SYMBOLS = frozenset(('sys.modules.get', 'importlib.import_module'))
_NON_TYPE_STDLIB_AND_BUILTIN_INSTANCES = frozenset(('argparse.Namespace', 'types.ModuleType', 'types.SimpleNamespace', 'pathlib.Path', 'pathlib.PurePath', 'pathlib.PosixPath', 'pathlib.WindowsPath', 'dataclasses.Field', 'builtins.int', 'builtins.str', 'builtins.float', 'builtins.bool', 'builtins.bytes', 'builtins.bytearray', 'builtins.list', 'builtins.dict', 'builtins.set', 'builtins.tuple', 'builtins.frozenset'))
_ITERABLE_ANNOTATION_HEADS = frozenset(('tuple', 'list', 'set', 'frozenset', 'Sequence', 'MutableSequence', 'Iterable', 'Collection', 'AbstractSet', 'Tuple', 'List', 'Set', 'FrozenSet'))
_STATEMENT_BLOCK_ATTRS: tuple[str, ...] = ('body', 'orelse', 'finalbody')

def _class_owner_symbol(module: ParsedModule, parents: Mapping[ast.AST, ast.AST], statement: ast.AST) -> str | None:
    if not isinstance((owner := parents.get(statement)), ast.ClassDef): return None
    parts = [owner.name]
    cursor = parents.get(owner)
    while isinstance(cursor, ast.ClassDef):
        parts.append(cursor.name)
        cursor = parents.get(cursor)
    return f"{module.module_name}.{'.'.join(reversed(parts))}" if isinstance(cursor, ast.Module) else None

def _has_key_extractor_read(tree: ast.AST) -> bool:
    return any((isinstance(n, ast.Attribute) and n.attr == _KEY_EXTRACTOR_ATTRIBUTE and isinstance(n.ctx, ast.Load)) or (isinstance(n, ast.Constant) and n.value == _KEY_EXTRACTOR_ATTRIBUTE) for n in ast.walk(tree))

_ModuleKeyExtractorReads = declare_record('_ModuleKeyExtractorReads', [('has_reads', 'bool')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, module: cls(has_reads=False) if _KEY_EXTRACTOR_ATTRIBUTE not in module.source else cls(has_reads=_has_key_extractor_read(module.module)))})
_KeyExtractorAttributeReads = declare_record('_KeyExtractorAttributeReads', [('has_reads', 'bool')], _bases=(ParsedModuleSetFact,), namespace={'derive': classmethod(lambda cls, modules: cls(has_reads=any(m.fact(_ModuleKeyExtractorReads).has_reads for m in modules)))})

@dataclass(frozen=True)
class _ModuleBaseListReads(ParsedModuleFact):
    reads: tuple[tuple[ParsedModule, ast.expr, ast.AST | None], ...]
    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleBaseListReads:
        if not any(a in module.source for a in BASES_ATTRIBUTES) or not (reads := tuple(BaseListReads.found(module.module))): return cls(())
        parents = module.syntax_index.parent_index
        return cls(tuple((module, read, parents.get(read)) for read in reads))

@dataclass(frozen=True)
class BaseListReads(ParsedModuleSetFact):
    reads: tuple[tuple[ParsedModule, ast.expr, ast.AST | None], ...]
    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> BaseListReads:
        return cls(tuple(item for m in modules for item in m.fact(_ModuleBaseListReads).reads))
    @staticmethod
    def found(tree: ast.AST) -> Iterator[ast.expr]:
        for node in ast.walk(tree):
            match node:
                case ast.Attribute(attr=attr, ctx=ast.Load()) if attr in BASES_ATTRIBUTES: yield node
                case ast.Call(func=ast.Attribute(attr='get'), args=[ast.Constant(value=str() as key), *_]) if key in BASES_ATTRIBUTES: yield node
                case ast.Subscript(slice=ast.Constant(value=str() as key), ctx=ast.Load()) if key in BASES_ATTRIBUTES: yield node

@sheddable_lru_cache(maxsize=64)
def of(package: str) -> tuple[tuple[ParsedModule, ast.expr, ast.AST | None], ...]:
    located = NeedsInput.require_some(InstalledModule.source_path(package), f"`{package}` declares a class of the ancestry and has no source NRA can read: NRA needs a proof that it reads no class's bases", NeededInput.PROOF)
    root = located.parent
    files = sorted(root.rglob('*.py')) if source_path_is_package_init(located) else [located]
    found: list[tuple[ParsedModule, ast.expr, ast.AST | None]] = []
    for path in files:
        if not any(a in path.read_text() for a in BASES_ATTRIBUTES): continue
        relative = path.relative_to(root).with_suffix('').parts
        parts = relative[:-1] if relative[-1] == '__init__' else relative
        parsed = NeedsInput.require_some(InstalledModule.parsed((module_name := ('.'.join((package, *parts)) if source_path_is_package_init(located) else package))), f"{path} names a class's bases and NRA cannot read it as `{module_name}`", NeededInput.PROOF)
        if not (reads := tuple(BaseListReads.found(parsed.module))): continue
        parents = {child: parent for parent in ast.walk(parsed.module) for child in ast.iter_child_nodes(parent)}
        found.extend((parsed, read, parents.get(read)) for read in reads)
    return tuple(found)

@dataclass(frozen=True)
class GlobalTypeVariableSources(ParsedModuleFact):
    bindings: Mapping[str, tuple[ast.stmt, ...]]
    scope_bindings: Mapping[ast.AST, frozenset[str]]
    @classmethod
    def derive(cls, module: ParsedModule) -> GlobalTypeVariableSources:
        authority = LEXICAL_SCOPE_BINDING_AUTHORITY
        declarations: dict[str, list[ast.stmt]] = {}
        for statement in module.module.body:
            for name in authority.bound_names([statement]): declarations.setdefault(name, []).append(statement)
        scopes: dict[ast.AST, frozenset[str]] = {}
        for children in module.syntax_index.named_scope_children.values():
            for node in children:
                names = authority.bound_names(node.body) | authority.type_parameter_names(node)
                if isinstance(node, FunctionDefinitionNode): names |= authority.argument_names(node)
                scopes[node] = names
        return cls({k: tuple(v) for k, v in declarations.items()}, scopes)

@dataclass(frozen=True)
class _ModulePrivateNameRefs(ParsedModuleFact):
    private_names: frozenset[str]
    star_import_modules: frozenset[str]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> _ModulePrivateNameRefs:
        private_names: set[str] = set()
        star_import_modules: set[str] = set()
        for node in ast.walk(parsed_module.module):
            match node:
                case ast.ImportFrom(module=imported_mod, names=aliases):
                    for alias in aliases:
                        if alias.name.startswith('_'): private_names.add(alias.name)
                        elif alias.name == '*' and imported_mod is not None: star_import_modules.add(imported_mod)
                case ast.Attribute(attr=attr) if attr.startswith('_'): private_names.add(attr)
        return cls(private_names=frozenset(private_names), star_import_modules=frozenset(star_import_modules))

def _qualified_tail(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None

def _hasattr_attr_on(node: ast.AST, element: str) -> str | None:
    match node:
        case ast.Call(func=ast.Name(id='hasattr'), args=[ast.Name(id=arg0), ast.Constant(value=str() as attr)], keywords=[]) if arg0 == element: return attr
    return None

def _getattr_none_attr_on(node: ast.AST, element: str) -> str | None:
    match node:
        case ast.Call(func=ast.Name(id='getattr'), args=[ast.Name(id=arg0), ast.Constant(value=str() as attr), ast.Constant(value=None)], keywords=[]) if arg0 == element: return attr
    return None

def _direct_dict_attr(test: ast.expr, element: str, *, negated: bool) -> str | None:
    match test:
        case ast.Compare(left=ast.Constant(value=str() as attr), ops=[op], comparators=[ast.Attribute(value=ast.Name(id=subj), attr='__dict__')]) if subj == element and isinstance(op, ast.NotIn if negated else ast.In): return attr
    return None

def _member_attr_test(test: ast.expr, element: str, *, negated: bool) -> str | None:
    if negated:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not): return _hasattr_attr_on(test.operand, element)
        match test:
            case ast.Compare(left=left, ops=[ast.Is()], comparators=[ast.Constant(value=None)]): return _getattr_none_attr_on(left, element)
        return None
    if (found := _hasattr_attr_on(test, element)) is not None or (found := _getattr_none_attr_on(test, element)) is not None: return found
    match test:
        case ast.Compare(left=left, ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]): return _getattr_none_attr_on(left, element)
    return None

def _is_other_class_skip(test: ast.expr, element: str) -> bool:
    match test:
        case ast.Compare(left=ast.Name(id=subj), ops=[ast.Is()], comparators=[ast.Name()]) if subj == element: return True
        case ast.Compare(left=ast.Attribute(value=ast.Name(id=subj), attr='__name__'), ops=[ast.Eq()], comparators=[ast.Constant(value=str())]) if subj == element: return True
    return False

@dataclass(frozen=True)
class ClassAttributeReaders:
    snapshot: CodemodSourceSnapshot
    def reaches(self, module: ParsedModule, read: ast.expr, indexed: CompactIndexedClass) -> bool:
        match read:
            case ast.Attribute(value=receiver) | ast.Call(func=ast.Name(id='vars'), args=[receiver]): pass
            case _: return True
        if (cached := (verdicts := self.snapshot.class_overlap_verdicts)._attribute_read_scopes.get((cache_key := (module.file_path, read.lineno, read.col_offset)))) is None:
            if (non_type_instance := self.is_non_type_vars_receiver(module, read, receiver)):
                family = mro_family = helper_bound = None
            else:
                family = self.annotated_family(module, read, receiver) or self.annotated_iterable_family(module, read, receiver) or self.subclass_family(module, read, receiver) or self.guarded_subclass_family(module, read, receiver) or self.classmethod_receiver_family(module, read, receiver)
                mro_family = None if family is not None else self.mro_owner_family(module, read, receiver)
                helper_bound = None if family is not None or mro_family is not None else self.private_helper_receiver_bound(module, read, receiver)
            cached = (family, mro_family, non_type_instance, helper_bound)
            verdicts._attribute_read_scopes[cache_key] = cached
        family, mro_family, non_type_instance, helper_bound = cached
        if non_type_instance or (self.guarded_dataclass_receiver(module, read, receiver) and not self._class_may_be_dataclass(indexed)): return False
        if family is not None: return self.family_holds(family, indexed)
        if (union_families := self.annotated_union_families(module, read, receiver)): return any(self.family_holds(uf, indexed) for uf in union_families)
        if mro_family is not None: return self.mro_universe_holds(mro_family, indexed)
        if helper_bound is not None:
            return indexed.symbol in helper_bound.explicit_classes or any(self.family_holds(f, indexed) for f in helper_bound.families) or (helper_bound.dataclass_only and self._class_may_be_dataclass(indexed))
        if (named := self.named(module, receiver)) is None or verdicts.class_index.class_for(named) is None: return True
        if self.reads_its_own(read, named): return named == indexed.symbol
        try: return indexed.symbol in verdicts.linearized(named)
        except NeedsInput: return True
    def reads_its_own(self, read: ast.expr, named: str) -> bool:
        match read:
            case ast.Attribute(attr='__bases__' | '__dict__') | ast.Call(): return True
            case ast.Attribute(attr='__orig_bases__'):
                return False if (indexed := self.snapshot.class_overlap_verdicts.class_index.class_for(named)) is None else any(isinstance(b, ast.Subscript) for b in ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)).node.bases)
        return False
    def family_holds(self, family: str, indexed: CompactIndexedClass) -> bool:
        if not ((verdicts := self.snapshot.class_overlap_verdicts).ancestor(family) is not None or NativeMroBase.for_qualified_name(family) is not None or (family.startswith('builtins.') and isinstance(getattr(builtins, family.removeprefix('builtins.'), None), type))):
            return True
        try: return family in verdicts.linearized(indexed.symbol)
        except NeedsInput: return True
    def annotated_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None: return None
        annotations = [arg.annotation for arg in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs) if arg.arg == receiver.id] + [st.annotation for st in ast.walk(scope) if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == receiver.id]
        families = set()
        for annotation in annotations:
            match annotation:
                case ast.Subscript(value=ast.Name(id='type' | 'Type') | ast.Attribute(attr='type' | 'Type'), slice=held):
                    if (family := self.named(module, held)) is None or self.snapshot.class_overlap_verdicts.class_index.class_for(family) is None: return None
                    families.add(family)
                case _: return None
        return families.pop() if len(families) == 1 else None
    def _union_families(self, module: ParsedModule, expr: ast.expr, *, expect_type_wrapper: bool) -> frozenset[str] | None:
        match expr:
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                lf, rf = self._union_families(module, left, expect_type_wrapper=expect_type_wrapper), self._union_families(module, right, expect_type_wrapper=expect_type_wrapper)
                return None if lf is None or rf is None else lf | rf
            case ast.Subscript(value=base, slice=ast.Tuple(elts=elts)) if elts and _qualified_tail(base) == 'Union':
                out: set[str] = set()
                for elt in elts:
                    if (part := self._union_families(module, elt, expect_type_wrapper=expect_type_wrapper)) is None: return None
                    out.update(part)
                return frozenset(out)
        if expect_type_wrapper:
            match expr:
                case ast.Subscript(value=base, slice=held) if _qualified_tail(base) in {'type', 'Type'}:
                    return self._union_families(module, held, expect_type_wrapper=False)
            return None
        return None if (named := self.named(module, expr)) is None or self.snapshot.class_overlap_verdicts.class_index.class_for(named) is None else frozenset((named,))
    def annotated_union_families(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> tuple[str, ...]:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None: return ()
        raw_annotations: list[ast.expr | None] = [arg.annotation for arg in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs) if arg.arg == receiver.id]
        raw_annotations.extend(st.annotation for st in ast.walk(scope) if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == receiver.id)
        if not raw_annotations or any(ann is None for ann in raw_annotations): return ()
        all_families: set[str] = set()
        for ann in raw_annotations:
            if ann is None or (found := self._union_families(module, ann, expect_type_wrapper=True)) is None: return ()
            all_families.update(found)
        return tuple(sorted(all_families))
    def _is_dataclass_guard_for(self, module: ParsedModule, test: ast.expr, receiver_name: str) -> bool:
        conjuncts = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else (test,)
        return any(isinstance((arg := self._is_dataclass_call(module, c)), ast.Name) and arg.id == receiver_name for c in conjuncts)
    def _prior_exiting_dataclass_guard(self, module: ParsedModule, stmts: Sequence[ast.stmt], cursor: ast.AST, receiver_name: str) -> bool:
        if (idx := next((i for i, stmt in enumerate(stmts) if stmt is cursor), -1)) < 0: return False
        return any(isinstance(prior, ast.If) and not prior.orelse and self._stmts_always_exit(prior.body) and isinstance(prior.test, ast.UnaryOp) and isinstance(prior.test.op, ast.Not) and self._is_dataclass_guard_for(module, prior.test.operand, receiver_name) for prior in stmts[:idx])
    def guarded_dataclass_receiver(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> bool:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None: return False
        parents = module.syntax_index.parent_index
        cursor: ast.AST = read
        parent = parents.get(cursor)
        while parent is not None and parent is not scope:
            if isinstance(parent, ast.If) and cursor in parent.body and self._is_dataclass_guard_for(module, parent.test, receiver.id): return True
            for attr_name in _STATEMENT_BLOCK_ATTRS:
                if (stmts := getattr(parent, attr_name, ())) and self._prior_exiting_dataclass_guard(module, stmts, cursor, receiver.id): return True
            cursor = parent
            parent = parents.get(cursor)
        return self._prior_exiting_dataclass_guard(module, scope.body, cursor, receiver.id)
    def global_typevar_bound_family(self, module: ParsedModule, parameter: ast.expr) -> str | None:
        if not (parameter_names := ExpressionReference.decoded(parameter).name_nodes): return None
        parameter_node = parameter_names[0]
        sources = module.fact(GlobalTypeVariableSources)
        index = module.syntax_index
        parents = index.parent_index
        parent = parents.get(parameter)
        while parent is not None and parent is not index.module:
            if parameter_node.id in sources.scope_bindings.get(parent, ()): return None
            parent = parents.get(parent)
        if len((statements := sources.bindings.get(parameter_node.id, ()))) != 1 or (assignment := AssignmentStatement.decoded(statements[0])) is None or assignment.single_name != parameter_node.id or len((calls := tuple(c for v in assignment.values for c in ExpressionReference.decoded(v).calls))) != 1 or self.named(module, (call := calls[0]).func) not in ('typing.TypeVar', 'typing_extensions.TypeVar') or len(call.args) != 1 or CallKeywords.of(call.keywords).splats or len((bounds := [kw.value for kw in call.keywords if kw.arg == 'bound'])) != 1:
            return None
        bound = bounds[0]
        if (bound_literals := LiteralSequence.decoded(ast.Tuple(elts=[bound])).literals) is not None:
            try: bound = ast.copy_location(ast.parse(str(bound_literals[0].value), mode='eval').body, bound)
            except SyntaxError: return None
        if any(len(sources.bindings.get(bn.id, ())) != 1 for bn in ExpressionReference.decoded(bound).name_nodes): return None
        return None if (family := self.named(module, bound)) is None or self.snapshot.class_overlap_verdicts.class_index.class_for(family) is None else family
    def _iterable_type_family(self, module: ParsedModule, annotation: ast.expr | None) -> str | None:
        match annotation:
            case ast.Subscript(value=ast.Name(id=head) | ast.Attribute(attr=head), slice=inner) if head in _ITERABLE_ANNOTATION_HEADS:
                match inner:
                    case ast.Tuple(elts=[elem, ast.Constant(value=tail)]) if tail is Ellipsis: element = elem
                    case ast.Tuple(): return None
                    case _: element = inner
                match element:
                    case ast.Subscript(value=ast.Name(id='type' | 'Type') | ast.Attribute(attr='type' | 'Type'), slice=held):
                        return family if (family := self.named(module, held)) is not None and self.snapshot.class_overlap_verdicts.class_index.class_for(family) is not None else self.global_typevar_bound_family(module, held)
        return None
    @staticmethod
    def _declared_return_annotation(body: Sequence[ast.stmt], function_name: str) -> ast.expr | None:
        return next((st.returns for st in body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == function_name), None)
    def annotated_iterable_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None: return None
        if isinstance((walked := self._loop_iterable_for(module, read, receiver.id, scope)), ast.Call):
            class_index = self.snapshot.class_overlap_verdicts.class_index
            match walked.func:
                case ast.Attribute(value=recv_expr, attr=method_name):
                    owner_sym = self._classmethod_owner_family(module, scope, recv_expr) if isinstance(recv_expr, ast.Name) else None
                    if owner_sym is None and (named := self.named(module, recv_expr)) is not None and class_index.class_for(named) is not None: owner_sym = named
                    if owner_sym is None: return None
                    for candidate_sym in (owner_sym, *class_index.ancestor_symbols(owner_sym)):
                        if (indexed := class_index.class_for(candidate_sym)) is None: continue
                        candidate_mod = self.snapshot.parsed_module_for_source_path(indexed.file_path)
                        if (ret_ann := self._declared_return_annotation(ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget.for_symbol(indexed.file_path, indexed.qualname)).node.body, method_name)) is not None:
                            return self._iterable_type_family(candidate_mod, ret_ann)
                    return None
                case ast.Name(id=func_name): return self._iterable_type_family(module, ret_ann) if (ret_ann := self._declared_return_annotation(module.module.body, func_name)) is not None else None
            return None
        if not isinstance(walked, ast.Name) or not (annotations := ([arg.annotation for arg in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs) if arg.arg == walked.id] + [st.annotation for st in ast.walk(scope) if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == walked.id])):
            return None
        families: set[str] = set()
        for annotation in annotations:
            if (family := self._iterable_type_family(module, annotation)) is None: return None
            families.add(family)
        return families.pop() if len(families) == 1 else None
    def popped_list_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None: return None
        match self._single_assigned_local_rhs(module, scope, receiver.id):
            case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr='pop'), args=[], keywords=[]): pass
            case _: return None
        parents = module.syntax_index.parent_index
        annotations = [arg.annotation for arg in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs) if arg.arg == name] + [st.annotation for st in ast.walk(scope) if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == name and self._in_own_function_scope(scope, parents, st)]
        families: set[str] = set()
        for annotation in annotations:
            if not isinstance(annotation, ast.Subscript) or self.named(module, annotation.value) != 'builtins.list' or (family := self._iterable_type_family(module, annotation)) is None: return None
            families.add(family)
        return families.pop() if len(families) == 1 else None
    def _is_non_type_annotation(self, module: ParsedModule, annotation: ast.expr | None) -> bool:
        if annotation is None: return False
        match annotation:
            case ast.Constant(value=None): return True
            case ast.BinOp(op=ast.BitOr(), left=left, right=right): return self._is_non_type_annotation(module, left) and self._is_non_type_annotation(module, right)
            case ast.Subscript(value=ast.Name(id='Optional' | 'Union') | ast.Attribute(attr='Optional' | 'Union'), slice=inner):
                return bool((arms := (inner.elts if isinstance(inner, ast.Tuple) else (inner,)))) and all(self._is_non_type_annotation(module, arm) for arm in arms)
            case ast.Subscript(value=ast.Name(id='type' | 'Type') | ast.Attribute(attr='type' | 'Type')): return False
            case ast.Subscript(value=base): return self._is_non_type_annotation(module, base)
            case ast.Name() | ast.Attribute():
                if (named := self.named(module, annotation)) is None: return False
                if named in _NON_TYPE_STDLIB_AND_BUILTIN_INSTANCES: return True
                if (verdicts := self.snapshot.class_overlap_verdicts).class_index.class_for(named) is not None:
                    try: return 'builtins.type' not in verdicts.linearized(named)
                    except NeedsInput: return False
        return False
    def _method_parameter_annotation(self, class_node: ast.ClassDef, method_name: str, *, positional_index: int | None, kwonly_name: str | None) -> ast.expr | None:
        for stmt in class_node.body:
            if not (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == method_name): continue
            if positional_index is not None and positional_index < len((pos := (*stmt.args.posonlyargs, *stmt.args.args))): return pos[positional_index].annotation
            if kwonly_name is not None: return next((kw.annotation for kw in stmt.args.kwonlyargs if kw.arg == kwonly_name), None)
            return None
        return None
    def is_non_type_vars_receiver(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> bool:
        if not (isinstance(read, ast.Call) and isinstance(receiver, ast.Name)) or (scope := self._enclosing_function(module, read)) is None or self._is_comprehension_shadowed((parents := module.syntax_index.parent_index), receiver, scope, receiver.id):
            return False
        if self._is_module_bound_local(module, scope, parents, receiver.id): return True
        if any(isinstance(o, ast.Name) and o.id == receiver.id and isinstance(o.ctx, (ast.Store, ast.Del)) and self._in_own_function_scope(scope, parents, o) and not (isinstance(parents.get(o), ast.AnnAssign) and parents.get(o).target is o) for o in ast.walk(scope)):
            return False
        if (annotations := ([arg.annotation for arg in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs) if arg.arg == receiver.id and arg.annotation is not None] + [st.annotation for st in ast.walk(scope) if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == receiver.id and self._in_own_function_scope(scope, parents, st)])):
            return all(self._is_non_type_annotation(module, ann) for ann in annotations)
        if not isinstance((owner := parents.get(scope)), ast.ClassDef) or any(isinstance(d, ast.Name) and d.id in ('classmethod', 'staticmethod') for d in scope.decorator_list): return False
        positional_index = next((idx for idx, a in enumerate((*scope.args.posonlyargs, *scope.args.args)) if a.arg == receiver.id), None)
        kwonly_name = receiver.id if positional_index is None and any(a.arg == receiver.id for a in scope.args.kwonlyargs) else None
        if positional_index is None and kwonly_name is None: return False
        if (owner_symbol := _class_owner_symbol(module, parents, scope)) is None: return False
        verdicts = self.snapshot.class_overlap_verdicts
        if (owner_indexed := verdicts.class_index.class_for(owner_symbol)) is None or not (any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == scope.name and isinstance(n.func.value, ast.Call) and isinstance(n.func.value.func, ast.Name) and n.func.value.func.id == 'super' and self._in_own_function_scope(scope, parents, n) for n in ast.walk(scope)) or owner_indexed.is_abstract) or not (descendants := tuple(d for d in verdicts.class_index.descendant_symbols(owner_symbol) if d != owner_symbol)):
            return False
        for desc in descendants:
            try: mro = verdicts.linearized(desc)
            except NeedsInput: return False
            if not any(anc_symbol != owner_symbol and (anc_indexed := verdicts.class_index.class_for(anc_symbol)) is not None and (ann := self._method_parameter_annotation(ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=anc_indexed.file_path, qualname=anc_indexed.qualname)).node, scope.name, positional_index=positional_index, kwonly_name=kwonly_name)) is not None and self._is_non_type_annotation(self.snapshot.parsed_module_for_source_path(anc_indexed.file_path), ann) for anc_symbol in mro):
                return False
        return True
    def mro_universe_holds(self, family: str, indexed: CompactIndexedClass) -> bool: return True if (universe := self.snapshot.class_overlap_verdicts.mro_universe_for_family(family)) is None else indexed.symbol in universe
    def _class_ast_node(self, indexed: CompactIndexedClass) -> ast.ClassDef | None:
        if self.snapshot.class_overlap_verdicts.class_index.class_for(indexed.symbol) is not None:
            return ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)).node
        if (installed := InstalledModule.parsed(indexed.module_name)) is None: return None
        body: list[ast.stmt] = installed.module.body
        target: ast.ClassDef | None = None
        for part in indexed.qualname.split('.'):
            if (found := next((st for st in body if isinstance(st, ast.ClassDef) and st.name == part), None)) is None: return None
            target, body = found, found.body
        return target
    def _class_may_be_dataclass(self, indexed: CompactIndexedClass) -> bool:
        verdicts = self.snapshot.class_overlap_verdicts
        try: order = verdicts.linearized(indexed.symbol)
        except NeedsInput: return True
        for anc_sym in order:
            if (native := native_root_type(anc_sym)) is not None:
                if dataclasses.is_dataclass(native): return True
                continue
            if (anc := verdicts.ancestor(anc_sym)) is None or anc.dataclass_declaration.generates_construction or (anc_node := self._class_ast_node(anc)) is None or anc_node.decorator_list: return True
            if any(isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == '__init_subclass__' and ('dataclass' in (t := ast.unparse(st)) or '__dataclass_fields__' in t) for st in anc_node.body): return True
            for meta_ref in anc.registry_facts.metaclass_references:
                if not (meta_sym := '.'.join(meta_ref.resolved_parts)).startswith(('abc.', 'builtins.', 'metaclass_registry.')) and ((meta_cls := verdicts.ancestor(meta_sym)) is None or (meta_node := self._class_ast_node(meta_cls)) is None or 'dataclass' in (mt := ast.unparse(meta_node)) or '__dataclass_fields__' in mt):
                    return True
        return False
    def _is_module_private_function(self, module: ParsedModule, func_name: str) -> bool:
        if not func_name.startswith('_'): return False
        return not any(other.file_path != module.file_path and (func_name in other.source or 'import *' in other.source) and (func_name in (refs := other.fact(_ModulePrivateNameRefs)).private_names or module.module_name in refs.star_import_modules) for other in self.snapshot.parsed_modules)
    def private_helper_receiver_bound(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> ClassReceiverBound | None:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None or scope not in module.module.body or not self._is_module_private_function(module, scope.name): return None
        parents = module.syntax_index.parent_index
        param_names = [arg.arg for arg in (*scope.args.posonlyargs, *scope.args.args)]
        param_name: str | None = None
        is_direct_param = False
        if receiver.id in param_names and not self._is_comprehension_shadowed(parents, receiver, scope, receiver.id):
            param_name, is_direct_param = receiver.id, True
        elif isinstance((walked := self._loop_iterable_for(module, read, receiver.id, scope)), ast.Name) and walked.id in param_names: param_name = walked.id
        if param_name is None or any(self._is_write_or_delete_name(o, param_name) and self._in_own_function_scope(scope, parents, o) for o in ast.walk(scope)): return None
        param_index = param_names.index(param_name)
        call_sites: list[tuple[ast.Call, ast.FunctionDef | ast.AsyncFunctionDef | None]] = []
        extra_bounds: list[ClassReceiverBound] = []
        for node in ast.walk(module.module):
            if isinstance(node, ast.Name) and node.id == scope.name and isinstance(node.ctx, ast.Load):
                if isinstance((parent := parents.get(node)), ast.Call) and parent.func is node:
                    call_sites.append((parent, self._enclosing_function(module, parent)))
                else:
                    if (extractor_family := self._key_extractor_owner_family(module, parents, node, param_index, is_direct_param)) is None: return None
                    extra_bounds.append(ClassReceiverBound(families=frozenset((extractor_family,))))
        combined = ClassReceiverBound()
        for bound in extra_bounds: combined = combined.union(bound)
        for call, caller_scope in call_sites:
            if (arg_expr := self._call_argument_for(call, param_name, param_index)) is None or (arg_bound := self._expr_class_bound(module, arg_expr, caller_scope, depth=0, seen=frozenset())) is None: return None
            combined = combined.union(arg_bound)
        return combined
    def _is_module_bound_local(self, module: ParsedModule, scope: ast.FunctionDef | ast.AsyncFunctionDef, parents: Mapping[ast.AST, ast.AST], name: str) -> bool:
        arguments = scope.args
        if any(a.arg == name for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *(e for e in (arguments.vararg, arguments.kwarg) if e is not None))) or any(self._declares_nonlocal_or_global(n, name) for n in ast.walk(scope)) or not (stores := [n for n in ast.walk(scope) if self._is_write_or_delete_name(n, name) and self._in_own_function_scope(scope, parents, n)]):
            return False
        for store in stores:
            match parents.get(store):
                case ast.Assign(targets=[t], value=rhs) | ast.AnnAssign(target=t, value=rhs) if t is store and rhs is not None: pass
                case _: return False
            match rhs:
                case ast.Call(func=fn) if (w := self.snapshot.module_binding_proof.reference_or_builtin_witness_at(module, fn, line=rhs.lineno)) is not None and w.qualified_name in _MODULE_RETURNING_CALL_SYMBOLS: pass
                case ast.Subscript(value=val) if (w := self.snapshot.module_binding_proof.reference_or_builtin_witness_at(module, val, line=rhs.lineno)) is not None and w.qualified_name == 'sys.modules': pass
                case _: return False
        return True
    def _is_auto_register_class(self, symbol: str) -> bool:
        verdicts = self.snapshot.class_overlap_verdicts
        try: order = verdicts.linearized(symbol)
        except NeedsInput: return False
        if 'builtins.type' in order: return False
        for anc_sym in order:
            if (anc := verdicts.ancestor(anc_sym)) is not None:
                for meta_ref in anc.registry_facts.metaclass_references:
                    if (meta_sym := '.'.join(meta_ref.resolved_parts)) in _AUTO_REGISTER_METACLASS_SYMBOLS: return True
                    if verdicts.ancestor(meta_sym) is not None:
                        try:
                            if any(e in _AUTO_REGISTER_METACLASS_SYMBOLS for e in verdicts.linearized(meta_sym)): return True
                        except NeedsInput: continue
        return False
    def _key_extractor_owner_family(self, module: ParsedModule, parents: Mapping[ast.AST, ast.AST], load_node: ast.Name, param_index: int, is_direct_param: bool) -> str | None:
        if not is_direct_param or param_index != 1 or self.snapshot.module_set.fact(_KeyExtractorAttributeReads).has_reads: return None
        assigned_value: ast.AST = load_node
        if (parent := parents.get(load_node)) is None: return None
        if isinstance(parent, ast.Call) and not parent.keywords and len(parent.args) == 1 and parent.args[0] is load_node:
            if self.named(module, parent.func) != 'builtins.staticmethod': return None
            assigned_value = parent
            if (parent := parents.get(parent)) is None: return None
        match parent:
            case ast.Assign(targets=[t], value=val) | ast.AnnAssign(target=t, value=val) if val is assigned_value and name_id(t) == _KEY_EXTRACTOR_ATTRIBUTE: pass
            case _: return None
        return owner_symbol if (owner_symbol := _class_owner_symbol(module, parents, parent)) is not None and self.snapshot.class_overlap_verdicts.class_index.class_for(owner_symbol) is not None and self._is_auto_register_class(owner_symbol) else None
    @staticmethod
    def _is_write_or_delete_name(node: ast.AST, name: str) -> bool:
        return isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
    @staticmethod
    def _call_argument_for(call: ast.Call, param_name: str, param_index: int) -> ast.expr | None:
        if any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords): return None
        return next((kw.value for kw in call.keywords if kw.arg == param_name), call.args[param_index] if param_index < len(call.args) else None)
    def _is_dataclass_call(self, module: ParsedModule, expr: ast.expr) -> ast.expr | None:
        match expr:
            case ast.Call(func=fn, args=[arg], keywords=[]) if self.named(module, fn) == 'dataclasses.is_dataclass': return arg
        return None
    def _test_requires_dataclass(self, module: ParsedModule, test: ast.expr, var_name: str) -> bool:
        return any(isinstance((arg := self._is_dataclass_call(module, c)), ast.Name) and arg.id == var_name for c in (test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else (test,)))
    @staticmethod
    def _stmt_is_empty_exit(stmt: ast.stmt) -> bool:
        match stmt:
            case ast.Raise() | ast.Return(value=None | ast.Tuple(elts=[]) | ast.List(elts=[])): return True
        return False
    def _var_guarded_is_dataclass(self, module: ParsedModule, scope: ast.FunctionDef | ast.AsyncFunctionDef, var_name: str) -> bool:
        for stmt in scope.body:
            if isinstance(stmt, ast.If) and not stmt.orelse and self._stmts_always_exit(stmt.body) and all(self._stmt_is_empty_exit(s) for s in stmt.body):
                for d in (stmt.test.values if isinstance(stmt.test, ast.BoolOp) and isinstance(stmt.test.op, ast.Or) else (stmt.test,)):
                    if isinstance(d, ast.UnaryOp) and isinstance(d.op, ast.Not) and isinstance((arg := self._is_dataclass_call(module, d.operand)), ast.Name) and arg.id == var_name: return True
        return False
    def _single_assigned_local_rhs(self, module: ParsedModule, scope: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> ast.expr | None:
        parents = module.syntax_index.parent_index
        arguments = scope.args
        if any(a.arg == name for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *(e for e in (arguments.vararg, arguments.kwarg) if e is not None))) or any(self._declares_nonlocal_or_global(n, name) for n in ast.walk(scope)) or len((stores := [n for n in ast.walk(scope) if self._is_write_or_delete_name(n, name) and self._in_own_function_scope(scope, parents, n)])) != 1:
            return None
        match parents.get(stores[0]):
            case ast.Assign(targets=[target], value=value) | ast.AnnAssign(target=target, value=value) if target is stores[0] and value is not None: return value
        return None
    @staticmethod
    def _declares_nonlocal_or_global(node: ast.AST, name: str) -> bool:
        return isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names
    def _receiver_type_family(self, module: ParsedModule, expr: ast.expr, receiver: ast.Name, scope: ast.FunctionDef | ast.AsyncFunctionDef | None) -> str | None:
        if (family := self.annotated_family(module, expr, receiver)) is not None: return family
        rhs = self._single_assigned_local_rhs(module, scope, receiver.id) if scope is not None else None
        match rhs:
            case ast.Call(func=ast.Name(id=fn_name)):
                for stmt in module.module.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == fn_name:
                        match stmt.returns:
                            case ast.Subscript(value=ast.Name(id='type' | 'Type') | ast.Attribute(attr='type' | 'Type'), slice=held):
                                if (_family := self.named(module, held)) is not None and self.snapshot.class_overlap_verdicts.class_index.class_for(_family) is not None: return _family
                        return None
        return None
    def _function_return_bound(self, module: ParsedModule, func_node: ast.FunctionDef | ast.AsyncFunctionDef, depth: int, seen: frozenset[tuple[str, str]]) -> ClassReceiverBound | None:
        if (key := (module.file_path, f'{func_node.lineno}:{func_node.name}')) in seen: return ClassReceiverBound()
        next_seen = seen | {key}
        if not (returns := [n.value for n in ast.walk(func_node) if isinstance(n, ast.Return) and self._enclosing_function(module, n) is func_node]): return None
        combined = ClassReceiverBound()
        for value in returns:
            if value is None: continue
            if (part := self._expr_class_bound(module, value, func_node, depth + 1, next_seen)) is None: return None
            combined = combined.union(part)
        return combined
    def _expr_class_bound(self, module: ParsedModule, expr: ast.expr, scope: ast.FunctionDef | ast.AsyncFunctionDef | None, depth: int, seen: frozenset[tuple[str, str]]) -> ClassReceiverBound | None:
        if depth > 20: return None
        match expr:
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
                combined = ClassReceiverBound()
                for elt in elts:
                    if (part := self._expr_class_bound(module, elt, scope, depth + 1, seen)) is None: return None
                    combined = combined.union(part)
                return combined
            case ast.Starred(value=inner): return self._expr_class_bound(module, inner, scope, depth + 1, seen)
            case ast.GeneratorExp(elt=ast.Name(id=elt_name), generators=gens) | ast.ListComp(elt=ast.Name(id=elt_name), generators=gens) | ast.SetComp(elt=ast.Name(id=elt_name), generators=gens) if gens:
                return next((ClassReceiverBound(dataclass_only=True) if any(self._test_requires_dataclass(module, g, elt_name) for g in gen.ifs) else self._expr_class_bound(module, gen.iter, scope, depth + 1, seen) for gen in reversed(gens) if isinstance(gen.target, ast.Name) and gen.target.id == elt_name), None)
            case ast.Name(id=name):
                if scope is not None and self._var_guarded_is_dataclass(module, scope, name): return ClassReceiverBound(dataclass_only=True)
                if (named := self.named(module, expr)) is not None and self.snapshot.class_overlap_verdicts.class_index.class_for(named) is not None: return ClassReceiverBound(explicit_classes=frozenset((named,)))
                return self._expr_class_bound(module, rhs, scope, depth + 1, seen) if scope is not None and (rhs := self._single_local_rhs(module, scope, name)) is not None else None
            case ast.Call(func=ast.Name(id='tuple' | 'list' | 'set' | 'frozenset'), args=[inner], keywords=[]): return self._expr_class_bound(module, inner, scope, depth + 1, seen)
            case ast.Call(func=ast.Attribute(value=ast.Name(id='dict'), attr='fromkeys'), args=[inner], keywords=[]): return self._expr_class_bound(module, inner, scope, depth + 1, seen)
            case ast.Call(func=ast.Name(id=fn_name)):
                for stmt in module.module.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == fn_name: return self._function_return_bound(module, stmt, depth, seen)
                return None
            case ast.Call(func=ast.Attribute(value=ast.Name() as recv, attr=method_name)):
                if (family := self._receiver_type_family(module, expr, recv, scope)) is None: return None
                verdicts = self.snapshot.class_overlap_verdicts
                found_method = False
                combined = ClassReceiverBound()
                for member_sym in (family, *verdicts.class_index.descendant_symbols(family)):
                    if (member_cls := verdicts.class_index.class_for(member_sym)) is None: return None
                    member_node = ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=member_cls.file_path, qualname=member_cls.qualname)).node
                    member_mod = self.snapshot.parsed_module_for_source_path(member_cls.file_path)
                    for stmt in member_node.body:
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == method_name:
                            found_method = True
                            if (part := self._function_return_bound(member_mod, stmt, depth, seen)) is None: return None
                            combined = combined.union(part)
                return combined if found_method else None
        return None
    @staticmethod
    def _enclosing_function(module: ParsedModule, node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        parents = module.syntax_index.parent_index
        scope = parents.get(node)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)): scope = parents.get(scope)
        return scope
    @staticmethod
    def _in_own_function_scope(scope: ast.FunctionDef | ast.AsyncFunctionDef, parents: Mapping[ast.AST, ast.AST], node: ast.AST) -> bool:
        current = parents.get(node)
        while current is not None and current is not scope:
            if isinstance(current, NestedScope.members) or (isinstance(current, ast.comprehension) and any(b is node for b in ast.walk(current.target))): return False
            current = parents.get(current)
        return current is scope
    @staticmethod
    def _is_comprehension_shadowed(parents: Mapping[ast.AST, ast.AST], node: ast.AST, scope: ast.AST, name: str) -> bool:
        current = parents.get(node)
        while current is not None and current is not scope:
            if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(isinstance(b, ast.Name) and b.id == name for g in current.generators for b in ast.walk(g.target)): return True
            current = parents.get(current)
        return False
    def _classmethod_owner_family(self, module: ParsedModule, scope: ast.FunctionDef | ast.AsyncFunctionDef, node: ast.Name) -> str | None:
        parents = module.syntax_index.parent_index
        owner = parents.get(scope)
        positional = (*scope.args.posonlyargs, *scope.args.args)
        if not (isinstance(owner, ast.ClassDef) and (scope.name == '__init_subclass__' or any(isinstance(d, ast.Name) and d.id == 'classmethod' for d in scope.decorator_list)) and positional and positional[0].arg == node.id and not self._is_comprehension_shadowed(parents, node, scope, node.id)) or any(self._is_write_or_delete_name(o, node.id) and self._in_own_function_scope(scope, parents, o) for o in ast.walk(scope)):
            return None
        return family if (family := _class_owner_symbol(module, parents, scope)) is not None and self.snapshot.class_overlap_verdicts.class_index.class_for(family) is not None else None
    def classmethod_receiver_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        return None if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None else self._classmethod_owner_family(module, scope, receiver)
    def _single_local_rhs(self, module: ParsedModule, scope: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> ast.expr | None:
        if (rhs := self._single_assigned_local_rhs(module, scope, name)) is None: return None
        if isinstance(rhs, ast.GeneratorExp) or (isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id in ('tuple', 'frozenset') and not any(self._is_write_or_delete_name(o, rhs.func.id) for o in ast.walk(scope))):
            return rhs
        parents = module.syntax_index.parent_index
        for node in ast.walk(scope):
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load) and not self._is_comprehension_shadowed(parents, node, scope, name):
                match parents.get(node):
                    case ast.For(iter=it) | ast.comprehension(iter=it) if it is node: continue
                    case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[comp]) if comp is node: continue
                    case ast.Subscript(value=val, ctx=ast.Load()) if val is node: continue
                    case ast.Call(func=ast.Name(id='len' | 'any' | 'all' | 'iter' | 'reversed' | 'tuple' | 'frozenset' | 'list' | 'set'), args=[arg], keywords=[]) if arg is node: continue
                    case _: return None
        return rhs
    def _loop_iterable_for(self, module: ParsedModule, read: ast.expr, var_name: str, scope: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.expr | None:
        parents = module.syntax_index.parent_index
        current = parents.get(read)
        while current is not None and current is not scope:
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)): return None
            if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for gen in reversed(current.generators):
                    if isinstance(gen.target, ast.Name) and gen.target.id == var_name: return gen.iter
                    if any(isinstance(b, ast.Name) and b.id == var_name for b in ast.walk(gen.target)): return None
            current = parents.get(current)
        if current is not scope: return None
        arguments = scope.args
        if any(a.arg == var_name for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *(e for e in (arguments.vararg, arguments.kwarg) if e is not None))) or any(isinstance(n, SCOPE_DECLARATION_NODES) and var_name in n.names for n in ast.walk(scope)) or len((stores := [n for n in ast.walk(scope) if self._is_write_or_delete_name(n, var_name) and self._in_own_function_scope(scope, parents, n)])) != 1:
            return None
        match parents.get(stores[0]):
            case ast.For(target=target, iter=walked) if target is stores[0]: return walked
        return None
    def _mro_source_family(self, module: ParsedModule, expr: ast.expr, scope: ast.FunctionDef | ast.AsyncFunctionDef, depth: int=0) -> str | None:
        if depth > 4: return None
        match expr:
            case ast.Call(func=ast.Name(id='reversed' | 'tuple' | 'list' | 'set' | 'frozenset'), args=[inner], keywords=[]): return self._mro_source_family(module, inner, scope, depth + 1)
            case ast.Subscript(value=inner, slice=ast.Slice()): return self._mro_source_family(module, inner, scope, depth + 1)
            case ast.GeneratorExp(elt=ast.Name(id=en), generators=[ast.comprehension(target=ast.Name(id=tn), iter=inner)]) | ast.ListComp(elt=ast.Name(id=en), generators=[ast.comprehension(target=ast.Name(id=tn), iter=inner)]) | ast.SetComp(elt=ast.Name(id=en), generators=[ast.comprehension(target=ast.Name(id=tn), iter=inner)]) if en == tn:
                return self._mro_source_family(module, inner, scope, depth + 1)
            case ast.Name(id=local_name): return None if (rhs := self._single_local_rhs(module, scope, local_name)) is None else self._mro_source_family(module, rhs, scope, depth + 1)
            case ast.Attribute(value=cls_expr, attr='__mro__' | '__bases__'):
                if isinstance(cls_expr, ast.Name) and (ofam := self._classmethod_owner_family(module, scope, cls_expr)) is not None: return ofam
                if (family := (self.annotated_family(module, expr, cls_expr) or self.subclass_family(module, expr, cls_expr))) is not None: return family
                if (named := self.named(module, cls_expr)) is not None and self.snapshot.class_overlap_verdicts.class_index.class_for(named) is not None: return named
        return None
    def mro_owner_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        return None if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None or (walked := self._loop_iterable_for(module, read, receiver.id, scope)) is None else self._mro_source_family(module, walked, scope)
    def subclass_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None or (walked := self._loop_iterable_for(module, read, receiver.id, scope)) is None: return None
        match walked:
            case ast.Call(func=ast.Attribute(value=listed, attr='__subclasses__'), args=[], keywords=[]): pass
            case _: return None
        return ofam if isinstance(listed, ast.Name) and (ofam := self._classmethod_owner_family(module, scope, listed)) is not None else None if (family := self.named(module, listed)) is None or self.snapshot.class_overlap_verdicts.class_index.class_for(family) is None else family
    @staticmethod
    def _stmts_always_exit(body: list[ast.stmt]) -> bool:
        return any(isinstance(s, EXIT_STATEMENT_NODES) or (isinstance(s, ast.If) and s.orelse and ClassAttributeReaders._stmts_always_exit(s.body) and ClassAttributeReaders._stmts_always_exit(s.orelse)) for s in body)
    def _issubclass_guard_target(self, module: ParsedModule, test: ast.expr, receiver_name: str) -> str | None:
        match test:
            case ast.Call(func=ast.Name(id='issubclass'), args=[ast.Name(id=tested), guard_expr], keywords=[]) if tested == receiver_name: return self.named(module, guard_expr)
            case ast.BoolOp(op=ast.And(), values=values): return next((f for v in values if (f := self._issubclass_guard_target(module, v, receiver_name)) is not None), None)
        return None
    def _prior_exiting_issubclass_guard(self, module: ParsedModule, stmts: Sequence[ast.stmt], cursor: ast.AST, receiver_name: str) -> str | None:
        if cursor not in stmts: return None
        for prior in stmts[:stmts.index(cursor)]:
            match prior:
                case ast.If(test=ast.UnaryOp(op=ast.Not(), operand=inner), body=if_body, orelse=[]) if self._stmts_always_exit(if_body):
                    if (found := self._issubclass_guard_target(module, inner, receiver_name)) is not None: return found
        return None
    def guarded_subclass_family(self, module: ParsedModule, read: ast.expr, receiver: ast.expr) -> str | None:
        if not isinstance(receiver, ast.Name) or (scope := self._enclosing_function(module, read)) is None or self._is_comprehension_shadowed((parents := module.syntax_index.parent_index), read, scope, receiver.id) or any(self._is_write_or_delete_name(o, receiver.id) and self._in_own_function_scope(scope, parents, o) for o in ast.walk(scope)):
            return None
        cursor: ast.AST = read
        parent = parents.get(cursor)
        while parent is not None and parent is not scope:
            if isinstance(parent, ast.If) and cursor in parent.body and (found := self._issubclass_guard_target(module, parent.test, receiver.id)) is not None: return found
            for attr_name in _STATEMENT_BLOCK_ATTRS:
                if isinstance((stmts := getattr(parent, attr_name, None)), list) and (found := self._prior_exiting_issubclass_guard(module, stmts, cursor, receiver.id)) is not None: return found
            cursor = parent
            parent = parents.get(cursor)
        return self._prior_exiting_issubclass_guard(module, scope.body, cursor, receiver.id) if isinstance(cursor, ast.stmt) else None
    def named(self, module: ParsedModule, node: ast.expr) -> str | None:
        verdicts = self.snapshot.class_overlap_verdicts
        return (None if (local := (verdicts.ancestor(f'{module.module_name}.{node.id}') if isinstance(node, ast.Name) else None)) is None else local.symbol) if (witness := self.snapshot.module_binding_proof.reference_or_builtin_witness_at(module, node, line=node.lineno)) is None else witness.qualified_name if (indexed := verdicts.ancestor(witness.qualified_name)) is None else indexed.symbol

@dataclass(frozen=True)
class BasesReaders(ClassAttributeReaders):
    def require_unread(self, indexed: CompactIndexedClass, dropped: tuple[str, ...], installed: frozenset[str]=frozenset()) -> None:
        verdicts = self.snapshot.class_overlap_verdicts
        orders = {symbol: verdicts.linearized(symbol) for symbol in dropped}
        for module, read, parent in (*self.snapshot.module_set.fact(BaseListReads).reads, *(read for pkg in sorted(installed) for read in of(pkg))):
            if self.reaches(module, read, indexed) and not self._pydantic_v2_read_unaffected(module, indexed, orders) and not self._stdlib_read_unaffected(module, read, orders) and not self.unaffected(module, read, parent, orders):
                raise NeedsInput(f"""{module.file_path}:{read.lineno} `{ast.unparse(parent or read)}` reads bases, and dropping {', '.join(f"`{s.rpartition('.')[2]}`" for s in dropped)} from `{indexed.qualname}` could change what it sees""", NeededInput.PROOF)
    def _pydantic_v2_read_unaffected(self, module: ParsedModule, indexed: CompactIndexedClass, orders: dict[str, tuple[str, ...]]) -> bool:
        if not ((mod := module.module_name) in ('pydantic._internal._decorators', 'pydantic._internal._fields', 'pydantic.dataclasses') or mod.startswith('pydantic.v1.')): return False
        try: indexed_order = self.snapshot.class_overlap_verdicts.linearized(indexed.symbol)
        except NeedsInput: return False
        return 'pydantic.main.BaseModel' in indexed_order and 'typing.TypedDict' not in indexed_order and 'typing_extensions.TypedDict' not in indexed_order and not ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)).node.decorator_list and all(s != 'typing.Generic' and 'pydantic.main.BaseModel' not in o for s, o in orders.items())
    def _stdlib_read_unaffected(self, module: ParsedModule, read: ast.expr, orders: dict[str, tuple[str, ...]]) -> bool:
        return (scope := self._enclosing_function(module, read)) is not None and (check := _STDLIB_BASES_CHECKS.get(f'{module.module_name}.{scope.name}')) is not None and check(orders)
    def _enclosing_classmethod_owner(self, module: ParsedModule, name_node: ast.Name) -> str | None:
        parents = module.syntax_index.parent_index
        cur = parents.get(name_node)
        enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        enclosing_cls: ast.ClassDef | None = None
        while cur is not None:
            if enclosing_fn is None and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)): enclosing_fn = cur
            elif isinstance(cur, ast.ClassDef): enclosing_cls = cur; break
            cur = parents.get(cur)
        return f'{module.module_name}.{enclosing_cls.name}' if enclosing_fn is not None and enclosing_cls is not None and enclosing_fn.args.args and enclosing_fn.args.args[0].arg == name_node.id and any(isinstance(d, ast.Name) and d.id == 'classmethod' for d in enclosing_fn.decorator_list) else None
    def unaffected(self, module: ParsedModule, read: ast.expr, parent: ast.AST | None, orders: dict[str, tuple[str, ...]]) -> bool:
        match parent:
            case ast.Compare(left=tested, ops=[ast.In() | ast.NotIn()], comparators=[comparator]) if comparator is read:
                return ((named := self.named(module, tested)) is not None and named not in orders) or (isinstance(tested, ast.Name) and (ec := self._enclosing_classmethod_owner(module, tested)) is not None and {ec, *self.snapshot.class_overlap_verdicts.class_index.descendant_symbols(ec)}.isdisjoint(orders))
            case ast.comprehension(iter=iterated, target=ast.Name(id=element), ifs=tests) if iterated is read:
                if any(self.excludes(module, test, element, orders) for test in tests): return True
                parents = module.syntax_index.parent_index
                gen = parents.get(parent)
                call = parents.get(gen) if isinstance(gen, ast.GeneratorExp) else None
                return isinstance(gen, ast.GeneratorExp) and len(gen.generators) == 1 and isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'any' and call.args == [gen] and not call.keywords and self.excludes(module, gen.elt, element, orders)
            case ast.For(iter=iterated, target=ast.Name(id=element), body=body) if iterated is read:
                for idx, stmt in enumerate(body):
                    if not isinstance(stmt, ast.If) or stmt.orelse: return False
                    if len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Continue):
                        if (da := _direct_dict_attr(stmt.test, element, negated=True)) is not None: return self._no_dropped_declares_direct_member(orders, da)
                        if (ma := _member_attr_test(stmt.test, element, negated=True)) is not None: return self._no_dropped_order_declares_member(orders, ma)
                        if _is_other_class_skip(stmt.test, element): continue
                        return False
                    return self.excludes(module, stmt.test, element, orders) if idx == len(body) - 1 else False
        return False
    def _no_dropped_declares_direct_member(self, orders: dict[str, tuple[str, ...]], attr_name: str) -> bool:
        verdicts = self.snapshot.class_overlap_verdicts
        return all((indexed := verdicts.ancestor(sym)) is not None and attr_name not in indexed.direct_declared_member_names for sym in orders)
    def _no_dropped_order_declares_member(self, orders: dict[str, tuple[str, ...]], attr_name: str) -> bool:
        verdicts = self.snapshot.class_overlap_verdicts
        for order in orders.values():
            for anc in order:
                if (native := native_root_type(anc)) is not None:
                    if hasattr(native, attr_name): return False
                elif (indexed := verdicts.ancestor(anc)) is None or attr_name in indexed.direct_declared_member_names: return False
        return True
    def _orders_contain_no_dataclass(self, orders: dict[str, tuple[str, ...]]) -> bool:
        verdicts = self.snapshot.class_overlap_verdicts
        for order in orders.values():
            for anc in order:
                if (native := native_root_type(anc)) is not None:
                    if hasattr(native, '__dataclass_fields__'): return False
                elif (indexed := verdicts.ancestor(anc)) is None or (facet := indexed.dataclass_declaration).generates_construction or facet.failures: return False
        return True
    def excludes(self, module: ParsedModule, test: ast.expr, element: str, orders: dict[str, tuple[str, ...]]) -> bool:
        for conjunct in (test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else (test,)):
            match conjunct:
                case ast.Call(func=func_expr, args=[ast.Name(id=subject)], keywords=[]) if subject == element and self.named(module, func_expr) == 'dataclasses.is_dataclass':
                    if self._orders_contain_no_dataclass(orders): return True
                case ast.Call(func=ast.Name(id='issubclass'), args=[ast.Name(id=subject), owner], keywords=[]) if subject == element:
                    if (named := self.named(module, owner)) is not None and all(named not in o for o in orders.values()): return True
                case ast.Call(func=ast.Name(id='isinstance'), args=[ast.NamedExpr(value=ast.Call(func=origin, args=[ast.Name(id=subject)], keywords=[])), ast.Name(id='type')], keywords=[]) if subject == element and self.named(module, origin) == 'typing.get_origin':
                    return True
                case ast.Compare(left=ast.Attribute(value=ast.Name(id=subject), attr='__name__'), ops=[ast.Eq()], comparators=[ast.Constant(value=str(expected_name))]) | ast.Compare(left=ast.Constant(value=str(expected_name)), ops=[ast.Eq()], comparators=[ast.Attribute(value=ast.Name(id=subject), attr='__name__')]) if subject == element:
                    if all(s.rsplit('.', 1)[-1] != expected_name for s in orders): return True
                case _:
                    if ((da := _direct_dict_attr(conjunct, element, negated=False)) is not None and self._no_dropped_declares_direct_member(orders, da)) or ((ma := _member_attr_test(conjunct, element, negated=False)) is not None and self._no_dropped_order_declares_member(orders, ma)):
                        return True
        return False

__all__ = ['BASES_ATTRIBUTES', 'BaseListReads', 'BasesReaders', 'ClassAttributeReaders', 'of']
