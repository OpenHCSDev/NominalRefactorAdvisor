from __future__ import annotations
import ast
import re
import builtins
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from nominal_refactor_advisor.ast_field_decoders import iter_suite_nodes
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
from nominal_refactor_advisor.foreign_family import ast_within
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.native_compilation import NativeFunctionExecution
from nominal_refactor_advisor.product_flow import CompactFunctionDeclaration
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.product_flow_authority import (
    PLAIN_CALLABLE_SIGNATURE_AUTHORITY,
    CallableSignatureAuthority,
    CompactFunctionCallIdentity,
    ProductFlowRepository,
    SourceProductFlowRepository,
)
from nominal_refactor_advisor.semantic_match import as_ast, name_id
from nominal_refactor_advisor.product_flow_authority import CompactResolvedFunctionCall, CompactOpenFunctionCall

@dataclass(frozen=True)
class ChangedSourceSignature:
    symbol: str
    before: tuple[CompactFunctionDeclaration, ...]
    after: tuple[CompactFunctionDeclaration, ...]

    @property
    def unchanged(self) -> bool:
        return len(self.before) == len(self.after) and all((before.binding_kind is after.binding_kind and before.signature_decorator_hazard == after.signature_decorator_hazard and (before.signature.binding_interface == after.signature.binding_interface) for before, after in zip(self.before, self.after)))

    def require_unique_declarations(self) -> None:
        if len(self.before) != 1 or len(self.after) != 1:
            raise ValueError(f'Changed signature {self.symbol} needs unique declaration ownership')

@dataclass(frozen=True)
class PreservedAnnotationSignatures(CallableSignatureAuthority):
    changes: tuple[ChangedSourceSignature, ...]
    before_modules: tuple[ParsedModule, ...]
    after_modules: tuple[ParsedModule, ...]

    @cached_property
    def names(self) -> Mapping[NativeFunctionExecution, frozenset[str]]:
        names: dict[NativeFunctionExecution, frozenset[str]] = {}
        before_modules = {module.file_path: module for module in self.before_modules}
        after_modules = {module.file_path: module for module in self.after_modules}
        for change in self.changes:
            change.require_unique_declarations()
            before, = change.before
            after, = change.after
            pairs = tuple(zip(before.signature.parameters, after.signature.parameters))
            equivalent = before.binding_kind is after.binding_kind and len(before.signature.parameters) == len(after.signature.parameters) and (before.return_annotation_expression == after.return_annotation_expression) and all((old.kind is new.kind and bool(old.undefaulted_names) == bool(new.undefaulted_names) and (tuple(old.annotations_by_name.values()) == tuple(new.annotations_by_name.values())) for old, new in pairs))
            for declaration, source_modules in ((before, before_modules), (after, after_modules)):
                if (preserved := frozenset((parameter.name for parameter in declaration.call_signature.parameters if equivalent and parameter.annotations_by_name and parameter.undefaulted_names and (parameter.name in declaration.call_signature.fixed_names)))):
                    _ = source_modules[declaration.execution.compilation.file_path].native_compilation.deferred_function_annotator(declaration.execution)
                names[declaration.execution] = preserved
        return MappingProxyType(names)

    def parameter_names(self, declaration: CompactFunctionDeclaration) -> frozenset[str]:
        return PLAIN_CALLABLE_SIGNATURE_AUTHORITY.parameter_names(declaration) | self.names[declaration.execution]

@dataclass(frozen=True)
class ComposedCallBindings:
    changed_symbols: tuple[str, ...]
    obligation: str

    @property
    def sentence(self):
        return f"Changed call interfaces {', '.join(self.changed_symbols)} need native binding proof: {self.obligation}"
_PURE_BUILTIN_CALLS: frozenset[str] = frozenset({'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray', 'bytes', 'chr', 'complex', 'dict', 'divmod', 'enumerate', 'float', 'format', 'frozenset', 'hash', 'hex', 'id', 'int', 'isinstance', 'issubclass', 'iter', 'len', 'list', 'max', 'memoryview', 'min', 'next', 'object', 'oct', 'ord', 'pow', 'print', 'range', 'repr', 'reversed', 'round', 'set', 'slice', 'str', 'sum', 'tuple', 'type', 'zip'})

def _resolve_relative_import(module_name: str, imported_module: str | None, level: int) -> str:
    if level <= 0:
        return imported_module or ''
    parts = module_name.split('.')
    prefix = parts[:-level] if level < len(parts) else []
    return '.'.join((*prefix, imported_module)) if imported_module else '.'.join(prefix)

_CALL_BINDING_IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')

@dataclass(frozen=True)
class _ModuleImportAndMentionFact(ParsedModuleFact):
    imported_targets: frozenset[str]
    mentioned_names: frozenset[str]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleImportAndMentionFact:
        targets: set[str] = set()
        if 'import' in module.source:
            for st in iter_suite_nodes(module.module.body):
                match st:
                    case ast.Import():
                        targets.update((alias.name for alias in st.names))
                    case ast.ImportFrom():
                        if (base := _resolve_relative_import(module.module_name, st.module, st.level)):
                            targets.add(base)
                            targets.update((f'{base}.{alias.name}' for alias in st.names if alias.name != '*'))
        return cls(imported_targets=frozenset(targets), mentioned_names=frozenset(_CALL_BINDING_IDENT_RE.findall(module.source)))

def _imported_module_targets(tree: ast.AST, current_module: str) -> frozenset[str]:
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update((alias.name for alias in node.names))
        elif isinstance(node, ast.ImportFrom):
            if (base := _resolve_relative_import(current_module, node.module, node.level)):
                targets.add(base)
                targets.update((f'{base}.{alias.name}' for alias in node.names if alias.name != '*'))
    return frozenset(targets)

def _module_mentions_any_name(tree: ast.AST, names: frozenset[str]) -> bool:
    return bool(names) and any((isinstance(n, ast.Name) and n.id in names or (isinstance(n, ast.Attribute) and n.attr in names) for n in ast.walk(tree)))

def _scan_module_bound_calls_constants(root: ast.AST) -> tuple[set[str], dict[int, list[ast.Call]], set[object]]:
    bound: set[str] = set()
    calls_by_line: dict[int, list[ast.Call]] = {}
    constants: set[object] = set()
    for node in ast.walk(root):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                bound.add(node.name)
            case ast.Import():
                bound.update((alias.asname or alias.name.split('.', 1)[0] for alias in node.names))
            case ast.ImportFrom():
                bound.update((alias.asname or alias.name for alias in node.names))
            case ast.Call():
                calls_by_line.setdefault(node.lineno, []).append(node)
            case ast.Constant():
                constants.add(node.value)
            case ast.Name(ctx=ast.Store() | ast.Del()):
                bound.add(node.id)
    return (bound, calls_by_line, constants)

def _module_bound_names(tree: ast.AST) -> frozenset[str]:
    return frozenset(_scan_module_bound_calls_constants(tree)[0])

def _module_calls_by_line(tree: ast.AST) -> dict[int, tuple[ast.Call, ...]]:
    return {line: tuple(calls) for line, calls in _scan_module_bound_calls_constants(tree)[1].items()}

def _is_unshadowed_pure_builtin_call(node: ast.Call, bound_names: frozenset[str], changed_leaf_names: frozenset[str]) -> bool:
    if not isinstance(node.func, ast.Name):
        return False
    name = node.func.id
    if name not in _PURE_BUILTIN_CALLS or not hasattr(builtins, name) or name in bound_names or (name in changed_leaf_names):
        return False
    for arg in (*node.args, *(kw.value for kw in node.keywords)):
        if any((isinstance(n, ast.Call) or (isinstance(n, ast.Name) and n.id in changed_leaf_names) or (isinstance(n, ast.Attribute) and n.attr in changed_leaf_names) for n in ast.walk(arg))):
            return False
    return True

@dataclass(frozen=True)
class _NestedFunctionLocation:
    symbol: str
    leaf_name: str
    nested_node: ast.AST
    enclosing_symbol: str
    enclosing_node: ast.AST

@dataclass(frozen=True)
class _NestedEscapeSummary:
    enclosing_symbols: frozenset[str]
    escaped_attr_names: frozenset[str]
    escaped_target_names: frozenset[str]
    leaf_names: frozenset[str]
    unbounded_escape: bool

def _collect_nested_functions(tree: ast.AST, module_name: str) -> dict[str, _NestedFunctionLocation]:
    scope: list[str] = [module_name]
    enclosing: list[tuple[str, ast.AST]] = []
    nested: dict[str, _NestedFunctionLocation] = {}

    def scan(node: ast.AST) -> None:
        match node:
            case ast.ClassDef():
                scope.append(node.name)
                for child in ast.iter_child_nodes(node):
                    scan(child)
                scope.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                symbol = '.'.join((*scope, node.name))
                if enclosing:
                    nested[symbol] = _NestedFunctionLocation(symbol=symbol, leaf_name=node.name, nested_node=node, enclosing_symbol=enclosing[-1][0], enclosing_node=enclosing[-1][1])
                scope.append(node.name)
                enclosing.append((symbol, node))
                for child in ast.iter_child_nodes(node):
                    scan(child)
                enclosing.pop()
                scope.pop()
            case _:
                for child in ast.iter_child_nodes(node):
                    scan(child)
    scan(tree)
    return nested

def _nested_attr_target(node: ast.AST) -> tuple[str, str] | None:
    if (attr := as_ast(node, ast.Attribute)) is None:
        return None
    if (base_name := name_id(attr.value)) is not None:
        return (base_name, attr.attr)
    return None if (nested_pair := _nested_attr_target(attr.value)) is None else (f'{nested_pair[0]}.{nested_pair[1]}', attr.attr)

def _nested_is_super_call(node: ast.AST) -> bool:
    return (call := as_ast(node, ast.Call)) is not None and name_id(call.func) == 'super'

def _nested_super_call_method(call_node: ast.Call) -> str | None:
    return attr.attr if (attr := as_ast(call_node.func, ast.Attribute)) is not None and _nested_is_super_call(attr.value) else None

def _nested_direct_callee_names(node: ast.AST) -> frozenset[str] | None:
    if (bare := name_id(node)) is not None:
        return frozenset({bare})
    if (attr := as_ast(node, ast.Attribute)) is not None:
        return frozenset({attr.attr})
    if (ifexp := as_ast(node, ast.IfExp)) is not None:
        left, right = (_nested_direct_callee_names(ifexp.body), _nested_direct_callee_names(ifexp.orelse))
        return None if left is None or right is None else left | right
    return None

def _scan_nested_escapes(enclosing_node: ast.AST, leaf_name: str, nested_node: ast.AST) -> tuple[set[str], set[str], bool]:
    escaped_attrs: set[str] = set()
    escaped_targets: set[str] = set()
    unbounded = False

    def scan(node: ast.AST) -> None:
        nonlocal unbounded
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() if node is nested_node:
                return
            case ast.Call() if name_id(node.func) == leaf_name:
                for arg in (*node.args, *(kw.value for kw in node.keywords)):
                    scan(arg)
                return
            case ast.Assign() if name_id(node.value) == leaf_name and node.targets:
                pairs = [_nested_attr_target(t) for t in node.targets]
                if all((p is not None for p in pairs)):
                    for p in pairs:
                        if p is not None:
                            escaped_targets.add(p[0])
                            escaped_attrs.add(p[1])
                    return
            case ast.Name() if node.id == leaf_name:
                unbounded = True
                return
        for child in ast.iter_child_nodes(node):
            scan(child)
    scan(enclosing_node)
    return (escaped_attrs, escaped_targets, unbounded)

def _is_unrelated_super_call_on_line(module: ParsedModule, owner_symbol: str, line: int, summary: _NestedEscapeSummary, call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]]) -> bool:
    if (call_map := call_nodes_cache.get(module.file_path)) is None:
        call_map = _module_calls_by_line(module.module)
        call_nodes_cache[module.file_path] = call_map
    if not (calls_on_line := call_map.get(line)) or (owner_parts[-2] if len((owner_parts := owner_symbol.split('.'))) >= 2 else '') in summary.escaped_target_names:
        return False
    forbidden_callees = summary.leaf_names | summary.escaped_attr_names | frozenset({'__call__', 'eval', 'exec'})
    forbidden_args = summary.leaf_names | summary.escaped_attr_names
    for call_node in calls_on_line:
        if _nested_is_super_call(call_node):
            pass
        elif (super_method := _nested_super_call_method(call_node)) is not None:
            if super_method in summary.escaped_attr_names:
                return False
        elif (callee_names := _nested_direct_callee_names(call_node.func)) is None or bool(callee_names & forbidden_callees):
            return False
        if any((isinstance(n, ast.Name) and n.id in forbidden_args or (isinstance(n, ast.Attribute) and n.attr in forbidden_args) for r in (*call_node.args, *(kw.value for kw in call_node.keywords)) for n in ast.walk(r))):
            return False
    return True

@dataclass(frozen=True, slots=True)
class _CallableHeaderEntry:
    owner_class_qualname: str | None
    raw_header: str
    node: ast.FunctionDef | ast.AsyncFunctionDef

    def structural_key(self):
        return (self.owner_class_qualname, ast.dump(self.node.args), tuple((ast.dump(decorator) for decorator in self.node.decorator_list)), '' if self.node.returns is None else ast.dump(self.node.returns))

    def matches(self, other):
        return True if self.owner_class_qualname == other.owner_class_qualname and self.raw_header == other.raw_header else self.structural_key() == other.structural_key()

def _raw_callable_header(lines: tuple[str, ...], node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    start_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    if node.body:
        first_body = node.body[0]
        return ''.join(lines[start_line - 1:end_line - 1]) + lines[end_line - 1][:first_body.col_offset] if (end_line := first_body.lineno) > start_line else lines[start_line - 1][node.col_offset:first_body.col_offset]
    return ''.join(lines[start_line - 1:node.end_lineno or node.lineno])

def _is_anonymous_singledispatch_register(stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if stmt.name != '_' or not stmt.decorator_list:
        return False
    for dec in stmt.decorator_list:
        call_d = as_ast(dec, ast.Call)
        target = call_d.func if call_d is not None else dec
        if (attr_d := as_ast(target, ast.Attribute)) is not None and attr_d.attr == 'register':
            return True
    return False

def _is_top_level_non_callable_def(stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return _is_anonymous_singledispatch_register(stmt) or bool(_synthetic_dynamic_class_defs(stmt))

def _collect_callable_headers(root: ast.Module, module_name: str, lines: tuple[str, ...]) -> dict[str, list[_CallableHeaderEntry]]:
    headers: dict[str, list[_CallableHeaderEntry]] = {}
    scope: list[str] = []

    def walk_suite(stmts: list[ast.stmt], owner_cls: str | None) -> None:
        for stmt in stmts:
            match stmt:
                case ast.ClassDef():
                    qn = '.'.join((*scope, stmt.name))
                    scope.append(stmt.name)
                    walk_suite(stmt.body, qn)
                    scope.pop()
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if not scope and _is_top_level_non_callable_def(stmt):
                        continue
                    qn = '.'.join((*scope, stmt.name))
                    headers.setdefault(f'{module_name}.{qn}', []).append(_CallableHeaderEntry(owner_class_qualname=owner_cls, raw_header=_raw_callable_header(lines, stmt), node=stmt))
                    scope.append(stmt.name)
                    walk_suite(stmt.body, None)
                    scope.pop()
                case ast.If() | ast.For() | ast.AsyncFor() | ast.While():
                    walk_suite(stmt.body, owner_cls)
                    walk_suite(stmt.orelse, owner_cls)
                case ast.With() | ast.AsyncWith():
                    walk_suite(stmt.body, owner_cls)
                case ast.Try() | ast.TryStar():
                    walk_suite(stmt.body, owner_cls)
                    for h in stmt.handlers:
                        walk_suite(h.body, owner_cls)
                    walk_suite(stmt.orelse, owner_cls)
                    walk_suite(stmt.finalbody, owner_cls)
                case ast.Match():
                    for c in stmt.cases:
                        walk_suite(c.body, owner_cls)
    walk_suite(root.body, None)
    return headers

def _module_callable_headers_derive(module) -> Mapping[str, tuple[_CallableHeaderEntry, ...]]:
    return (MappingProxyType({symbol: tuple(entries) for symbol, entries in _collect_callable_headers(module.module, module.module_name, tuple(module.source.splitlines(keepends=True))).items()}))

def _is_abstractmethod_dropped(before: _CallableHeaderEntry, after: _CallableHeaderEntry) -> bool:
    if before.owner_class_qualname is None or before.owner_class_qualname != after.owner_class_qualname:
        return False
    b_decs = [ast.dump(d) for d in before.node.decorator_list]
    a_decs = [ast.dump(d) for d in after.node.decorator_list]
    abs_decs = {ast.dump(ast.Name(id='abstractmethod', ctx=ast.Load())), ast.dump(ast.Attribute(value=ast.Name(id='abc', ctx=ast.Load()), attr='abstractmethod', ctx=ast.Load()))}
    if not any((d in abs_decs for d in b_decs)) or [d for d in b_decs if d not in abs_decs] != a_decs:
        return False
    if ast.dump(before.node.args) != ast.dump(after.node.args):
        return False
    return ('' if before.node.returns is None else ast.dump(before.node.returns)) == ('' if after.node.returns is None else ast.dump(after.node.returns))

def _is_singledispatch_dropped(before: _CallableHeaderEntry, after: _CallableHeaderEntry) -> bool:
    if before.owner_class_qualname is not None or after.owner_class_qualname is not None:
        return False
    b_decs = [ast.dump(d) for d in before.node.decorator_list]
    a_decs = [ast.dump(d) for d in after.node.decorator_list]
    sd_decs = {ast.dump(ast.Name(id='singledispatch', ctx=ast.Load())), ast.dump(ast.Attribute(value=ast.Name(id='functools', ctx=ast.Load()), attr='singledispatch', ctx=ast.Load()))}
    if not any((d in sd_decs for d in b_decs)) or [d for d in b_decs if d not in sd_decs] != a_decs:
        return False
    if ast.dump(before.node.args) != ast.dump(after.node.args):
        return False
    return ('' if before.node.returns is None else ast.dump(before.node.returns)) == ('' if after.node.returns is None else ast.dump(after.node.returns))

def _is_enum_classmethod_to_instance(before: _CallableHeaderEntry, after: _CallableHeaderEntry, enum_owners: frozenset[str]) -> bool:
    if before.owner_class_qualname is None or before.owner_class_qualname != after.owner_class_qualname:
        return False
    b_decs = [ast.dump(d) for d in before.node.decorator_list]
    a_decs = [ast.dump(d) for d in after.node.decorator_list]
    cm_dump = ast.dump(ast.Name(id='classmethod', ctx=ast.Load()))
    dm_dump = ast.dump(ast.Name(id='_DualMethod', ctx=ast.Load()))
    drop_decs = {cm_dump, ast.dump(ast.Name(id='abstractmethod', ctx=ast.Load())), ast.dump(ast.Attribute(value=ast.Name(id='abc', ctx=ast.Load()), attr='abstractmethod', ctx=ast.Load()))}
    stripped_b = [d for d in b_decs if d not in drop_decs]
    replaced_b = [dm_dump if d == cm_dump else d for d in b_decs if d not in drop_decs - {cm_dump}]
    if cm_dump not in b_decs:
        return False
    if a_decs == replaced_b:
        pass
    elif a_decs == stripped_b and before.owner_class_qualname in enum_owners:
        pass
    else:
        return False
    ba, aa = (before.node.args, after.node.args)
    if not ba.args or not aa.args or ba.args[0].arg != 'cls' or (aa.args[0].arg not in ('self', 'cls')):
        return False
    if len(ba.args) != len(aa.args):
        return False
    if [ast.dump(a) for a in ba.args[1:]] != [ast.dump(a) for a in aa.args[1:]]:
        return False
    if ast.dump(ast.arguments(posonlyargs=ba.posonlyargs, args=[], vararg=ba.vararg, kwonlyargs=ba.kwonlyargs, kw_defaults=ba.kw_defaults, kwarg=ba.kwarg, defaults=ba.defaults)) != ast.dump(ast.arguments(posonlyargs=aa.posonlyargs, args=[], vararg=aa.vararg, kwonlyargs=aa.kwonlyargs, kw_defaults=aa.kw_defaults, kwarg=aa.kwarg, defaults=aa.defaults)):
        return False
    return ('' if before.node.returns is None else ast.dump(before.node.returns)) == ('' if after.node.returns is None else ast.dump(after.node.returns))

def _enum_class_qualnames(modules: tuple[ParsedModule, ...]) -> frozenset[str]:
    names: set[str] = set()
    dc_bases: dict[str, tuple[str, ...]] = {}
    for m in modules:
        mod_spec_targets: set[str] = set()
        for st in m.module.body:
            if isinstance(st, ast.AnnAssign) and (name_id(st.target) or '').endswith('_SPECS') and (st.annotation is not None):
                for sub in ast.walk(st.annotation):
                    if isinstance(sub, ast.Name):
                        mod_spec_targets.add(sub.id)
            elif (assign := as_ast(st, ast.Assign)):
                if len(assign.targets) == 1 and as_ast(assign.targets[0], ast.Tuple):
                    for sub in ast.walk(assign.value):
                        if (call_n := as_ast(sub, ast.Call)) and (callee_n := name_id(call_n.func)):
                            mod_spec_targets.add(callee_n)
        for st in m.module.body:
            if not isinstance(st, ast.ClassDef):
                continue
            if any(((name_id(b) or '').rsplit('.', 1)[-1] in ('Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ValueFamily') for b in st.bases)):
                names.add(st.name)
            elif st.name in mod_spec_targets:
                names.add(st.name)
            elif any((isinstance(b, ast.FunctionDef) and b.name in ('register_instance', 'register_kind', 'register', 'register_specs', '__call__') or (isinstance(b, ast.Assign) and len(b.targets) == 1 and (name_id(b.targets[0]) in ('register_instance', '_registered_instances', '_specs', '_registered_specs', '__registry_key__'))) or (isinstance(b, ast.AnnAssign) and ((name_id(b.target) or '').startswith('_fn_') or (name_id(b.target) or '') in ('_specs', '_registered_specs', '__registry_key__'))) for b in st.body)):
                names.add(st.name)
            if any(((name_id(d.func if isinstance(d, ast.Call) else d) or '').rsplit('.', 1)[-1] == 'dataclass' for d in st.decorator_list)):
                dc_bases[st.name] = tuple(((name_id(b) or '').rsplit('.', 1)[-1] for b in st.bases))
    changed = True
    while changed:
        changed = False
        for cname, bs in dc_bases.items():
            if cname not in names and any((b in names for b in bs)):
                names.add(cname)
                changed = True
    return frozenset(names)

_DYNAMIC_LOOKUP_CALLEE_NAMES = frozenset({'getattr', 'setattr', '__getattribute__'})

def _module_dynamic_call_scan_derive(module: ParsedModule) -> tuple[frozenset[str], bool, frozenset[str]]:
    tree = module.module
    _, calls_by_line, visitor_constants = _scan_module_bound_calls_constants(tree)
    call_funcs: set[int] = set()
    has_dyn = False
    for calls_on_line in calls_by_line.values():
        for call_node in calls_on_line:
            call_funcs.add(id(call_node.func))
            if not has_dyn:
                callee_name = next(ast_within((call_node.func,), ast.Name), None)
                if callee_name and callee_name.id in _DYNAMIC_LOOKUP_CALLEE_NAMES:
                    has_dyn = True
    non_call_attrs = frozenset((attr.attr for attr in ast_within(ast.walk(tree), ast.Attribute) if id(attr) not in call_funcs))
    str_constants = frozenset((item for item in visitor_constants if isinstance(item, str)))
    return (str_constants, has_dyn, non_call_attrs)

@dataclass(frozen=True)
class ChangedCallBindingProof:
    before: SourceProductFlowRepository
    after: SourceProductFlowRepository
    modules: tuple[ParsedModule, ...]
    before_modules: tuple[ParsedModule, ...]

    def declarations(self, repository: SourceProductFlowRepository) -> dict[str, tuple[CompactFunctionDeclaration, ...]]:
        if not self.candidate_symbols:
            return {}
        grouped: dict[str, list[CompactFunctionDeclaration]] = {}
        for projection in repository.projections_for_symbol(*sorted(self.candidate_symbols)):
            for declaration in projection.function_declarations:
                if declaration.identity.symbol in self.candidate_symbols:
                    grouped.setdefault(declaration.identity.symbol, []).append(declaration)
        return {symbol: tuple(rows) for symbol, rows in grouped.items()}

    @staticmethod
    def module_sources(modules: tuple[ParsedModule, ...]) -> dict[tuple[str, str], tuple[str, ...]]:
        grouped: dict[tuple[str, str], list[str]] = {}
        for module in modules:
            grouped.setdefault((module.file_path, module.module_name), []).append(module.source)
        return {identity: tuple(sources) for identity, sources in grouped.items()}

    @classmethod
    def unchanged_source_module_identities(cls, before_modules: tuple[ParsedModule, ...], after_modules: tuple[ParsedModule, ...]) -> frozenset[tuple[str, str]]:
        before = cls.module_sources(before_modules)
        after = cls.module_sources(after_modules)
        return frozenset((identity for identity in before.keys() & after.keys() if before[identity] == after[identity]))

    @classmethod
    def changed_header_symbols(cls, before_modules: tuple[ParsedModule, ...], after_modules: tuple[ParsedModule, ...]) -> frozenset[str]:
        unchanged = cls.unchanged_source_module_identities(before_modules, after_modules)
        before_headers: dict[str, list[_CallableHeaderEntry]] = {}
        after_headers: dict[str, list[_CallableHeaderEntry]] = {}
        unchanged_by_name: dict[str, list[ParsedModule]] = {}
        for module in before_modules:
            if (module.file_path, module.module_name) in unchanged:
                unchanged_by_name.setdefault(module.module_name, []).append(module)
                continue
            for symbol, entries in module.fact(_module_callable_headers_derive).items():
                before_headers.setdefault(symbol, []).extend(entries)
        changed_after_modules = tuple((module for module in after_modules if (module.file_path, module.module_name) not in unchanged))
        for module in changed_after_modules:
            for symbol, entries in module.fact(_module_callable_headers_derive).items():
                after_headers.setdefault(symbol, []).extend(entries)

        def _exists_in_unchanged(symbol: str) -> bool:
            parts = symbol.split('.')
            for length in range(1, len(parts) + 1):
                for module in unchanged_by_name.get('.'.join(parts[:length]), ()):
                    if symbol in module.fact(_module_callable_headers_derive):
                        return True
            return False
        enum_owners_slot: list[frozenset[str]] = []
        def _after_enum_owners() -> frozenset[str]:
            if not enum_owners_slot: enum_owners_slot.append(_enum_class_qualnames(after_modules))
            return enum_owners_slot[0]
        changed: set[str] = set()
        for symbol in before_headers.keys() | after_headers.keys():
            before_entries = before_headers.get(symbol)
            after_entries = after_headers.get(symbol)
            if False if before_entries is None or after_entries is None or len(before_entries) != len(after_entries) else all((before.matches(after) or _is_abstractmethod_dropped(before, after) or _is_singledispatch_dropped(before, after) or _is_enum_classmethod_to_instance(before, after, _after_enum_owners()) for before, after in zip(before_entries, after_entries, strict=True))):
                continue
            if before_entries is not None and after_entries is not None or _exists_in_unchanged(symbol):
                changed.add(symbol)
        return frozenset(changed)

    @classmethod
    def has_candidate_signature_changes(cls, before_modules: tuple[ParsedModule, ...], after_modules: tuple[ParsedModule, ...]) -> bool:
        return bool(cls.changed_header_symbols(before_modules, after_modules))

    @cached_property
    def candidate_symbols(self) -> frozenset[str]:
        return self.changed_header_symbols(self.before_modules, self.modules)

    @cached_property
    def parameter_changes(self) -> tuple[ChangedSourceSignature, ...]:
        before = self.declarations(self.before)
        after = self.declarations(self.after)
        return tuple((change for symbol in sorted(before.keys() & after.keys()) if not (change := ChangedSourceSignature(symbol, before[symbol], after[symbol])).unchanged or any((old.signature != new.signature for old, new in zip(change.before, change.after)))))

    @cached_property
    def changes(self) -> tuple[ChangedSourceSignature, ...]:
        return tuple((change for change in self.parameter_changes if not change.unchanged))

    @cached_property
    def changed_symbols(self) -> tuple[str, ...]:
        return tuple((change.symbol for change in self.changes))

    @cached_property
    def preserved_annotations(self) -> PreservedAnnotationSignatures:
        return PreservedAnnotationSignatures(self.parameter_changes, self.before_modules, self.modules)

    def _nested_escape_summary_by_file(self, modules: Mapping[str, ParsedModule]) -> dict[str, _NestedEscapeSummary]:
        if not (changed_decls := tuple((declaration for change in self.changes for declaration in change.after))):
            return {}
        decl_files = {decl.execution.compilation.file_path for decl in changed_decls}
        nested_by_file = {fp: _collect_nested_functions(mod.module, mod.module_name) for fp in decl_files if (mod := modules.get(fp)) is not None}
        if not any((decl.identity.symbol in nested_by_file.get(decl.execution.compilation.file_path, {}) for decl in changed_decls)):
            return {}
        summaries: dict[str, _NestedEscapeSummary] = {}
        for file_path, module in modules.items():
            fact = module.fact(_ModuleImportAndMentionFact)
            imported = fact.imported_targets
            mentioned = fact.mentioned_names
            if not (relevant := [decl for decl in changed_decls if decl.identity.module_name == module.module_name or decl.identity.module_name in imported or any((target.startswith(f'{decl.identity.module_name}.') or decl.identity.module_name.startswith(f'{target}.') for target in imported)) or (decl.identity.symbol.rsplit('.', 1)[-1] in mentioned)]):
                continue
            enclosing_symbols: set[str] = set()
            escaped_attrs: set[str] = set()
            escaped_targets: set[str] = set()
            leaf_names: set[str] = set()
            all_nested = True
            unbounded = False
            for decl in relevant:
                if (loc := nested_by_file.get(decl.execution.compilation.file_path, {}).get(decl.identity.symbol)) is None:
                    all_nested = False
                    break
                enclosing_symbols.add(loc.enclosing_symbol)
                leaf_names.add(loc.leaf_name)
                esc_attrs, esc_tgts, esc_unb = _scan_nested_escapes(loc.enclosing_node, loc.leaf_name, loc.nested_node)
                if esc_unb:
                    unbounded = True
                escaped_attrs.update(esc_attrs)
                escaped_targets.update(esc_tgts)
            if all_nested:
                summaries[file_path] = _NestedEscapeSummary(enclosing_symbols=frozenset(enclosing_symbols), escaped_attr_names=frozenset(escaped_attrs), escaped_target_names=frozenset(escaped_targets), leaf_names=frozenset(leaf_names), unbounded_escape=unbounded)
        return summaries

    @staticmethod
    def _is_unreachable_nested_call(module: ParsedModule, owner_symbol: str, line: int, summary: _NestedEscapeSummary, call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]]) -> bool:
        return False if summary.unbounded_escape else (False if not summary.escaped_attr_names else _is_unrelated_super_call_on_line(module, owner_symbol, line, summary, call_nodes_cache)) if any((owner_symbol == enc or owner_symbol.startswith(f'{enc}.') for enc in summary.enclosing_symbols)) else True if not summary.escaped_attr_names else _is_unrelated_super_call_on_line(module, owner_symbol, line, summary, call_nodes_cache)

    def _same_module_earliest_changed_line(self) -> dict[str, int]:
        if len((changed_modules := {declaration.identity.module_name for change in self.changes for declaration in change.after})) != 1:
            return {}
        only_module = next(iter(changed_modules))
        return {only_module: min(lines)} if (lines := [declaration.line for change in self.changes for declaration in change.after if declaration.identity.module_name == only_module]) else {}

    @staticmethod
    def _is_pre_declaration_module_call(module_name: str, owner_symbol: str, call_line: int, same_module_earliest_line: Mapping[str, int]) -> bool:
        return False if (earliest_line := same_module_earliest_line.get(module_name)) is None else owner_symbol == module_name and call_line < earliest_line

    def _require_non_escaping_method_fallback(self, module: ParsedModule, resolution: CompactResolvedFunctionCall | CompactOpenFunctionCall, non_escaping_method_names: frozenset[str], call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]], error: Exception) -> tuple[CompactFunctionDeclaration, ...]:
        if (resolved := resolution.resolved_call) is not None:
            if (declaration := resolved.resolved_target.declaration).binding_kind.implicit_parameter_count == 1 and declaration.identity.symbol.rsplit('.', 1)[-1] in non_escaping_method_names and resolved.call_signature.bind(resolution.call.arguments.positional, resolution.call.arguments.keywords).is_exact:
                return (declaration,)
        if non_escaping_method_names and (call_node := self._call_node_for_resolution(module, resolution, call_nodes_cache)) is not None and ((attr := next(ast_within((call_node.func,), ast.Attribute), None)) is not None) and (attr.attr in non_escaping_method_names):
            matching = tuple((decl for symbol in self.changed_symbols if symbol.rsplit('.', 1)[-1] == attr.attr and (decl := self.after.function_declarations_by_symbol.get(symbol)) is not None))
            if matching and all((decl.binding_kind.implicit_parameter_count == 1 for decl in matching)):
                try:
                    for decl in matching:
                        decl.call_signature.bind(resolution.call.arguments.positional, resolution.call.arguments.keywords).require_exact()
                except ValueError:
                    pass
                else:
                    return matching
        raise ValueError(f'{resolution.context.file_path}:{resolution.call.line}: {error}') from error

    @staticmethod
    def _call_node_for_resolution(module: ParsedModule, resolution: CompactResolvedFunctionCall | CompactOpenFunctionCall, call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]]) -> ast.Call | None:
        if (call_map := call_nodes_cache.get(module.file_path)) is None:
            call_map = _module_calls_by_line(module.module)
            call_nodes_cache[module.file_path] = call_map
        target_span = resolution.call.source_span
        return next((call_node for call_node in call_map.get(resolution.call.line, ()) if SourceByteSpan.require_node(call_node) == target_span), None)

    @staticmethod
    def _is_super_call_node(call_node: ast.Call, bound_names: frozenset[str], changed_leaf_names: frozenset[str]) -> bool:
        return False if 'super' in bound_names or 'super' in changed_leaf_names else (name := next(ast_within((call_node.func,), ast.Name), None)) is not None and name.id == 'super'

    def _resolve_super_method_declarations(self, module: ParsedModule, resolution: CompactResolvedFunctionCall | CompactOpenFunctionCall, changed_leaf_names: frozenset[str], bound_names_cache: dict[str, frozenset[str]], call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]]) -> tuple[CompactFunctionDeclaration, ...]:
        if (call_node := self._call_node_for_resolution(module, resolution, call_nodes_cache)) is None or (attr := next(ast_within((call_node.func,), ast.Attribute), None)) is None or (receiver_call := next(ast_within((attr.value,), ast.Call), None)) is None:
            return ()
        if (bound_names := bound_names_cache.get(module.file_path)) is None:
            bound_names = _module_bound_names(module.module)
            bound_names_cache[module.file_path] = bound_names
        if not self._is_super_call_node(receiver_call, bound_names, changed_leaf_names) or '.' not in (owner_symbol := resolution.context.owner_symbol):
            return ()
        enclosing_class_symbol = owner_symbol.rsplit('.', 1)[0]
        classes = self.after.class_index.classes_by_symbol
        if not (ancestors := tuple((symbol for symbol in self.after.class_index.ancestor_symbols(enclosing_class_symbol) if symbol in classes and attr.attr in classes[symbol].member_binding_names))):
            return ()
        matched: list[CompactFunctionDeclaration] = []
        for ancestor in ancestors:
            if (decl := self.after.function_declarations_by_symbol.get(f'{ancestor}.{attr.attr}')) is None or decl.binding_kind.implicit_parameter_count != 1:
                return ()
            try:
                decl.call_signature.bind(resolution.call.arguments.positional, resolution.call.arguments.keywords).require_exact()
            except ValueError:
                return ()
            matched.append(decl)
        return tuple(matched)

    def _non_escaping_changed_method_names(self, modules_by_path: Mapping[str, ParsedModule], changed_leaf_names: frozenset[str]) -> frozenset[str]:
        if not self.changed_symbols or not changed_leaf_names:
            return frozenset()
        for change in self.changes:
            if len(change.after) != 1 or change.after[0].binding_kind.implicit_parameter_count != 1:
                return frozenset()
        if any((name.startswith('__') and name.endswith('__') for name in changed_leaf_names)):
            return frozenset()
        for module in modules_by_path.values():
            consts, has_dyn_lookup, non_call_attrs = module.fact(_module_dynamic_call_scan_derive)
            if has_dyn_lookup:
                return frozenset()
            if not consts.isdisjoint(changed_leaf_names) or not non_call_attrs.isdisjoint(changed_leaf_names):
                return frozenset()
        return changed_leaf_names

    def _is_provably_unrelated_non_escaping_method_call(self, module: ParsedModule, resolution: CompactResolvedFunctionCall | CompactOpenFunctionCall, non_escaping_method_names: frozenset[str], call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]]) -> bool:
        if not non_escaping_method_names:
            return False
        if (exact := self._call_node_for_resolution(module, resolution, call_nodes_cache)) is not None:
            target_calls: tuple[ast.Call, ...] = (exact,)
        else:
            if not (calls_on_line := call_nodes_cache.get(module.file_path, {}).get(resolution.call.line)):
                return False
            target_calls = calls_on_line
        for call_node in target_calls:
            if (attr := next(ast_within((call_node.func,), ast.Attribute), None)) is not None:
                if attr.attr in non_escaping_method_names:
                    return False
                continue
            if (name := next(ast_within((call_node.func,), ast.Name), None)) is not None:
                if name.id in non_escaping_method_names:
                    return False
                continue
            return False
        return True

    @staticmethod
    def _is_provably_unrelated_builtin_call(module: ParsedModule, line: int, changed_leaf_names: frozenset[str], bound_names_cache: dict[str, frozenset[str]], call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]]) -> bool:
        tree = module.module
        if (call_map := call_nodes_cache.get(module.file_path)) is None:
            call_map = _module_calls_by_line(tree)
            call_nodes_cache[module.file_path] = call_map
        if not (calls_on_line := call_map.get(line)):
            return False
        if (bound_names := bound_names_cache.get(module.file_path)) is None:
            bound_names = _module_bound_names(tree)
            bound_names_cache[module.file_path] = bound_names
        return all((_is_unshadowed_pure_builtin_call(call_node, bound_names, changed_leaf_names) for call_node in calls_on_line))

    def require_closed(self) -> None:
        for change in self.parameter_changes:
            change.require_unique_declarations()
        modules = {module.file_path: module for module in self.modules}
        changed_modules = {_declaration.identity.module_name for _change_2 in self.changes for _declaration in (*_change_2.before, *_change_2.after)}
        changed_files = {file_path for file_path, _module in modules.items() if _module.module_name in changed_modules}
        _changed_leaf_names = frozenset((_symbol.rsplit('.', 1)[-1] for _symbol in self.changed_symbols))
        imports_by_module = {_module.module_name: _module.fact(_ModuleImportAndMentionFact).imported_targets for _module in modules.values()}
        reachable_modules = set(changed_modules)
        changed = True
        while changed:
            changed = False
            for module_name, targets in imports_by_module.items():
                if module_name not in reachable_modules and any((target in reachable_modules or any((target.startswith(f'{rm}.') or rm.startswith(f'{target}.') for rm in reachable_modules)) for target in targets)):
                    reachable_modules.add(module_name)
                    changed = True
        reachable_files = frozenset((file_path for file_path, _module in modules.items() if file_path in changed_files or _module.module_name in reachable_modules or bool(_module.fact(_ModuleImportAndMentionFact).mentioned_names & _changed_leaf_names)))
        changed_leaf_names = frozenset((symbol.rsplit('.', 1)[-1] for symbol in self.changed_symbols))
        same_module_earliest_line = self._same_module_earliest_changed_line()
        nested_summaries = self._nested_escape_summary_by_file(modules)
        non_escaping_method_names = self._non_escaping_changed_method_names(modules, changed_leaf_names)
        bound_names_cache: dict[str, frozenset[str]] = {}
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]] = {}
        bound_source_symbols: set[str] = set()
        for resolution in self.after.iter_function_call_resolutions(file_paths=reachable_files):
            context, call = (resolution.context, resolution.call)
            if self._is_pre_declaration_module_call((module := modules[context.file_path]).module_name, context.owner_symbol, call.line, same_module_earliest_line) or self._is_provably_unrelated_builtin_call(module, call.line, changed_leaf_names, bound_names_cache, call_nodes_cache) or self._is_provably_unrelated_non_escaping_method_call(module, resolution, non_escaping_method_names, call_nodes_cache) or ((nested_summary := nested_summaries.get(context.file_path)) is not None and self._is_unreachable_nested_call(module, context.owner_symbol, call.line, nested_summary, call_nodes_cache)):
                continue
            environment = self.after.native_reference_environment(module)
            try:
                declarations = resolution.target_resolution.require_signature_binding(environment, context, call)
            except (TypeError, ValueError) as error:
                super_declarations = self._resolve_super_method_declarations(module, resolution, changed_leaf_names, bound_names_cache, call_nodes_cache)
                declarations = super_declarations if super_declarations else self._require_non_escaping_method_fallback(module, resolution, non_escaping_method_names, call_nodes_cache, error)
            bound_source_symbols.update((declaration.identity.symbol for declaration in declarations))
        exempt: set[str] = set()
        for _change in self.changes:
            if len(_change.before) != len(_change.after):
                continue
            pure_rename = True
            for old_decl, new_decl in zip(_change.before, _change.after):
                if len((old_params := old_decl.call_signature.parameters)) != len((new_params := new_decl.call_signature.parameters)):
                    pure_rename = False
                    break
                if any((op.kind != np.kind or type(op) is not type(np) for op, np in zip(old_params, new_params))):
                    pure_rename = False
                    break
            if not pure_rename:
                continue
            module_paths = {m.module_name: m.file_path for m in self.modules}
            if not (file_paths := {module_paths[decl.identity.module_name] for decl in _change.after if decl.identity.module_name in module_paths}):
                continue
            if all(((summary := nested_summaries.get(fp)) is not None and (not summary.unbounded_escape) and bool(summary.escaped_attr_names) for fp in file_paths)):
                exempt.add(_change.symbol)
        if (missing := (frozenset(self.changed_symbols) - bound_source_symbols - (attribute_escaped_pure_renames := frozenset(exempt)))):
            raise ValueError('Native invocation coverage remains open for ' + ', '.join(sorted(missing)))
        if (family_changes := tuple((change for change in self.parameter_changes if change.symbol not in attribute_escaped_pure_renames and change.symbol.rsplit('.', 1)[-1] not in non_escaping_method_names))):
            self.require_call_family(self.before, {change.symbol: change.before for change in family_changes})
            self.require_call_family(self.after, {change.symbol: change.after for change in family_changes})

    def require_call_family(self, repository: ProductFlowRepository, declarations: Mapping[str, tuple[CompactFunctionDeclaration, ...]]) -> None:
        parameters = {symbol: frozenset((parameter.name for declaration in members for parameter in declaration.call_signature.parameters)) for symbol, members in declarations.items()}
        calls = frozenset((CompactFunctionCallIdentity.from_resolution(resolved) for resolution in repository.function_call_resolutions if (resolved := resolution.resolved_call) is not None))
        if not repository.callable_component_authority_proof(parameters, calls, signature_authority=self.preserved_annotations).is_closed:
            raise ValueError('Complete callable namespace, reader and call-family coverage remains open')

    def report(self) -> CodemodOperationPreflightReport | None:
        if not self.changes:
            return None
        try:
            self.require_closed()
        except (TypeError, ValueError) as error:
            return CodemodOperationPreflightReport(operation=type((detail := ComposedCallBindings(self.changed_symbols, str(error)))).__name__, status=CodemodPreflightStatus.FAILED, message=detail.sentence, detail=detail, needs=(NeededInput.PROOF,))
        return None
