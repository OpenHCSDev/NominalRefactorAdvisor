from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family
from nominal_refactor_advisor.ast_tools import collected_family
import ast
import builtins
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, cast
from metaclass_registry import AutoRegisterMeta
from metaclass_registry.mro_dispatch import MroDispatch, handles
from nominal_refactor_advisor.annotation_semantics import NominalAnnotationSourceAuthority, TypeWrapper
from nominal_refactor_advisor.ast_field_decoders import TYPE_PARAMETERS, declared_annotations, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import AstNameFamily, ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import ABSTRACT_METHOD_DECORATOR, CLASS_METHOD_DECORATOR, OVERLOAD_DECORATOR, PROPERTY_DECORATORS, STATIC_METHOD_DECORATOR, ModuleNominalBindingAuthority, ModuleNominalBindingSnapshot, module_import_aliases
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority, _synthetic_dynamic_class_defs
from nominal_refactor_advisor.foreign_family import ConditionalBlock, FunctionDefinition, ast_within
from nominal_refactor_advisor.hidden_imports import top_level_imported_modules
from nominal_refactor_advisor.observation_families import TypeArgumentResolver
from nominal_refactor_advisor.observation_shapes import LinenoSymbolObservationMixin, RestatingSite
from nominal_refactor_advisor.probe_owner import ProbeOwner, ProbeOwnerResolver, UnresolvedProbeOwner
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.semantic_match import iter_ast_nodes, name_id
from nominal_refactor_advisor.descriptor_algebra import DualMethod as _DualMethod

_name_id_or_none = name_id

def statements_of(scope: ast.AST) -> list[ast.stmt]:
    return scope.body if isinstance(scope, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else []

@dataclass(frozen=True)
class ScopedDefinition:
    qualname: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    owner: ast.AST

def walk_scopes(parsed_module: ParsedModule) -> Iterator[tuple[str, ast.AST]]:
    children = parsed_module.syntax_index.named_scope_children
    stack: list[tuple[str, ast.AST]] = [('', parsed_module.module)]
    while stack:
        prefix, scope = stack.pop()
        yield (prefix, scope)
        stack.extend((f'{prefix}{nested.name}.', nested) for nested in children[scope])

def scoped_definitions(parsed_module: ParsedModule) -> Iterator[ScopedDefinition]:
    children = parsed_module.syntax_index.named_scope_children
    for prefix, scope in walk_scopes(parsed_module):
        for nested in ast_within(children[scope], FunctionDefinition): yield ScopedDefinition(f'{prefix}{nested.name}', cast(ast.FunctionDef | ast.AsyncFunctionDef, nested), scope)
    for stmt in parsed_module.module.body:
        for syn in _synthetic_dynamic_class_defs(stmt):
            for member in ast_within(syn.body, FunctionDefinition):
                yield ScopedDefinition(f'{syn.name}.{member.name}', cast(ast.FunctionDef | ast.AsyncFunctionDef, member), syn)

def scoped_classes(parsed_module: ParsedModule) -> Iterator[tuple[str, ast.ClassDef]]:
    children = parsed_module.syntax_index.named_scope_children
    for prefix, scope in walk_scopes(parsed_module):
        for nested in children[scope]:
            if isinstance(nested, ast.ClassDef): yield (f'{prefix}{nested.name}', nested)

def bound_classes(parsed_module: ParsedModule) -> Iterator[tuple[str, ast.ClassDef, ModuleNominalBindingSnapshot]]:
    classes = tuple(scoped_classes(parsed_module))
    snapshots = ModuleNominalBindingAuthority(parsed_module).snapshots_before(node.lineno for _, node in classes)
    for qualname, node in classes: yield (qualname, node, snapshots[node.lineno])

def statements_after_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    return body[1:] if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str) else body

def effective_method_statements(body: list[ast.stmt], parameters: frozenset[str]) -> list[ast.stmt]:
    return [s for s in statements_after_docstring(body) if not (isinstance(s, ast.Delete) and s.targets and all((n := name_id(t)) is not None and n in parameters for t in s.targets))]

def _is_ellipsis_or_not_implemented(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Expr(value=ast.Constant(value=builtins.Ellipsis)): return True
        case ast.Raise(exc=ast.Name(id='NotImplementedError') | ast.Call(func=ast.Name(id='NotImplementedError'))): return True
    return False

def declares_abstract_stub(node: ast.FunctionDef | ast.AsyncFunctionDef, bindings: ModuleNominalBindingSnapshot) -> bool:
    return bindings.decorated_by(node, (ABSTRACT_METHOD_DECORATOR, OVERLOAD_DECORATOR)) or (len((stmts := statements_after_docstring(node.body))) == 1 and _is_ellipsis_or_not_implemented(stmts[0]))

def takes_only_receiver(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return len([*(a := node.args).posonlyargs, *a.args]) == 1 and not variadic_parameters(a) and not a.kwonlyargs

def declares_abstract(node: ast.FunctionDef | ast.AsyncFunctionDef, bindings: ModuleNominalBindingSnapshot) -> bool:
    if bindings.decorated_by(node, (ABSTRACT_METHOD_DECORATOR,)): return True
    match statements_after_docstring(node.body):
        case [] | [ast.Pass()]: return True
        case [only]: return _is_ellipsis_or_not_implemented(only)
    return False

def is_frozen_record(node: ast.ClassDef, bindings: ModuleNominalBindingSnapshot) -> bool:
    def resolves_to(ref: ast.expr, qn: str) -> bool:
        return (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(ref)).attribute_chain) is not None and bindings.reference_for(parts).has_bound_name(qn)
    return any(resolves_to(b, 'typing.NamedTuple') for b in node.bases) or any(isinstance(d, ast.Call) and resolves_to(d.func, 'dataclasses.dataclass') and any(kw.arg == 'frozen' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords) for d in node.decorator_list)

def function_nodes(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    for stmt in node.body: yield from scope_nodes(stmt)

def scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        yield current
        if isinstance(current, (*FunctionDefinition.__args__, ast.ClassDef, ast.Lambda)): continue
        if (children := tuple(ast.iter_child_nodes(current))): stack.extend(reversed(children))

@dataclass(frozen=True)
class ConstantAnswer:
    member: str
    value: str
    lineno: int
    numeric: bool = False
    interval_tag: str = ''

    @classmethod
    def interval(cls, member: str, expr: ast.expr, lineno: int, tag: str) -> ConstantAnswer:
        return cls(member, ast.unparse(expr), lineno, numeric=True, interval_tag=tag)

class _ScalarValueProbe(MroDispatch):
    def __init__(self) -> None:
        self.is_scalar = False
        self.is_symbolic = False
        self.is_numeric = False
        self.is_false = False
        self.num_value = 0.0
        self.raw_number: int | float = 0
        self.int_values: tuple[int, ...] = ()

    @handles(bool)
    def on_bool(self, value: bool) -> object:
        self.is_scalar = True
        self.is_symbolic = True
        self.is_false = not value
        return self.DISCARD

    @handles(str)
    def on_str(self, _value: str) -> object:
        self.is_scalar = True
        self.is_symbolic = True
        return self.DISCARD

    @handles(int)
    def on_int(self, value: int) -> object:
        self.is_scalar = True
        self.is_numeric = True
        self.num_value = float(value)
        self.raw_number = value
        self.int_values = (value,)
        return self.DISCARD

    @handles(float)
    def on_float(self, value: float) -> object:
        if value == value:
            self.is_scalar = True
            self.is_numeric = True
            self.num_value = value
            self.raw_number = value
        return self.DISCARD

class _UnarySignProbe(MroDispatch):
    def __init__(self) -> None:
        self.sign = 0
        self.is_not = False

    @handles(ast.UAdd)
    def on_uadd(self, _op: ast.UAdd) -> object:
        self.sign = 1
        return self.DISCARD

    @handles(ast.USub)
    def on_usub(self, _op: ast.USub) -> object:
        self.sign = -1
        return self.DISCARD

    @handles(ast.Not)
    def on_not(self, _op: ast.Not) -> object:
        self.is_not = True
        return self.DISCARD

class _ConstExprProbe(MroDispatch):
    def __init__(self) -> None:
        self.is_scalar = False
        self.is_symbolic = False
        self.is_numeric = False
        self.is_false = False
        self.num_value = 0.0
        self.repr_text = ''
        self.int_values: tuple[int, ...] = ()

    @classmethod
    def of(cls, expr: ast.AST) -> _ConstExprProbe:
        probe = cls()
        probe.dispatch_sync(expr)
        return probe

    @property
    def is_zero_number(self) -> bool:
        return self.is_numeric and self.num_value == 0.0

    @property
    def is_positive_number(self) -> bool:
        return self.is_numeric and self.num_value > 0.0

    @property
    def is_negative_number(self) -> bool:
        return self.is_numeric and self.num_value < 0.0

    @property
    def is_nonneg_number(self) -> bool:
        return self.is_numeric and self.num_value >= 0.0

    @property
    def signed_direction(self) -> int:
        if not self.is_numeric or self.num_value == 0.0:
            return 0
        return 1 if self.num_value > 0.0 else -1

    @handles(ast.Constant)
    def on_constant(self, node: ast.Constant) -> object:
        sv = _ScalarValueProbe()
        sv.dispatch_sync(node.value)
        if sv.is_scalar:
            self.is_scalar = True
            self.is_symbolic = sv.is_symbolic
            self.is_numeric = sv.is_numeric
            self.is_false = sv.is_false
            self.num_value = sv.num_value
            self.repr_text = repr(node.value)
            self.int_values = sv.int_values
        return self.DISCARD

    @handles(ast.UnaryOp)
    def on_unary(self, node: ast.UnaryOp) -> object:
        sp = _UnarySignProbe()
        sp.dispatch_sync(node.op)
        if sp.sign != 0:
            inner = _ConstExprProbe.of(node.operand)
            if inner.is_numeric:
                self.is_scalar = True
                self.is_numeric = True
                self.num_value = sp.sign * inner.num_value
                if inner.int_values:
                    val = sp.sign * inner.int_values[0]
                    self.int_values = (val,)
                    self.repr_text = repr(val)
                else:
                    self.repr_text = repr(self.num_value)
        return self.DISCARD

def int_equality_constants(expr: ast.expr) -> tuple[int, ...]:
    return _ConstExprProbe.of(expr).int_values

class _ReceiverChainProbe(MroDispatch):
    def __init__(self, receiver: str) -> None:
        self.receiver = receiver
        self.matches = False

    @handles(ast.Attribute)
    def on_attr(self, node: ast.Attribute) -> object:
        self.dispatch_sync(node.value)
        return self.DISCARD

    @handles(ast.Name)
    def on_name(self, node: ast.Name) -> object:
        self.matches = bool(self.receiver) and node.id == self.receiver
        return self.DISCARD

class _BinOpKindProbe(MroDispatch):
    def __init__(self) -> None:
        self.is_add = False
        self.is_sub = False
        self.is_add_or_mult = False
        self.is_pow = False

    @handles(ast.Add)
    def on_add(self, _op: ast.Add) -> object:
        self.is_add = True
        self.is_add_or_mult = True
        return self.DISCARD

    @handles(ast.Mult)
    def on_mult(self, _op: ast.Mult) -> object:
        self.is_add_or_mult = True
        return self.DISCARD

    @handles(ast.Sub)
    def on_sub(self, _op: ast.Sub) -> object:
        self.is_sub = True
        return self.DISCARD

    @handles(ast.Pow)
    def on_pow(self, _op: ast.Pow) -> object:
        self.is_pow = True
        return self.DISCARD

def _positional_builtin_call(node: ast.Call) -> tuple[str, tuple[ast.expr, ...]]:
    return ('', ()) if node.keywords else (ExpressionReference.decoded(node.func).identifier or '', tuple(node.args))

_CLAMP_INTERVAL_SPECS: dict[str, tuple[str, int]] = {'max': ('>0', 1), 'min': ('<0', -1)}

class _NonNegTermProbe(MroDispatch):
    def __init__(self, receiver: str) -> None:
        self.receiver = receiver
        self.ok = False

    @classmethod
    def check(cls, expr: ast.expr, receiver: str) -> bool:
        if _ConstExprProbe.of(expr).is_nonneg_number:
            return True
        probe = cls(receiver)
        probe.dispatch_sync(expr)
        return probe.ok

    @handles(ast.Attribute)
    def on_attr(self, node: ast.Attribute) -> object:
        rc = _ReceiverChainProbe(self.receiver)
        rc.dispatch_sync(node)
        self.ok = rc.matches
        return self.DISCARD

    @handles(ast.Call)
    def on_call(self, node: ast.Call) -> object:
        fn, args = _positional_builtin_call(node)
        if fn in ('abs', 'len'):
            self.ok = len(args) == 1
        elif fn == 'max' and len(args) >= 2:
            self.ok = any(_ConstExprProbe.of(a).is_nonneg_number for a in args)
        return self.DISCARD

    @handles(ast.BinOp)
    def on_binop(self, node: ast.BinOp) -> object:
        bk = _BinOpKindProbe()
        bk.dispatch_sync(node.op)
        if bk.is_add_or_mult:
            self.ok = _NonNegTermProbe.check(node.left, self.receiver) and _NonNegTermProbe.check(node.right, self.receiver)
        elif bk.is_pow:
            ints = _ConstExprProbe.of(node.right).int_values
            self.ok = bool(ints) and ints[0] > 0 and ints[0] % 2 == 0
        return self.DISCARD

def _literal_constant_answers(member: str, expr: ast.expr, lineno: int) -> tuple[ConstantAnswer, ...]:
    ce = _ConstExprProbe.of(expr)
    return (ConstantAnswer(member, ce.repr_text, lineno, numeric=ce.is_numeric),) if ce.is_scalar else ()

class _FieldDefaultProbe(MroDispatch):
    def __init__(self, member: str, lineno: int) -> None:
        self.member = member
        self.lineno = lineno
        self.answers: tuple[ConstantAnswer, ...] = ()

    @handles(ast.Call)
    def on_call(self, node: ast.Call) -> object:
        if not node.args and ExpressionReference.decoded(node.func).terminal_name == 'field':
            has_init_false = any(kw.arg == 'init' and _ConstExprProbe.of(kw.value).is_false for kw in node.keywords if kw.arg)
            if has_init_false:
                for kw in node.keywords:
                    if kw.arg == 'default':
                        self.answers = _literal_constant_answers(self.member, kw.value, self.lineno)
        return self.DISCARD

class _IntervalReturnProbe(MroDispatch):
    def __init__(self, member: str, lineno: int, receiver: str) -> None:
        self.member = member
        self.lineno = lineno
        self.receiver = receiver
        self.answers: tuple[ConstantAnswer, ...] = ()

    @classmethod
    def resolve(cls, member: str, expr: ast.expr, lineno: int, receiver: str) -> tuple[ConstantAnswer, ...]:
        if (lits := _literal_constant_answers(member, expr, lineno)):
            return lits
        probe = cls(member, lineno, receiver)
        probe.dispatch_sync(expr)
        return probe.answers

    def _binop_interval_tag(self, bk: _BinOpKindProbe, node: ast.BinOp) -> str:
        lc, rc = _ConstExprProbe.of(node.left), _ConstExprProbe.of(node.right)
        if bk.is_add:
            pos_right = rc.is_positive_number and _NonNegTermProbe.check(node.left, self.receiver)
            pos_left = lc.is_positive_number and _NonNegTermProbe.check(node.right, self.receiver)
            return '>0' if pos_right or pos_left else ''
        if bk.is_sub:
            return '<0' if lc.is_zero_number and rc.is_positive_number else ''
        return ''

    @handles(ast.BinOp)
    def on_binop(self, node: ast.BinOp) -> object:
        bk = _BinOpKindProbe()
        bk.dispatch_sync(node.op)
        if (tag := self._binop_interval_tag(bk, node)):
            self.answers = (ConstantAnswer.interval(self.member, node, self.lineno, tag),)
        return self.DISCARD

    @handles(ast.Call)
    def on_call(self, node: ast.Call) -> object:
        fn, args = _positional_builtin_call(node)
        if len(args) >= 2 and (spec := _CLAMP_INTERVAL_SPECS.get(fn)):
            tag, direction = spec
            if any(_ConstExprProbe.of(a).signed_direction == direction for a in args):
                self.answers = (ConstantAnswer.interval(self.member, node, self.lineno, tag),)
        return self.DISCARD

    @handles(ast.UnaryOp)
    def on_unary(self, node: ast.UnaryOp) -> object:
        sp = _UnarySignProbe()
        sp.dispatch_sync(node.op)
        if sp.sign == -1:
            inner = _IntervalReturnProbe.resolve(self.member, node.operand, self.lineno, self.receiver)
            if any(a.interval_tag == '>0' for a in inner):
                self.answers = (ConstantAnswer.interval(self.member, node, self.lineno, '<0'),)
        return self.DISCARD
@dataclass(frozen=True)
class FoldDeclaration:
    member: str
    called_parameter: str
    lineno: int
@dataclass
class ChurchFamilySummary:
    behaviors: set[tuple[str, str]] = field(default_factory=set)
    callback_invocations: int = 0
    parametric_returns: set[str] = field(default_factory=set)
    def is_church_encoded(self): return self.callback_invocations > 0 and len(self.behaviors) >= 2 or len(self.parametric_returns) >= 2

@dataclass(frozen=True, kw_only=True)
class ChurchDispatchRole(ABC, metaclass=AutoRegisterMeta):
    __registry_key__ = 'tag'
    tag: str
    _fn_describe: object = None
    _fn_record_in: object = None
    @_DualMethod
    def describe(cls, class_name: str, parameter: str) -> str:
        if isinstance(cls, ChurchDispatchRole) and cls._fn_describe is not None: return cls._fn_describe(class_name, parameter)
        raise NotImplementedError
    @_DualMethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None:
        if isinstance(cls, ChurchDispatchRole) and cls._fn_record_in is not None: return cls._fn_record_in(cls, summary, parameter)
        raise NotImplementedError
    def __call__(self): return self
    register_instance = classmethod(lambda cls, m: (ChurchDispatchRole.__registry__.__setitem__(m.tag, m), m)[1])

NoOpChurchRole = ChurchDispatchRole.register_instance(ChurchDispatchRole(tag='noop', _fn_describe=lambda cn, p: f'{cn} is a no-op', _fn_record_in=lambda cls, s, p: (s.behaviors.add((cls.tag, '')), None)[1]))
def _callparamchurchrole_record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None: summary.behaviors.add((cls.tag, parameter)); summary.callback_invocations += 1
CallParamChurchRole = ChurchDispatchRole.register_instance(ChurchDispatchRole(tag='call_param', _fn_describe=lambda class_name, parameter: f'{class_name} calls `{parameter}`', _fn_record_in=_callparamchurchrole_record_in))
class ReturnParamChurchRole(ChurchDispatchRole):
    @classmethod
    def describe(cls, cn, p): return f'{cn} returns `{p}`'

class ParametricReturnChurchRole(ReturnParamChurchRole):
    tag = 'parametric_return'
    @classmethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None: summary.behaviors.add((cls.tag, parameter)); summary.parametric_returns.add(parameter)

class TypedReturnChurchRole(ReturnParamChurchRole):
    tag = 'typed_return'
    @classmethod
    def record_in(cls, s, p): return (s.behaviors.add((cls.tag, p)), None)[1]
@dataclass(frozen=True)
class ChurchDispatchDeclaration:
    member: str
    role: Any
    parameter: str
    lineno: int
_PARAMETRIC_QUALIFIED_ANNOTATIONS = frozenset({'typing.Any', 'typing_extensions.Any', 'builtins.object', 'typing.Callable', 'collections.abc.Callable'})

def spells_none(node: ast.AST) -> bool: return isinstance(node, ast.Constant) and node.value is None

def _receiver_attr(node: ast.AST, receiver: str) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) and name_id(node.value) == receiver else None

def _module_type_var_names(parsed_module: ParsedModule) -> frozenset[str]:
    return frozenset(n for s in parsed_module.module.body if isinstance(s, ast.Assign) and len(s.targets) == 1 and (n := name_id(s.targets[0])) is not None and isinstance(s.value, ast.Call) and ExpressionReference.decoded(s.value.func).terminal_name in ('TypeVar', 'ParamSpec'))

def _is_parametric_parameter(parameter: ast.arg, bindings: ModuleNominalBindingSnapshot, type_vars: frozenset[str]) -> bool:
    if not (annotations := declared_annotations(parameter)): return True
    if (parsed := NominalAnnotationSourceAuthority.expression_or_none(annotations[0])) is None: return False
    base = parsed.value if isinstance(parsed, ast.Subscript) else parsed
    if (n := name_id(base)) is not None and n in type_vars: return True
    if (parts := ExpressionReference.decoded(base).attribute_chain) is None: return False
    ref = bindings.reference_for(parts)
    return any(ref.has_bound_name(q) for q in _PARAMETRIC_QUALIFIED_ANNOTATIONS)

def _classify_church_dispatch(name: str, statement: ast.FunctionDef | ast.AsyncFunctionDef, effective: list[ast.stmt], parameter_args: Mapping[str, ast.arg], allowed_call_args: frozenset[str], bindings: ModuleNominalBindingSnapshot, type_vars: frozenset[str], receiver: str='') -> ChurchDispatchDeclaration | None:
    if (name.startswith('__') and name.endswith('__')) or not parameter_args: return None
    if not effective: return ChurchDispatchDeclaration(name, NoOpChurchRole, '', statement.lineno)
    if len(effective) != 1: return None
    if isinstance((stmt := effective[0]), ast.Pass): return ChurchDispatchDeclaration(name, NoOpChurchRole, '', statement.lineno)
    def _param_call_name(expr: ast.expr) -> str | None:
        return c if isinstance(expr, ast.Call) and (c := name_id(expr.func)) is not None and c in parameter_args and all((a := name_id(arg)) is not None and a in allowed_call_args for arg in (*expr.args, *(kw.value for kw in expr.keywords))) else None
    if isinstance(stmt, ast.Expr): return ChurchDispatchDeclaration(name, CallParamChurchRole, c, statement.lineno) if (c := _param_call_name(stmt.value)) is not None else None
    if not isinstance(stmt, ast.Return): return None
    if stmt.value is None or spells_none(stmt.value): return ChurchDispatchDeclaration(name, NoOpChurchRole, '', statement.lineno)
    if isinstance((value := stmt.value), ast.Tuple) and value.elts:
        if all(spells_none(e) for e in value.elts): return ChurchDispatchDeclaration(name, NoOpChurchRole, '', statement.lineno)
        called_params: list[str] = []
        for elt in value.elts:
            if (c := _param_call_name(elt)) is not None: called_params.append(c)
            elif not (spells_none(elt) or ((en := name_id(elt)) is not None and en in allowed_call_args) or (receiver and _receiver_attr(elt, receiver) is not None)):
                called_params.clear(); break
        if len(called_params) == 1: return ChurchDispatchDeclaration(name, CallParamChurchRole, called_params[0], statement.lineno)
    if (sel := name_id(value)) is not None and sel in parameter_args:
        return ChurchDispatchDeclaration(name, ParametricReturnChurchRole if _is_parametric_parameter(parameter_args[sel], bindings, type_vars) else TypedReturnChurchRole, sel, statement.lineno)
    return ChurchDispatchDeclaration(name, CallParamChurchRole, c, statement.lineno) if (c := _param_call_name(value)) is not None else None

def absence_tuple_arities(node: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[int]:
    arities: set[int] = set()
    for child in function_nodes(node):
        match child:
            case ast.Return(value=ast.Tuple(elts=elts)) if len(elts) <= 1 and not any(isinstance(e, ast.Starred) for e in elts): arities.add(len(elts))
            case ast.Return(): return frozenset()
    return frozenset(arities)

@dataclass(frozen=True)
class TupleArity:
    member: str
    arities: frozenset[int]
    lineno: int

@dataclass
class ClassBodyReading:
    bindings: ModuleNominalBindingSnapshot
    answers: list[ConstantAnswer]
    computed: set[str]
    declared: set[str]
    folds: list[FoldDeclaration]
    arities: list[TupleArity]
    church_dispatches: list[ChurchDispatchDeclaration]
    type_vars: frozenset[str] = frozenset()
    @classmethod
    def of(cls, node: ast.ClassDef, bindings: ModuleNominalBindingSnapshot, module_type_vars: frozenset[str]=frozenset()) -> ClassBodyReading:
        reading = cls(bindings, [], set(), set(), [], [], [], module_type_vars | frozenset(TYPE_PARAMETERS.names(node)))
        for stmt in node.body: reading.read(stmt)
        return reading
    def read(self, statement: ast.stmt) -> None:
        _ClassStmtReader(self).dispatch_sync(statement)
    def read_definition(self, name: str, statement: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if (arities := absence_tuple_arities(statement)): self.arities.append(TupleArity(name, arities, statement.lineno))
        is_static = self.bindings.decorated_by(statement, (STATIC_METHOD_DECORATOR,))
        pos = [*statement.args.posonlyargs, *statement.args.args]
        pargs = {a.arg: a for a in ([*pos, *statement.args.kwonlyargs] if is_static else [*pos[1:], *statement.args.kwonlyargs])}
        pnames = frozenset(pargs)
        receiver = '' if is_static or not pos else pos[0].arg
        allowed = pnames | (frozenset((receiver,)) if receiver else frozenset())
        effective = effective_method_statements(statement.body, pnames)
        if not declares_abstract_stub(statement, self.bindings) and (ch := _classify_church_dispatch(name, statement, effective, pargs, allowed, self.bindings, self.type_vars | frozenset(TYPE_PARAMETERS.names(statement)), receiver=receiver)) is not None:
            self.church_dispatches.append(ch)
        if declares_abstract(statement, self.bindings): return
        after_doc = statements_after_docstring(statement.body)
        if len(after_doc) == 1 and _is_instance_constant_accessor(name, is_static, statement):
            ret_probe = _SingleReturnReader(name, statement.lineno, receiver)
            ret_probe.dispatch_sync(after_doc[0])
            if ret_probe.answers:
                self.answers.extend(ret_probe.answers)
                return
        match effective:
            case [ast.Return(value=ast.Call(func=ast.Name(id=called)))] if called in pnames and len(pnames) >= 2: self.folds.append(FoldDeclaration(name, called, statement.lineno))
        self.computed.add(name)


def _is_instance_constant_accessor(name: str, is_static: bool, statement: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if name.startswith('__') or is_static:
        return False
    return takes_only_receiver(statement)

class _SingleReturnReader(MroDispatch):
    def __init__(self, member: str, lineno: int, receiver: str) -> None:
        self.member = member
        self.lineno = lineno
        self.receiver = receiver
        self.answers: tuple[ConstantAnswer, ...] = ()

    @handles(ast.Return)
    def on_return(self, node: ast.Return) -> object:
        for val in optional_values(node):
            self.answers = _IntervalReturnProbe.resolve(self.member, val, self.lineno, self.receiver)
        return self.DISCARD

class _ClassStmtReader(MroDispatch):
    def __init__(self, reading: ClassBodyReading) -> None:
        self.reading = reading

    @handles(ast.FunctionDef, ast.AsyncFunctionDef)
    def on_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> object:
        self.reading.declared.add(node.name)
        self.reading.read_definition(node.name, node)
        return self.DISCARD

    @handles(ast.Assign)
    def on_assign(self, node: ast.Assign) -> object:
        if len(node.targets) == 1 and (n := name_id(node.targets[0])):
            self.reading.declared.add(n)
            matched = () if n.startswith('__') else _literal_constant_answers(n, node.value, node.lineno)
            if matched:
                self.reading.answers.extend(matched)
            else:
                self.reading.computed.add(n)
        return self.DISCARD

    @handles(ast.AnnAssign)
    def on_ann_assign(self, node: ast.AnnAssign) -> object:
        if (n := name_id(node.target)):
            self.reading.declared.add(n)
            for val in optional_values(node):
                if n.startswith('__'):
                    self.reading.computed.add(n)
                elif 'ClassVar' in ast.unparse(node.annotation):
                    if (matched := _literal_constant_answers(n, val, node.lineno)):
                        self.reading.answers.extend(matched)
                    else:
                        self.reading.computed.add(n)
                else:
                    fp = _FieldDefaultProbe(n, node.lineno)
                    fp.dispatch_sync(val)
                    if fp.answers:
                        self.reading.answers.extend(fp.answers)
                    else:
                        self.reading.computed.add(n)
        return self.DISCARD

@dataclass(frozen=True)
class ClassShape:
    symbol: str
    declared: frozenset[str]
    computed: frozenset[str]
    zero_one_methods: frozenset[str] = frozenset()
    church_methods: frozenset[str] = frozenset()
    @classmethod
    def of(cls, parsed_module: ParsedModule, qualname: str, node: ast.ClassDef, bindings: ModuleNominalBindingSnapshot, module_type_vars: frozenset[str]=frozenset()) -> ClassShape:
        r = ClassBodyReading.of(node, bindings, module_type_vars)
        return cls(symbol=f'{parsed_module.module_name}.{qualname}', declared=frozenset(r.declared), computed=frozenset(r.computed), zero_one_methods=frozenset(a.member for a in r.arities), church_methods=frozenset(i.member for i in r.church_dispatches))

@dataclass(frozen=True)
class ClassShapesModule:
    module_name: str
    classes: tuple[ClassShape, ...]

def _class_shape_family_collect(parsed_module: ParsedModule) -> list[ClassShapesModule]:
    mtv = _module_type_var_names(parsed_module)
    return [ClassShapesModule(parsed_module.module_name, tuple((ClassShape.of(parsed_module, q, n, b, mtv) for q, n, b in bound_classes(parsed_module))))]
ClassShapeFamily = collected_family('ClassShapeFamily', _class_shape_family_collect, item_type=ClassShapesModule)

@dataclass(frozen=True)
class BranchRead(LinenoSymbolObservationMixin):
    file_path: str
    lineno: int
    symbol: str
    member: str
    receiver: ProbeOwner
    called: bool
    body_sources: tuple[str, ...]
    pure_discriminator: bool = True
    zero_sign_test: bool = True
@dataclass(frozen=True)
class LambdaCall(LinenoSymbolObservationMixin):
    file_path: str
    lineno: int
    symbol: str
    member: str
    receiver: ProbeOwner
    lambdas: int
@dataclass(frozen=True)
class ConsumerShapesModule:
    module_name: str
    branch_reads: tuple[BranchRead, ...]
    lambda_calls: tuple[LambdaCall, ...]
    imported_modules: tuple[str, ...]

def branch_bodies(node: ast.AST) -> Iterator[ast.AST]:
    for b in ast_within((node,), ConditionalBlock): yield from (*b.body, *b.orelse)
    for e in ast_within((node,), ast.IfExp): yield from (e.body, e.orelse)
    for c in ast_within((node,), ast.match_case): yield from c.body

def branch_tests(node: ast.AST) -> Iterator[ast.expr]:
    match node:
        case ast.If(test=t) | ast.While(test=t) | ast.IfExp(test=t): yield t
        case ast.comprehension(ifs=ts): yield from ts
        case ast.match_case(guard=ast.expr() as g): yield g

class _DirectMemberReadProbe(MroDispatch):
    def __init__(self) -> None:
        self.items: tuple[tuple[ast.expr, ast.Attribute, str, bool], ...] = ()

    @classmethod
    def of(cls, expr: ast.expr) -> tuple[tuple[ast.expr, ast.Attribute, str, bool], ...]:
        p = cls()
        p.dispatch_sync(expr)
        return p.items

    @handles(ast.Attribute)
    def on_attr(self, node: ast.Attribute) -> object:
        self.items = ((node, node, node.attr, False),)
        return self.DISCARD

    @handles(ast.Call)
    def on_call(self, node: ast.Call) -> object:
        if not node.args and not node.keywords:
            inner = _DirectMemberReadProbe.of(node.func)
            if inner:
                _, attr_node, member, _ = inner[0]
                self.items = ((node, attr_node, member, True),)
        return self.DISCARD

class _CollectionLiteralProbe(MroDispatch):
    def __init__(self) -> None:
        self.ok = False
        self.all_zero = False

    @classmethod
    def of(cls, expr: ast.expr) -> tuple[bool, bool]:
        p = cls()
        p.dispatch_sync(expr)
        return (p.ok, p.all_zero)

    @handles(ast.Tuple, ast.List, ast.Set)
    def on_seq(self, node: ast.Tuple | ast.List | ast.Set) -> object:
        if node.elts:
            probes = tuple(_ConstExprProbe.of(e) for e in node.elts)
            self.ok = all(p.is_scalar for p in probes)
            self.all_zero = self.ok and all(p.is_zero_number for p in probes)
        return self.DISCARD

    @handles(ast.Call)
    def on_call(self, node: ast.Call) -> object:
        fn, args = _positional_builtin_call(node)
        if len(args) == 1 and fn in ('frozenset', 'set', 'tuple'):
            self.ok, self.all_zero = _CollectionLiteralProbe.of(args[0])
        return self.DISCARD

class _CmpOpCategoryProbe(MroDispatch):
    def __init__(self) -> None:
        self.is_eq_or_id = False
        self.is_value_eq = False
        self.is_negated_eq = False
        self.is_order = False
        self.is_membership = False

    @handles(ast.NotEq)
    def on_not_eq(self, _op: ast.NotEq) -> object:
        self.is_eq_or_id = True
        self.is_value_eq = True
        self.is_negated_eq = True
        return self.DISCARD

    @handles(ast.IsNot)
    def on_is_not(self, _op: ast.IsNot) -> object:
        self.is_eq_or_id = True
        self.is_negated_eq = True
        return self.DISCARD

    @handles(ast.Eq)
    def on_eq(self, _op: ast.Eq) -> object:
        self.is_eq_or_id = True
        self.is_value_eq = True
        return self.DISCARD

    @handles(ast.Is)
    def on_is(self, _op: ast.Is) -> object:
        self.is_eq_or_id = True
        return self.DISCARD

    @handles(ast.Lt, ast.LtE, ast.Gt, ast.GtE)
    def on_order(self, _op: ast.cmpop) -> object:
        self.is_order = True
        return self.DISCARD

    @handles(ast.In, ast.NotIn)
    def on_member(self, _op: ast.cmpop) -> object:
        self.is_membership = True
        return self.DISCARD

def is_negated_equality_op(op: ast.cmpop) -> bool:
    p = _CmpOpCategoryProbe()
    p.dispatch_sync(op)
    return p.is_negated_eq

def is_equality_op(op: ast.cmpop) -> bool:
    p = _CmpOpCategoryProbe()
    p.dispatch_sync(op)
    return p.is_value_eq

def is_equality_or_identity_op(op: ast.cmpop) -> bool:
    p = _CmpOpCategoryProbe()
    p.dispatch_sync(op)
    return p.is_eq_or_id

def _static_comparator_flags(op: ast.cmpop, comparator: ast.expr, *, allow_membership: bool) -> tuple[bool, bool]:
    cat = _CmpOpCategoryProbe()
    cat.dispatch_sync(op)
    if cat.is_eq_or_id:
        ce = _ConstExprProbe.of(comparator)
        return (ce.is_scalar, ce.is_zero_number)
    if cat.is_order:
        ce = _ConstExprProbe.of(comparator)
        return (ce.is_numeric, ce.is_zero_number)
    if cat.is_membership and allow_membership:
        return _CollectionLiteralProbe.of(comparator)
    return (False, False)

class _TestedReadsCollector(MroDispatch):
    def __init__(self) -> None:
        self.found: list[tuple[ast.expr, ast.Attribute, str, bool, bool]] = []

    @classmethod
    def collect(cls, test: ast.expr) -> tuple[tuple[ast.expr, ast.Attribute, str, bool, bool], ...]:
        c = cls()
        c.dispatch_sync(test)
        return tuple(c.found)

    @handles(ast.UnaryOp)
    def on_unary(self, node: ast.UnaryOp) -> object:
        sp = _UnarySignProbe()
        sp.dispatch_sync(node.op)
        if sp.is_not:
            self.dispatch_sync(node.operand)
        return self.DISCARD

    @handles(ast.BoolOp)
    def on_boolop(self, node: ast.BoolOp) -> object:
        for v in node.values:
            self.dispatch_sync(v)
        return self.DISCARD

    @handles(ast.Attribute)
    def on_attr(self, node: ast.Attribute) -> object:
        self.found.append((node, node, node.attr, False, True))
        return self.DISCARD

    @handles(ast.Call)
    def on_call(self, node: ast.Call) -> object:
        for r, attr_node, m, called in _DirectMemberReadProbe.of(node):
            self.found.append((r, attr_node, m, called, True))
        return self.DISCARD

    @handles(ast.Compare)
    def on_compare(self, node: ast.Compare) -> object:
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op, right = node.ops[0], node.comparators[0]
            if (left_reads := _DirectMemberReadProbe.of(node.left)):
                ok, zero_sign = _static_comparator_flags(op, right, allow_membership=True)
                if ok:
                    for r, attr_node, m, called in left_reads:
                        self.found.append((r, attr_node, m, called, zero_sign))
            elif (right_reads := _DirectMemberReadProbe.of(right)):
                ok, zero_sign = _static_comparator_flags(op, node.left, allow_membership=False)
                if ok:
                    for r, attr_node, m, called in right_reads:
                        self.found.append((r, attr_node, m, called, zero_sign))
        return self.DISCARD

class _PatternConstantProbe(MroDispatch):
    def __init__(self) -> None:
        self.ok = False
        self.zero_sign = False

    @classmethod
    def of(cls, pattern: ast.pattern) -> tuple[bool, bool]:
        p = cls()
        p.dispatch_sync(pattern)
        return (p.ok, p.zero_sign)

    @handles(ast.MatchSingleton)
    def on_singleton(self, node: ast.MatchSingleton) -> object:
        sv = _ScalarValueProbe()
        sv.dispatch_sync(node.value)
        self.ok = sv.is_symbolic
        return self.DISCARD

    @handles(ast.MatchValue)
    def on_value(self, node: ast.MatchValue) -> object:
        ce = _ConstExprProbe.of(node.value)
        self.ok = ce.is_scalar
        self.zero_sign = ce.is_zero_number
        return self.DISCARD

    @handles(ast.MatchOr)
    def on_or(self, node: ast.MatchOr) -> object:
        if node.patterns:
            flags = tuple(_PatternConstantProbe.of(p) for p in node.patterns)
            self.ok = all(f[0] for f in flags)
            self.zero_sign = self.ok and all(f[1] for f in flags)
        return self.DISCARD

def tested_reads(test: ast.expr) -> Iterator[tuple[ast.expr, str, bool]]:
    for r, _attr_node, m, called, _zero_sign in _TestedReadsCollector.collect(test):
        yield (r, m, called)

def enclosing_symbols(parsed_module: ParsedModule) -> dict[int, str]:
    children = parsed_module.syntax_index.named_scope_children
    symbols: dict[int, str] = {}
    for prefix, scope in walk_scopes(parsed_module):
        symbol = prefix.rstrip('.') or '<module>'
        for stmt in statements_of(scope):
            for node in scope_nodes(stmt): symbols[id(node)] = symbol
        for nested in children[scope]:
            for ch in ast.iter_child_nodes(nested):
                if not isinstance(ch, ast.stmt):
                    for node in ast.walk(ch): symbols.setdefault(id(node), symbol)
    return symbols

def _consumer_shape_family_receiver(node: ast.expr, resolver: ProbeOwnerResolver) -> ProbeOwner:
    match node:
        case ast.Attribute(value=r) | ast.Call(func=ast.Attribute(value=r)):
            return resolver.owner(r)
    return UnresolvedProbeOwner(f'`{ast.unparse(node)}` reads no member')
def _consumer_shape_family_collect(parsed_module: ParsedModule) -> list[ConsumerShapesModule]:
    index = parsed_module.syntax_index
    resolver = ProbeOwnerResolver.of(parsed_module)
    reads: list[BranchRead] = []
    calls: list[LambdaCall] = []
    sources: dict[str, str] = {}
    file_path = parsed_module.file_path
    body = parsed_module.module.body
    for st in ast_within(body, ast.Import):
        for a in st.names:
            root = a.name.partition('.')[0]
            sources[a.asname or root] = a.name if a.asname else root
    for imp in ast_within(body, ast.ImportFrom):
        if (res := parsed_module.module_path_identity.resolve_import_from_module(imported_module=imp.module, level=imp.level)) is not None:
            for a in imp.names:
                if a.name != '*':
                    sources[a.asname or a.name] = res
    raw_reads: list[tuple[int, str, str, ProbeOwner, bool, tuple[str, ...], bool]] = []
    tested_attr_ids: set[int] = set()
    for node_type in (ast.If, ast.While, ast.IfExp, ast.comprehension, ast.match_case):
        for ni, node in index.indexed_nodes_of_type(node_type):
            if not (tests := tuple(branch_tests(node))):
                continue
            sym = index.lexical_symbol(ni)
            body_srcs = tuple(sorted({sources[n.id] for part in branch_bodies(node) for n in ast_within(ast.walk(part), ast.Name) if n.id in sources}))
            for test in tests:
                for r, attr_node, m, called, zero_sign in _TestedReadsCollector.collect(test):
                    tested_attr_ids.add(id(attr_node))
                    raw_reads.append((r.lineno, sym, m, _consumer_shape_family_receiver(r, resolver), called, body_srcs, zero_sign))
    for ni, match_node in index.indexed_nodes_of_type(ast.Match):
        if not (subj_reads := _DirectMemberReadProbe.of(match_node.subject)):
            continue
        if not (case_flags := tuple(f for c in match_node.cases if (f := _PatternConstantProbe.of(c.pattern))[0])):
            continue
        sym = index.lexical_symbol(ni)
        body_srcs = tuple(sorted({sources[n.id] for part in branch_bodies(match_node) for n in ast_within(ast.walk(part), ast.Name) if n.id in sources}))
        zero_sign = all(f[1] for f in case_flags)
        for r, attr_node, m, called in subj_reads:
            tested_attr_ids.add(id(attr_node))
            raw_reads.append((r.lineno, sym, m, _consumer_shape_family_receiver(r, resolver), called, body_srcs, zero_sign))
    value_reads = {(index.lexical_symbol(ni), attr_node.attr) for ni, attr_node in index.indexed_nodes_of_type(ast.Attribute) if id(attr_node) not in tested_attr_ids}
    reads.extend((BranchRead(file_path, lineno, sym, m, recv, called, body_srcs, (sym, m) not in value_reads, zero_sign) for lineno, sym, m, recv, called, body_srcs, zero_sign in raw_reads))
    for ni, node in index.indexed_nodes_of_type(ast.Call):
        match node:
            case ast.Call(func=ast.Attribute(attr=m), args=args, keywords=kws):
                if (lambdas := sum((isinstance(a, ast.Lambda) for a in (*args, *(kw.value for kw in kws))))) >= 2:
                    calls.append(LambdaCall(file_path, node.lineno, index.lexical_symbol(ni), m, _consumer_shape_family_receiver(node, resolver), lambdas))
    return [ConsumerShapesModule(parsed_module.module_name, tuple(reads), tuple(calls), top_level_imported_modules(parsed_module))]
ConsumerShapeFamily = collected_family('ConsumerShapeFamily', _consumer_shape_family_collect, item_type=ConsumerShapesModule)

def _module_class_body_readings_fact(parsed_module: ParsedModule) -> tuple[tuple[str, ClassBodyReading], ...]:
    mtv = _module_type_var_names(parsed_module)
    return tuple(((q, ClassBodyReading.of(n, b, mtv)) for q, n, b in bound_classes(parsed_module)))

def _constant_answer_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for q, r in parsed_module.fact(_module_class_body_readings_fact):
        for a in r.answers:
            yield RestatingSite(parsed_module.file_path, a.lineno, f'{q}.{a.member}', a.member, (f'{parsed_module.module_name}.{q}', a.value, '1' if a.numeric else '', a.interval_tag))
ConstantAnswerSiteFamily = site_family('ConstantAnswerSiteFamily', _constant_answer_site_family_sites, focused_report_local_only=False)

def reads_through_self(expression: ast.expr) -> bool:
    while isinstance(expression, ast.Attribute): expression = expression.value
    return isinstance(expression, ast.Name) and expression.id == 'self'

def _mutated_module_state(parsed_module: ParsedModule) -> tuple[frozenset[tuple[str, str]], frozenset[str]]:
    mutated_attrs: set[tuple[str, str]] = set(); mutated_globals: set[str] = set()
    def record_target(target: ast.AST, recv: dict[str, str], globs: frozenset[str]) -> None:
        match target:
            case ast.Attribute(value=ast.Name(id=o), attr=a): mutated_attrs.add((recv.get(o, o), a))
            case ast.Name(id=n) if n in globs: mutated_globals.add(n)
            case ast.Tuple(elts=es) | ast.List(elts=es):
                for e in es: record_target(e, recv, globs)
    for defn in scoped_definitions(parsed_module):
        pos = (*defn.node.args.posonlyargs, *defn.node.args.args)
        recv = {pos[0].arg: defn.owner.name} if isinstance(defn.owner, ast.ClassDef) and pos else {}
        globs = frozenset(n for node in ast.walk(defn.node) if isinstance(node, ast.Global) for n in node.names)
        for node in ast.walk(defn.node):
            match node:
                case ast.Assign(targets=ts) | ast.Delete(targets=ts):
                    for t in ts: record_target(t, recv, globs)
                case ast.AugAssign(target=t) | ast.AnnAssign(target=t, value=ast.expr()): record_target(t, recv, globs)
                case ast.Call(func=ast.Name(id='setattr' | 'delattr'), args=[ast.Name(id=o), ast.Constant(value=str() as a), *_]): mutated_attrs.add((recv.get(o, o), a))
    return (frozenset(mutated_attrs), frozenset(mutated_globals))

def own_state_probes(expression: ast.expr, *, mutated_attrs: frozenset[tuple[str, str]]=frozenset(), mutated_globals: frozenset[str]=frozenset()) -> Iterator[str]:
    for node in ast.walk(expression):
        match node:
            case ast.Compare(left=ast.Attribute(value=ast.Name(id='self')) as f, ops=[ast.Is() | ast.IsNot()], comparators=[ast.Constant(value=None)]): yield f'probes `{ast.unparse(f)}` for absence'
            case ast.Call(func=ast.Name(id='isinstance'), args=[ast.Attribute(value=ast.Name(id='self')) as f, _]): yield f'tests the kind of `{ast.unparse(f)}`'
            case ast.Compare(left=ast.Attribute(value=ast.Name(id='self')), comparators=[ast.Attribute() as o]) if reads_through_self(o): pass
            case ast.Compare(left=ast.Attribute(value=ast.Name(id='self')), comparators=[ast.Attribute(value=ast.Name(id=o), attr=a)]) if (o, a) in mutated_attrs: pass
            case ast.Compare(left=ast.Attribute(value=ast.Name(id='self')), comparators=[ast.Name(id=n)]) if n in mutated_globals: pass
            case ast.Compare(left=ast.Attribute(value=ast.Name(id='self')) as f, ops=[ast.Eq() | ast.NotEq() | ast.Is() | ast.IsNot() | ast.In() | ast.NotIn()], comparators=[ast.Constant() | ast.Name() | ast.Attribute()]):
                yield f'compares `{ast.unparse(f)}` with a kind'

PURE_BUILTINS = frozenset(('all', 'any', 'bool', 'frozenset', 'isinstance', 'issubclass', 'len', 'max', 'min', 'set', 'sorted', 'sum', 'tuple'))

def calls_only_pure_builtins(expression: ast.expr, snapshot: ModuleNominalBindingSnapshot) -> bool:
    return all(isinstance(n.func, ast.Name) and n.func.id in PURE_BUILTINS and snapshot.resolves_unshadowed_builtin(n.func.id) for n in iter_ast_nodes(expression, ast.Call))

def _own_state_bool_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    ma, mg = _mutated_module_state(parsed_module)
    for q, node, bindings in bound_classes(parsed_module):
        if not is_frozen_record(node, bindings):
            continue
        for stmt in node.body:
            if not (isinstance(stmt, ast.FunctionDef) and isinstance(stmt.returns, ast.Name) and (stmt.returns.id == 'bool') and takes_only_receiver(stmt)):
                continue
            match statements_after_docstring(stmt.body):
                case [ast.Return(value=ast.expr() as expr)] if calls_only_pure_builtins(expr, bindings):
                    if (first := next(own_state_probes(expr, mutated_attrs=ma, mutated_globals=mg), None)) is not None:
                        yield RestatingSite(parsed_module.file_path, stmt.lineno, f'{q}.{stmt.name}', stmt.name, (f'{parsed_module.module_name}.{q}', 'property' if bindings.decorated_by(stmt, PROPERTY_DECORATORS) else 'method', first))
OwnStateBoolSiteFamily = site_family('OwnStateBoolSiteFamily', _own_state_bool_site_family_sites, focused_report_local_only=False)

def _lambda_fold_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for q, r in parsed_module.fact(_module_class_body_readings_fact):
        for f in r.folds:
            yield RestatingSite(parsed_module.file_path, f.lineno, f'{q}.{f.member}', f.member, (f'{parsed_module.module_name}.{q}', f.called_parameter))
LambdaFoldSiteFamily = site_family('LambdaFoldSiteFamily', _lambda_fold_site_family_sites, focused_report_local_only=False)

def _church_dispatch_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for q, r in parsed_module.fact(_module_class_body_readings_fact):
        for i in r.church_dispatches:
            yield RestatingSite(parsed_module.file_path, i.lineno, f'{q}.{i.member}', i.member, (f'{parsed_module.module_name}.{q}', i.role.tag, i.parameter))
ChurchDispatchSiteFamily = site_family('ChurchDispatchSiteFamily', _church_dispatch_site_family_sites, focused_report_local_only=False, presence_only=True)

def _is_simple_trampoline_statement(stmt: ast.stmt, parameters: frozenset[str]) -> bool:
    match stmt:
        case ast.Return(): return True
        case ast.Expr(value=ast.Call(func=fn)): return (c := name_id(fn)) is not None and c in parameters
        case ast.If(): return all(_is_simple_trampoline_statement(ch, parameters) for ch in (*stmt.body, *stmt.orelse))
    return False

def _optional_field_trampoline_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for q, node, bindings in bound_classes(parsed_module):
        for stmt in node.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if (nm := stmt.name).startswith('__') and nm.endswith('__') or declares_abstract_stub(stmt, bindings) or bindings.decorated_by(stmt, (CLASS_METHOD_DECORATOR, STATIC_METHOD_DECORATOR)) or (not (pos := [*stmt.args.posonlyargs, *stmt.args.args])):
                continue
            receiver = pos[0].arg
            if not (params := frozenset((a.arg for a in (*pos[1:], *stmt.args.kwonlyargs)))):
                continue
            probed: set[str] = set()
            cb_calls: list[tuple[ast.Call, str]] = []
            wrapped: set[int] = set()
            has_other = False
            for n in function_nodes(stmt):
                match n:
                    case ast.Compare(ops=[ast.Is() | ast.IsNot()], comparators=[c]):
                        if spells_none(c) and (a := _receiver_attr(n.left, receiver)) is not None or (spells_none(n.left) and (a := _receiver_attr(c, receiver)) is not None):
                            probed.add(a)
                    case ast.Call():
                        if (cal := name_id(n.func)) is not None and cal in params:
                            cb_calls.append((n, cal))
                        else:
                            has_other = True
                            is_ctor = name_id(n.func) == node.name or (isinstance(n.func, ast.Call) and name_id(n.func.func) == 'type' and (len(n.func.args) == 1) and (not n.func.keywords) and (name_id(n.func.args[0]) == receiver))
                            if is_ctor:
                                wrapped.update((id(a) for a in (*n.args, *(kw.value for kw in n.keywords)) if isinstance(a, ast.Call)))
            if not probed or not cb_calls:
                continue
            pa = frozenset(probed)
            eff = effective_method_statements(stmt.body, params)
            is_pure = not has_other and bool(eff) and all((_is_simple_trampoline_statement(c, params) for c in eff))
            forwards = any((id(c) not in wrapped and any(((a := _receiver_attr(arg, receiver)) is not None and a in pa for arg in (*c.args, *(kw.value for kw in c.keywords)))) for c, _ in cb_calls))
            if is_pure or forwards:
                yield RestatingSite(parsed_module.file_path, stmt.lineno, f'{q}.{nm}', nm, (f'{parsed_module.module_name}.{q}', ', '.join(sorted(pa)), ', '.join(sorted({c for _, c in cb_calls}))))
OptionalFieldTrampolineSiteFamily = site_family('OptionalFieldTrampolineSiteFamily', _optional_field_trampoline_site_family_sites)

def _zero_one_tuple_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for d in scoped_definitions(parsed_module):
        if absence_tuple_arities(d.node) == {0, 1}:
            yield RestatingSite(parsed_module.file_path, d.node.lineno, d.qualname, d.node.name, ())
ZeroOneTupleSiteFamily = site_family('ZeroOneTupleSiteFamily', _zero_one_tuple_site_family_sites)

def optional_annotation(annotation: ast.expr | None) -> bool:
    match annotation:
        case ast.BinOp(op=ast.BitOr()): return any(spells_none(p) for p in ast.walk(annotation))
        case ast.Subscript(value=w) if TypeWrapper.OPTIONAL.spelled_by(ExpressionReference.decoded(w).terminal_name): return True
        case ast.Constant(value=str() as text): return '| None' in text or 'None |' in text or text.startswith('Optional[')
    return False

def undefaulted_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    pos = [*node.args.posonlyargs, *node.args.args]
    return [*pos[:len(pos) - len(node.args.defaults)], *(a for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if not isinstance(d, ast.expr))]

REACTIVE_DECLARERS = frozenset({'reactive', 'var', 'Reactive'})
REACTIVE_CALLBACK = re.compile('_?(?:watch|validate)_(?P<reactive>\\w+)')

def reactive_names(owner: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in owner.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=n)], value=ast.Call(func=c)) | ast.AnnAssign(target=ast.Name(id=n), value=ast.Call(func=c)) if ExpressionReference.decoded(c.value if isinstance(c, ast.Subscript) else c).terminal_name in REACTIVE_DECLARERS:
                names.add(n)
    return frozenset(names)

def _none_default(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    pos = [*node.args.posonlyargs, *node.args.args]
    defaults = {a.arg: d for a, d in zip(pos[len(pos) - len(node.args.defaults):], node.args.defaults)} | {a.arg: d for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None}
    return name in defaults and spells_none(defaults[name])

@dataclass(frozen=True)
class OptionalParameterThread:
    definition: ScopedDefinition
    optional: frozenset[str]
    @classmethod
    def of(cls, definition: ScopedDefinition) -> OptionalParameterThread: return cls(definition, frozenset(a.arg for a in undefaulted_parameters(definition.node) if optional_annotation(a.annotation)))
    @property
    def private(self) -> bool: return (n := self.definition.node.name).startswith('_') and not n.endswith('__')
    def passed(self, call: ast.Call, parameter: str, on_receiver: bool) -> ast.expr | None:
        for kw in call.keywords:
            if kw.arg == parameter: return kw.value
        pos = [a.arg for a in (*self.definition.node.args.posonlyargs, *self.definition.node.args.args)][1 if on_receiver else 0:]
        return None if parameter not in pos or (idx := pos.index(parameter)) >= len(call.args) or isinstance((arg := call.args[idx]), ast.Starred) else arg

_BOUNDARY_CALLBACK_DECORATORS = AstNameFamily.from_names(frozenset({'boundary_decoder', 'pyqtSlot', 'Slot'}))

def _signal_connected_slot_collector(root: ast.AST) -> set[str]:
    return {ac[1] for node in iter_ast_nodes(root, ast.Call) if (fc := ExpressionReference.decoded(node.func).attribute_chain) and len(fc) >= 2 and fc[-1] == 'connect' for arg in (*node.args, *(kw.value for kw in node.keywords)) if (ac := ExpressionReference.decoded(arg).attribute_chain) and len(ac) == 2 and ac[0] in ('self', 'cls')}

def _is_external_callee(chain: tuple[str, ...] | None, import_aliases: Mapping[str, str], root_package: str) -> bool:
    return bool(chain and chain[0] in import_aliases and (r := import_aliases[chain[0]].partition('.')[0]) and r != root_package)

def _is_direct_external_callback_closure(definition: ScopedDefinition, import_aliases: Mapping[str, str], root_package: str) -> bool:
    if not isinstance(definition.owner, (ast.FunctionDef, ast.AsyncFunctionDef)): return False
    cb = definition.node.name
    called_directly = False; callee_chains: list[tuple[str, ...] | None] = []
    stack: list[ast.AST] = [definition.owner]
    while stack:
        if (n := stack.pop()) is definition.node: continue
        if isinstance(n, ast.Call):
            if (cref := ExpressionReference.decoded(n.func)).identifier == cb: called_directly = True
            callee_chains.extend(cref.attribute_chain for a in (*n.args, *(kw.value for kw in n.keywords)) if ExpressionReference.decoded(a).identifier == cb)
        stack.extend(reversed(list(ast.iter_child_nodes(n))))
    return not called_directly and bool(callee_chains) and all(_is_external_callee(c, import_aliases, root_package) for c in callee_chains)

def _block_ends_with_return(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, ast.Return) or (isinstance(s, ast.If) and _block_ends_with_return(s.body) and (_block_ends_with_return(s.orelse) or _block_ends_with_return(stmts[i + 1:]))) for i, s in enumerate(stmts))

def _collect_own_class_deciding_tests(stmts: list[ast.stmt], deciding: set[int]) -> None:
    for i, s in enumerate(stmts):
        if isinstance(s, ast.If) and _block_ends_with_return(s.body) and (_block_ends_with_return(s.orelse) or _block_ends_with_return(stmts[i + 1:])):
            deciding.add(id(s.test))
            _collect_own_class_deciding_tests(s.body, deciding); _collect_own_class_deciding_tests(s.orelse, deciding)

def _annotation_text_fallback(node: ast.AST) -> str:
    return node.value.split('[', 1)[0].strip() if isinstance(node, ast.Constant) and isinstance(node.value, str) else ''

def _classmethod_decodes_own_class(definition: ScopedDefinition) -> bool:
    if not isinstance(definition.owner, ast.ClassDef) or not any(ExpressionReference.decoded(d).terminal_name == 'classmethod' for d in definition.node.decorator_list) or not (anns := declared_annotations(definition.node)) or optional_annotation((ann := anns[0])): return False
    return (ExpressionReference.decoded(ann).terminal_name or _annotation_text_fallback(ann).rsplit('.', 1)[-1]) in {definition.owner.name, 'Self'}

class ThreadedAbsenceSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        resolver = TypeArgumentResolver(parsed_module)
        definitions = list(scoped_definitions(parsed_module))
        threads = {id(d.node): OptionalParameterThread.of(d) for d in definitions}
        calls_by_target = cls.index_calls(definitions)
        opt_params = {id(d.node): {a.arg: a for a in (*d.node.args.posonlyargs, *d.node.args.args, *d.node.args.kwonlyargs) if optional_annotation(a.annotation)} for d in definitions}
        copies = cls.threaded_copies(definitions, threads, calls_by_target, opt_params)
        connected_slots: dict[int, frozenset[str]] = {}
        for d in definitions:
            if (oid := id(d.owner)) not in connected_slots: connected_slots[oid] = frozenset(_signal_connected_slot_collector(d.owner)) if isinstance(d.owner, ast.ClassDef) else frozenset()
        import_aliases = module_import_aliases(parsed_module)
        root_pkg = parsed_module.module_name.partition('.')[0]
        decided = frozenset(id(d.node) for d in definitions if cls.decides(d, connected_slots=connected_slots.get(id(d.owner), frozenset()), import_aliases=import_aliases, root_package=root_pkg))
        for d in definitions:
            if id(d.node) not in decided and (opt := (threads[id(d.node)].optional - copies.get(id(d.node), frozenset()))):
                yield from cls.probes(parsed_module, resolver, d, opt)
        yield from cls.origins(parsed_module, resolver, definitions, threads, copies, decided, calls_by_target, opt_params)
    @staticmethod
    def decides(definition: ScopedDefinition, *, connected_slots: frozenset[str]=frozenset(), import_aliases: Mapping[str, str]=MappingProxyType({}), root_package: str='') -> bool:
        if ((n := definition.node.name).startswith('__') and n.endswith('__')) or any(_BOUNDARY_CALLBACK_DECORATORS.matches(d) for d in definition.node.decorator_list) or n in connected_slots or (import_aliases and _is_direct_external_callback_closure(definition, import_aliases, root_package)): return True
        cb = REACTIVE_CALLBACK.fullmatch(n)
        return isinstance(definition.owner, ast.ClassDef) and cb is not None and cb['reactive'] in reactive_names(definition.owner)
    @classmethod
    def probes(cls, parsed_module: ParsedModule, resolver: TypeArgumentResolver, definition: ScopedDefinition, optional: frozenset[str]) -> Iterator[RestatingSite]:
        if not optional: return
        settles = isinstance(definition.node.returns, ast.expr) and not optional_annotation(definition.node.returns)
        deciding: set[int] = set(); branches: dict[int, tuple[list[ast.AST], list[ast.AST]]] = {}; compares: list[ast.Compare] = []
        for n in function_nodes(definition.node):
            if isinstance(n, ast.If): branches[id(n.test)] = (list(n.body), list(n.orelse))
            elif isinstance(n, ast.IfExp):
                branches[id(n.test)] = ([n.body], [n.orelse])
                if any(isinstance(a, ast.Name) and a.id in optional for a in (n.body, n.orelse)): deciding.add(id(n.test))
            elif settles and isinstance(n, ast.Return) and isinstance(n.value, ast.IfExp): deciding.add(id(n.value.test))
            elif isinstance(n, ast.Compare): compares.append(n)
        body_stmts = statements_after_docstring(definition.node.body)
        if settles and _classmethod_decodes_own_class(definition): _collect_own_class_deciding_tests(body_stmts, deciding)
        for i, st in enumerate(body_stmts):
            if isinstance(st, ast.If) and not st.orelse and _block_ends_with_return(st.body) and i + 1 < len(body_stmts) and isinstance((nxt := body_stmts[i + 1]), ast.Return):
                branches[id(st.test)] = (list(st.body), [nxt])
        for n in compares:
            match n:
                case ast.Compare(left=ast.Name(id=nm), ops=[ast.Is() | ast.IsNot() as op], comparators=[ast.Constant(value=None)]) if nm in optional and id(n) not in deciding:
                    is_none = isinstance(op, ast.Is)
                    yield RestatingSite(parsed_module.file_path, n.lineno, definition.qualname, nm, ('is None' if is_none else 'is not None', '' if (nb := branches.get(id(n))) is None else cls.none_answer(resolver, definition, nb, is_none)))
    @staticmethod
    def none_answer(resolver: TypeArgumentResolver, definition: ScopedDefinition, branches: tuple[list[ast.AST], list[ast.AST]], is_none: bool) -> str:
        match branches[0] if is_none else branches[1]:
            case [ast.Return(value=ast.expr() as answer), *_] | [ast.expr() as answer]: pass
            case _: return ''
        callees: list[ast.expr] = []; receivers: list[ast.expr] = []
        cur: ast.AST = answer
        while isinstance(cur, ast.Call): callees.append(cur.func); cur = cur.func
        if isinstance(cur, ast.Attribute): receivers.append(cur.value)
        for cand in (*callees, *receivers) if callees else (answer,):
            if ExpressionReference.decoded(cand).attribute_chain and (res := resolver.qualified_class_at(cand, (definition.node,))): return res
        return ''
    @staticmethod
    def index_calls(definitions: list[ScopedDefinition]) -> dict[tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]]:
        indexed: dict[tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]] = defaultdict(list)
        for caller in definitions:
            oid = id(caller.owner)
            for n in function_nodes(caller.node):
                if isinstance(n, ast.Call):
                    match n.func:
                        case ast.Name(id=nm): indexed[None, nm].append((caller, n, False))
                        case ast.Attribute(value=ast.Name(id='self' | 'cls'), attr=nm): indexed[oid, nm].append((caller, n, True))
        return indexed
    @staticmethod
    def calls_for(calls_by_target: Mapping[tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]], callee: ScopedDefinition) -> list[tuple[ScopedDefinition, ast.Call, bool]]:
        return calls_by_target.get((None if isinstance(callee.owner, ast.Module) else id(callee.owner), callee.node.name), [])
    @staticmethod
    def calls(definitions: list[ScopedDefinition], callee: ScopedDefinition) -> Iterator[tuple[ScopedDefinition, ast.Call, bool]]:
        yield from ThreadedAbsenceSiteFamily.calls_for(ThreadedAbsenceSiteFamily.index_calls(definitions), callee)
    @classmethod
    def threaded_copies(cls, definitions: list[ScopedDefinition], threads: dict[int, OptionalParameterThread], calls_by_target: Mapping[tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]], optional_params_by_def: Mapping[int, dict[str, ast.arg]]) -> dict[int, frozenset[str]]:
        return {id(d.node): frozenset(p for p in t.optional if all(isinstance((pa := t.passed(c, p, on_r)), ast.Name) and pa.id in optional_params_by_def[id(clr.node)] for clr, c, on_r in cs)) for d in definitions if (t := threads[id(d.node)]).private and t.optional and (cs := cls.calls_for(calls_by_target, d))}
    @classmethod
    def origins(cls, parsed_module: ParsedModule, resolver: TypeArgumentResolver, definitions: list[ScopedDefinition], threads: dict[int, OptionalParameterThread], copies: dict[int, frozenset[str]], decided: frozenset[int], calls_by_target: Mapping[tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]], optional_params_by_def: Mapping[int, dict[str, ast.arg]]) -> Iterator[RestatingSite]:
        seen: set[tuple[int, str]] = set()
        for d in definitions:
            if not (copied := copies.get(id(d.node))): continue
            branches: dict[int, tuple[list[ast.AST], list[ast.AST]]] = {}; compares: list[ast.Compare] = []
            for n in function_nodes(d.node):
                if isinstance(n, ast.If): branches[id(n.test)] = (list(n.body), list(n.orelse))
                elif isinstance(n, ast.IfExp): branches[id(n.test)] = ([n.body], [n.orelse])
                elif isinstance(n, ast.Compare): compares.append(n)
            probed_answers: dict[str, str] = {}
            for n in compares:
                match n:
                    case ast.Compare(left=ast.Name(id=pn), ops=[ast.Is() | ast.IsNot() as op], comparators=[ast.Constant(value=None)]) if pn in copied:
                        ans = '' if (nb := branches.get(id(n))) is None else cls.none_answer(resolver, d, nb, isinstance(op, ast.Is))
                        if pn not in probed_answers or ans: probed_answers[pn] = ans
            for param in sorted(probed_answers):
                none_cls = probed_answers[param]
                pending = [(d, param)]
                while pending:
                    callee, nm = pending.pop()
                    thread = threads[id(callee.node)]
                    for caller, call, on_r in cls.calls_for(calls_by_target, callee):
                        if not isinstance((passed := thread.passed(call, nm, on_r)), ast.Name) or (id(caller.node), passed.id) in seen: continue
                        seen.add((id(caller.node), passed.id))
                        if passed.id in copies.get(id(caller.node), frozenset()): pending.append((caller, passed.id))
                        elif id(caller.node) not in decided:
                            yield RestatingSite(parsed_module.file_path, optional_params_by_def[id(caller.node)][passed.id].lineno, caller.qualname, passed.id, (f'defaults to None, threaded to `{d.node.name}`' if _none_default(caller.node, passed.id) else f'is passed on as `X | None` to `{d.node.name}`', none_cls))

def _is_none_comparison(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1 and isinstance(expr.ops[0], (ast.Is, ast.IsNot)) and (spells_none(expr.comparators[0]) or spells_none(expr.left))

def _effective_iter_statements(stmts: list[ast.stmt]) -> list[ast.stmt]: return [s for s in statements_after_docstring(stmts) if not isinstance(s, ast.Pass)]

def _zero_one_seq_arities(node: ast.AST) -> frozenset[int]:
    return frozenset() if not isinstance(node, (ast.Tuple, ast.List)) else frozenset({0}) if not node.elts else frozenset({1}) if len(node.elts) == 1 and (not isinstance(node.elts[0], ast.Starred)) else frozenset()

def _expr_iter_arities(expr: ast.expr) -> frozenset[int]:
    match expr:
        case ast.Call(keywords=[]):
            if ExpressionReference.decoded(expr.func).identifier == 'iter' and len(expr.args) == 1: return _zero_one_seq_arities(expr.args[0])
            if not expr.args and isinstance(expr.func, ast.Attribute) and expr.func.attr == '__iter__': return _zero_one_seq_arities(expr.func.value)
        case ast.IfExp() if _is_none_comparison(expr.test):
            l, r = _expr_iter_arities(expr.body), _expr_iter_arities(expr.orelse)
            return l | r if l and r else frozenset()
    return frozenset()

def _block_iter_arities(stmts: list[ast.stmt]) -> frozenset[int]:
    if not (eff := _effective_iter_statements(stmts)): return frozenset({0})
    if len(eff) != 1: return frozenset()
    match eff[0]:
        case ast.Return(): return frozenset({0}) if not (vs := optional_values(eff[0])) else _expr_iter_arities(vs[0])
        case ast.Expr(value=ast.Yield()): return frozenset({1})
        case ast.Expr(value=ast.YieldFrom(value=val)): return _zero_one_seq_arities(val)
        case ast.If() as node:
            if isinstance(node.test, ast.Constant) and node.test.value is False and not node.orelse and _block_iter_arities(node.body) == frozenset({1}): return frozenset({0})
            if not _is_none_comparison(node.test): return frozenset()
            ta = _block_iter_arities(node.body)
            ea = _block_iter_arities(node.orelse) if node.orelse else frozenset({0})
            return ta | ea if ta and ea else frozenset()
    return frozenset()

def _is_none_dispatch_factory(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    has_none_if, return_calls = False, 0
    for ch in function_nodes(node):
        if isinstance(ch, ast.Return) and ch.value is not None:
            if isinstance(ch.value, ast.IfExp) and _is_none_comparison(ch.value.test) and isinstance(ch.value.body, ast.Call) and isinstance(ch.value.orelse, ast.Call): return True
            if isinstance(ch.value, ast.Call): return_calls += 1
        elif isinstance(ch, ast.If) and _is_none_comparison(ch.test): has_none_if = True
    return has_none_if and return_calls >= 2

def _resolved_annotation_base_symbol(annotation: ast.expr, import_aliases: Mapping[str, str], local_classes: frozenset[str], module_name: str) -> str:
    if not (name := ('.'.join(ch) if (ch := ExpressionReference.decoded(annotation).attribute_chain) else _annotation_text_fallback(annotation))): return ''
    if name in import_aliases: return import_aliases[name]
    head, dot, tail = name.partition('.')
    return f'{import_aliases[head]}.{tail}' if dot and head in import_aliases else f'{module_name}.{name}' if name in local_classes else ''

@dataclass(frozen=True)
class ZeroOneIterableClassInfo:
    symbol: str
    iter_arities: tuple[int, ...]
    has_domain_methods: bool
    none_factories: tuple[str, ...]
@dataclass(frozen=True)
class ZeroOneIterableModule:
    module_name: str
    classes: tuple[ZeroOneIterableClassInfo, ...]
    return_types: tuple[tuple[str, str], ...]

def _zero_one_iterable_class_family_collect(parsed_module: ParsedModule) -> list[ZeroOneIterableModule]:
    import_aliases = module_import_aliases(parsed_module)
    local_classes = frozenset((n.name for n in parsed_module.module.body if isinstance(n, ast.ClassDef)))
    classes: list[ZeroOneIterableClassInfo] = []
    for q, node, bindings in bound_classes(parsed_module):
        iter_arities: tuple[int, ...] = ()
        has_domain = False
        none_factories: list[str] = []
        for stmt in ast_within(node.body, FunctionDefinition):
            if (nm := stmt.name) == '__iter__':
                iter_arities = tuple(sorted(_block_iter_arities(eff))) if (eff := _effective_iter_statements(stmt.body)) else ()
            elif not (nm.startswith('__') and nm.endswith('__')):
                if bindings.decorated_by(stmt, (CLASS_METHOD_DECORATOR, STATIC_METHOD_DECORATOR)):
                    if _is_none_dispatch_factory(stmt):
                        none_factories.append(nm)
                elif not declares_abstract_stub(stmt, bindings):
                    has_domain = True
        if iter_arities or has_domain or none_factories:
            classes.append(ZeroOneIterableClassInfo(symbol=f'{parsed_module.module_name}.{q}', iter_arities=iter_arities, has_domain_methods=has_domain, none_factories=tuple(sorted(none_factories))))
    return_types = tuple(((f'{parsed_module.module_name}.{d.qualname}', t) for d in scoped_definitions(parsed_module) for ra in declared_annotations(d.node) if (t := _resolved_annotation_base_symbol(ra, import_aliases, local_classes, parsed_module.module_name))))
    return [ZeroOneIterableModule(module_name=parsed_module.module_name, classes=tuple(classes), return_types=return_types)]
ZeroOneIterableClassFamily = collected_family('ZeroOneIterableClassFamily', _zero_one_iterable_class_family_collect, item_type=ZeroOneIterableModule)

def _resolve_iterable_call(call: ast.Call, *, import_aliases: Mapping[str, str], local_symbols: frozenset[str], module_name: str, owner_qualname: str) -> tuple[str, str, str, str, str] | None:
    arg_display = ast.unparse(call.args[0]) if call.args else ast.unparse(call.keywords[0].value) if call.keywords else ''
    if (ch := (ref := ExpressionReference.decoded(call.func)).attribute_chain) is not None and len(ch) == 2:
        rn, an = ch
        return (f'{module_name}.{owner_qualname}.{an}', '', 'call', f'{rn}.{an}', arg_display) if rn in {'self', 'cls'} and owner_qualname else (import_aliases[rn], an, 'factory', f'{rn}.{an}', arg_display) if rn in import_aliases else (f'{module_name}.{rn}', an, 'factory', f'{rn}.{an}', arg_display) if rn in local_symbols else None
    if (cn := ref.identifier) is not None:
        if cn in import_aliases: return (import_aliases[cn], '', 'call', cn, arg_display)
        if cn in local_symbols: return (f'{module_name}.{cn}', '', 'call', cn, arg_display)
    return None

def _resolve_iter_target(expr: ast.AST, *, import_aliases: Mapping[str, str], local_symbols: frozenset[str], module_name: str, owner_qualname: str, local_bindings: Mapping[str, tuple[str, str, str, str, str]]=MappingProxyType({})) -> tuple[str, str, str, str, str] | None:
    if isinstance(expr, ast.Call): return _resolve_iterable_call(expr, import_aliases=import_aliases, local_symbols=local_symbols, module_name=module_name, owner_qualname=owner_qualname)
    return local_bindings.get(expr.id) if isinstance(expr, ast.Name) else None

def _iterated_absence_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    import_aliases = module_import_aliases(parsed_module)
    local_symbols = frozenset((n.name for n in parsed_module.module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))))
    for d in scoped_definitions(parsed_module):
        oq = d.qualname.rsplit('.', 1)[0] if isinstance(d.owner, ast.ClassDef) and '.' in d.qualname else ''
        bindings: dict[str, tuple[str, str, str, str, str]] = {}
        targets: list[tuple[int, ast.expr, str]] = []
        for ch in function_nodes(d.node):
            match ch:
                case ast.Assign(targets=[t], value=v) | ast.AnnAssign(target=t, value=ast.expr() as v):
                    if (vn := ExpressionReference.decoded(t).identifier) is not None and (m := _resolve_iter_target(v, import_aliases=import_aliases, local_symbols=local_symbols, module_name=parsed_module.module_name, owner_qualname=oq)) is not None:
                        bindings[vn] = m
                case ast.For() | ast.AsyncFor():
                    targets.append((ch.lineno, ch.iter, 'async for' if isinstance(ch, ast.AsyncFor) else 'for'))
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    targets.extend(((ch.lineno, g.iter, 'comprehension') for g in ch.generators))
        for lineno, iter_expr, loop_kind in targets:
            if (m := _resolve_iter_target(iter_expr, import_aliases=import_aliases, local_symbols=local_symbols, module_name=parsed_module.module_name, owner_qualname=oq, local_bindings=bindings)) is not None:
                csym, mname, ikind, display, arg_display = m
                yield RestatingSite(parsed_module.file_path, lineno, d.qualname, f'{display}:{arg_display}' if arg_display else display, (csym, mname, ikind, display, loop_kind))
IteratedAbsenceSiteFamily = site_family('IteratedAbsenceSiteFamily', _iterated_absence_site_family_sites, focused_report_local_only=True, presence_only=True)
