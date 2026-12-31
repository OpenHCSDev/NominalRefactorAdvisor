from __future__ import annotations
import ast
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

def capture_names(node: ast.ExceptHandler | ast.MatchAs | ast.MatchStar | ast.MatchMapping) -> tuple[str, ...]:
    match node:
        case ast.ExceptHandler(name=str() as name) | ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name) | ast.MatchMapping(rest=str() as name): return (name,)
    return ()

def declared_annotations(node: ast.AST) -> tuple[ast.expr, ...]:
    match node:
        case ast.arg(annotation=ast.expr() as annotation) | ast.AnnAssign(annotation=ast.expr() as annotation) | ast.FunctionDef(returns=ast.expr() as annotation) | ast.AsyncFunctionDef(returns=ast.expr() as annotation):
            return (annotation,)
    return ()

def declared_type_expressions(node: ast.AST) -> tuple[ast.expr, ...]:
    match node:
        case ast.TypeAlias(value=ast.expr() as value): return (value,)
        case ast.type_param(): return tuple((value for _name, value in ast.iter_fields(node) if isinstance(value, ast.expr)))
    return declared_annotations(node)

@dataclass(frozen=True)
class AnnotatedParameter:
    node: ast.arg
    annotation: ast.expr
    arg = AliasProperty[str]('node.arg')

@dataclass(frozen=True)
class ParameterAnnotations:
    annotated: tuple[AnnotatedParameter, ...]
    unannotated: tuple[ast.arg, ...]
    @classmethod
    def of(cls, parameters: Iterable[ast.arg]) -> ParameterAnnotations:
        annotated: list[AnnotatedParameter] = []
        unannotated: list[ast.arg] = []
        for parameter in parameters:
            match parameter:
                case ast.arg(annotation=ast.expr() as annotation): annotated.append(AnnotatedParameter(parameter, annotation))
                case _: unannotated.append(parameter)
        return cls(tuple(annotated), tuple(unannotated))

def variadic_parameters(arguments: ast.arguments) -> tuple[ast.arg, ...]:
    match arguments:
        case ast.arguments(vararg=ast.arg() as vararg, kwarg=ast.arg() as kwarg): return (vararg, kwarg)
        case ast.arguments(vararg=ast.arg() as only) | ast.arguments(kwarg=ast.arg() as only): return (only,)
    return ()

def vararg_parameters(arguments: ast.arguments) -> tuple[ast.arg, ...]:
    match arguments:
        case ast.arguments(vararg=ast.arg() as vararg): return (vararg,)
    return ()

def kwarg_parameters(arguments: ast.arguments) -> tuple[ast.arg, ...]:
    match arguments:
        case ast.arguments(kwarg=ast.arg() as kwarg): return (kwarg,)
    return ()

def alias_names(node: ast.alias) -> tuple[str, ...]:
    match node:
        case ast.alias(asname=str() as asname): return (asname,)
    return ()

def optional_values(node: ast.Return | ast.AnnAssign | ast.Yield) -> tuple[ast.expr, ...]:
    match node:
        case ast.Return(value=ast.expr() as value) | ast.AnnAssign(value=ast.expr() as value) | ast.Yield(value=ast.expr() as value): return (value,)
    return ()

def import_modules(node: ast.ImportFrom) -> tuple[str, ...]:
    match node:
        case ast.ImportFrom(module=str() as module): return (module,)
    return ()

def exception_types(node: ast.ExceptHandler) -> tuple[ast.expr, ...]:
    match node:
        case ast.ExceptHandler(type=ast.expr() as exception_type): return (exception_type,)
    return ()

def match_guards(node: ast.match_case) -> tuple[ast.expr, ...]:
    match node:
        case ast.match_case(guard=ast.expr() as guard): return (guard,)
    return ()

def match_patterns(node: ast.MatchAs) -> tuple[ast.pattern, ...]:
    match node:
        case ast.MatchAs(pattern=ast.pattern() as pattern): return (pattern,)
    return ()

PositionedAstNode = ast.stmt | ast.expr | ast.Slice | ast.excepthandler | ast.arg | ast.keyword | ast.alias | ast.pattern | ast.type_param

def end_line_numbers(node: PositionedAstNode) -> tuple[int, ...]:
    match node.end_lineno:
        case int() as end_line: return (end_line,)
    return ()

def end_column_offsets(node: PositionedAstNode) -> tuple[int, ...]:
    match node.end_col_offset:
        case int() as end_col: return (end_col,)
    return ()

TypeParameterDefinition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | ast.TypeAlias

class TypeParameterSyntax:
    def names(self, node: TypeParameterDefinition) -> tuple[str, ...]: return tuple((self.name(parameter) for parameter in node.type_params))
    @staticmethod
    def name(parameter: ast.type_param) -> str:
        match parameter:
            case ast.TypeVar(name=name) | ast.ParamSpec(name=name) | ast.TypeVarTuple(name=name): return name
        raise TypeError(f'unknown type parameter syntax {type(parameter).__name__}')
    def expressions(self, node: TypeParameterDefinition) -> tuple[ast.expr, ...]: return tuple((expression for parameter in node.type_params for expression in ast.iter_child_nodes(parameter) if isinstance(expression, ast.expr)))

TYPE_PARAMETERS = TypeParameterSyntax()

_SUITE_CONTAINER_FIELDS: frozenset[str] = frozenset(('body', 'orelse', 'finalbody', 'handlers', 'cases'))


def iter_suite_nodes(body: Sequence[ast.stmt]) -> Iterator[ast.AST]:
    """Yield statement-suite AST nodes without descending into expression subtrees."""
    stack: list[Sequence[ast.AST]] = [body]
    while stack:
        for node in stack.pop():
            yield node
            for field_name, field_value in ast.iter_fields(node):
                if field_name in _SUITE_CONTAINER_FIELDS and field_value:
                    stack.append(field_value)


def statement_start_line(statement: ast.stmt) -> int: return statement.lineno if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) else min((*tuple((decorator.lineno for decorator in statement.decorator_list if decorator.lineno)), statement.lineno))

__all__ = ('TYPE_PARAMETERS', 'TypeParameterDefinition', 'TypeParameterSyntax', 'AnnotatedParameter', 'ParameterAnnotations', 'alias_names', 'capture_names', 'declared_annotations', 'end_column_offsets', 'end_line_numbers', 'exception_types', 'import_modules', 'iter_suite_nodes', 'kwarg_parameters', 'match_guards', 'match_patterns', 'optional_values', 'statement_start_line', 'vararg_parameters', 'variadic_parameters')
