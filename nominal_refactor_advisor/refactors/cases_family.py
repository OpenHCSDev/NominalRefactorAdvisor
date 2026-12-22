from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
import ast
import builtins
import operator
import textwrap
import tokenize
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, match_patterns, variadic_parameters
from nominal_refactor_advisor.ast_tools import AstParentIndex, ParsedModule, PythonSourcePathPolicy
from nominal_refactor_advisor.class_index import CLASS_METHOD_DECORATOR, ModuleNominalBindingAuthority, ModuleNominalBindingSnapshot, PROPERTY_DECORATOR, STATIC_METHOD_DECORATOR
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.descent import Answers, Cases, EnumDeclaration, Member, MethodName, ModuleNames, PreparedEnumRewrite, Question, Rewrite, TailName
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty

BOOLEAN_CALLS = frozenset((*BuiltinCallName.type_test_names(), BuiltinCallName.BOOL, BuiltinCallName.CALLABLE, BuiltinCallName.HASATTR))
CallbackName = declare_member('CallbackName', (Question,), prompt=ConstantProperty[str]('parameter name for the fall-through the family calls back'))
UNKNOWN = object()
ENUM_BODY_STATEMENT_UNMODELED = 'enum body statement is neither member, field, nor method'
ENUM_METHOD_DECORATORS = (PROPERTY_DECORATOR, CLASS_METHOD_DECORATOR, STATIC_METHOD_DECORATOR)
TYPE_WRAPPERS = frozenset({'Annotated', 'ClassVar', 'Final', 'Literal', 'Optional', 'Union', 'None'})
CONTAINERS = frozenset({'tuple', 'list', 'set', 'frozenset', 'Sequence', 'Iterable', 'Collection'})

_COMPARE_APPLY: dict[type[ast.cmpop], Callable[[object, object], object]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,  # type: ignore[operator]
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
}
_COMPARE_INVERSE: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}


def _eval_compare_op(op: ast.cmpop, left: object, right: object) -> object:
    op_type = type(op)
    if op_type in (ast.Is, ast.IsNot) and not all(v is None or isinstance(v, bool) for v in (left, right)):
        return UNKNOWN
    try:
        return _COMPARE_APPLY[op_type](left, right)
    except TypeError:
        return UNKNOWN


def handback(module: ParsedModule, node: ast.AST, reason: str, need: NeededInput=NeededInput.OPERATION) -> NeedsInput:
    return NeedsInput(f'handback: {module.file_path}:{node.lineno}: {reason}', need)


def body_without_docstring(statements: list[ast.stmt]) -> list[ast.stmt]:
    return statements[1:] if statements and isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant) and isinstance(statements[0].value.value, str) else statements


def docstring(statements: list[ast.stmt]) -> ast.Expr | None:
    return None if body_without_docstring(statements) is statements else first if isinstance((first := statements[0]), ast.Expr) else None


def class_bindings(module: ParsedModule, node: ast.ClassDef) -> ModuleNominalBindingSnapshot:
    return ModuleNominalBindingAuthority(module).snapshot_before(node.lineno)


def is_name(node: ast.AST | None, names: Iterable[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in set(names)


def loaded_names(nodes: Iterable[ast.AST]) -> frozenset[str]:
    return frozenset(n.id for root in nodes for n in ast.walk(root) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))


def stored_names(nodes: Iterable[ast.AST]) -> frozenset[str]:
    return frozenset(n.id for root in nodes for n in ast.walk(root) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store | ast.Del))


def module_bound_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in module.body:
        if isinstance(stmt, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Import | ast.ImportFrom):
            names.update(ImportBoundNameProjection(stmt).names())
        elif isinstance(stmt, ast.If):
            names.update(module_bound_names(ast.Module(stmt.body, [])))
        else:
            names.update(stored_names([stmt]))
    return frozenset(names)


def literal_constant(value: object) -> bool:
    return value is None or isinstance(value, bool | int | float | str)


def literal_value(expression: ast.expr) -> object:
    try:
        value = ast.literal_eval(expression)
    except ValueError:
        return UNKNOWN
    return value if literal_constant(value) else UNKNOWN


def negated(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Constant):
        return ast.Constant(not node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and (inverse := _COMPARE_INVERSE.get(type(node.ops[0]))) is not None:
        return ast.Compare(node.left, [inverse()], list(node.comparators))
    return ast.UnaryOp(ast.Not(), node)


def rebuilt(node: ast.AST, renames: dict[int, str]) -> ast.AST:
    if id(node) in renames:
        return ast.parse(renames[id(node)], mode='eval').body
    fields: dict[str, object] = {}
    for name, value in ast.iter_fields(node):
        if isinstance(value, list):
            fields[name] = [rebuilt(item, renames) if isinstance(item, ast.AST) else item for item in value]
        elif isinstance(value, ast.AST):
            fields[name] = rebuilt(value, renames)
        else:
            fields[name] = value
    return type(node)(**fields)


def plain_lambda(node: ast.expr) -> bool:
    return isinstance(node, ast.Lambda) and not node.args.posonlyargs and not variadic_parameters(node.args) and not node.args.kwonlyargs and not node.args.defaults and not any(isinstance(part, ast.Lambda | ast.NamedExpr | ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) for part in ast.walk(node.body))


def applied(function: ast.Lambda, arguments: list[str]) -> str:
    bound = dict(zip((p.arg for p in function.args.args), arguments))
    body = rebuilt(function.body, {id(n): bound[n.id] for n in ast.walk(function.body) if isinstance(n, ast.Name) and n.id in bound})
    assert isinstance(body, ast.expr)
    source = ast.unparse(body)
    return source if isinstance(body, ast.Name | ast.Attribute | ast.Call | ast.Constant | ast.Subscript) else f'({source})'


def is_boolean(node: ast.expr, boolean_names: frozenset[str]) -> bool:
    if isinstance(node, ast.Compare) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
        return True
    if isinstance(node, ast.Constant):
        return isinstance(node.value, bool)
    if isinstance(node, ast.BoolOp):
        return all(is_boolean(v, boolean_names) for v in node.values)
    if isinstance(node, ast.Name):
        return node.id in boolean_names
    return isinstance(node, ast.Call) and is_name(node.func, BOOLEAN_CALLS)


def type_positions(annotation: ast.expr) -> Iterator[ast.AST]:
    pending: list[ast.AST] = [annotation]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, ast.Subscript) and (is_name(node.value, ['Annotated']) or (isinstance(node.value, ast.Attribute) and node.value.attr == 'Annotated')) and isinstance(node.slice, ast.Tuple) and node.slice.elts:
            pending.extend((node.value, node.slice.elts[0]))
        else:
            pending.extend(ast.iter_child_nodes(node))


def member_type(root: str, source: str) -> str:
    tree = ast.parse(source, mode='eval')
    geom = SourceTextGeometry(source)
    parents = AstParentIndex.of(tree).parent_by_node
    replacements: list[tuple[int, int, str]] = []
    for part in type_positions(tree.body):
        if is_name(part, [root]):
            if isinstance((parent := parents.get(part)), ast.Subscript) and is_name(parent.value, ['type']):
                continue
            replacements.append((*geom.required_node_offsets(part), f'type[{root}]'))
        elif isinstance(part, ast.Constant) and isinstance(part.value, str) and (inner := member_type(root, part.value)) != part.value:
            replacements.append((*geom.required_node_offsets(part), f'"{inner}"'))
    for start, end, text in sorted(replacements, reverse=True):
        source = source[:start] + text + source[end:]
    return source


def indented(lines: list[str], prefix: str='    ') -> list[str]:
    return [f'{prefix}{line}' if line else line for line in lines]


def outermost(root: ast.AST, renames: dict[int, str]) -> Iterator[ast.AST]:
    pending = [root]
    while pending:
        if id((node := pending.pop())) in renames:
            yield node
            continue
        pending.extend(ast.iter_child_nodes(node))


@dataclass
class Folding:
    module: ParsedModule
    rewrite: Rewrite
    literal: Callable[[ast.AST], object]
    renames: dict[int, str]
    boolean_names: frozenset[str]
    def expression(self, node: ast.expr) -> ast.expr:
        return copy if isinstance((copy := rebuilt(node, self.renames)), ast.expr) else node
    def decides(self, node: ast.AST) -> bool:
        return any(self.literal(part) is not UNKNOWN for part in ast.walk(node))
    def value(self, node: ast.expr) -> ast.expr:
        if (known := self.literal(node)) is not UNKNOWN and literal_constant(known):
            return ast.Constant(known)
        return self.compare(node) if isinstance(node, ast.Compare) else self.expression(node)
    def truth(self, node: ast.expr) -> ast.expr:
        if (known := self.literal(node)) is not UNKNOWN:
            return ast.Constant(bool(known))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return negated(self.truth(node.operand))
        if isinstance(node, ast.BoolOp):
            conjunction = isinstance(node.op, ast.And)
            parts: list[ast.expr] = []
            for value in node.values:
                if isinstance((part := self.truth(value)), ast.Constant):
                    if bool(part.value) != conjunction:
                        return ast.Constant(not conjunction)
                    continue
                parts.append(part)
            return ast.Constant(conjunction) if not parts else parts[0] if len(parts) == 1 else ast.BoolOp(type(node.op)(), parts)
        return self.compare(node) if isinstance(node, ast.Compare) else self.expression(node)
    def compare(self, node: ast.Compare) -> ast.expr:
        operands = [self.value(node.left), *map(self.value, node.comparators)]
        if all(isinstance(o, ast.Constant) for o in operands) and (known := self.evaluated_chain([o.value for o in operands if isinstance(o, ast.Constant)], node.ops)) is not UNKNOWN:
            return ast.Constant(bool(known))
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Is | ast.IsNot | ast.Eq | ast.NotEq):
            left, right = operands
            for constant, other in ((left, right), (right, left)):
                if isinstance(constant, ast.Constant) and isinstance(constant.value, bool) and is_boolean(other, self.boolean_names):
                    return other if isinstance(node.ops[0], ast.Is | ast.Eq) == constant.value else negated(other)
        return ast.Compare(operands[0], list(node.ops), operands[1:])
    @staticmethod
    def evaluated_chain(values: list[object], ops: list[ast.cmpop]) -> object:
        for left, op, right in zip(values, ops, values[1:]):
            if (result := _eval_compare_op(op, left, right)) is UNKNOWN:
                return UNKNOWN
            if not result:
                return False
        return True
    def block(self, statements: list[ast.stmt]) -> tuple[list[str], bool]:
        lines: list[str] = []
        for stmt in statements:
            emitted, ends = self.statement(stmt)
            lines.extend(emitted)
            if ends:
                return (lines, True)
        return (lines, False)
    def statement(self, statement: ast.stmt) -> tuple[list[str], bool]:
        if isinstance(statement, ast.If) and self.decides(statement):
            return self.chain(statement, 'if')
        if isinstance(statement, ast.Expr) and id(statement.value) in self.renames and literal_value(ast.parse(self.renames[id(statement.value)], mode='eval').body) is not UNKNOWN:
            return ([], False)
        return (self.rewrite.statements_source(self.module, [statement], [(node, self.renames[id(node)]) for node in outermost(statement, self.renames)]).rstrip('\n').split('\n'), isinstance(statement, ast.Return | ast.Raise))
    def chain(self, statement: ast.If, keyword: str) -> tuple[list[str], bool]:
        if isinstance((test := self.truth(statement.test)), ast.Constant):
            chosen = statement.body if test.value else statement.orelse
            if not test.value and len(chosen) == 1 and isinstance(chosen[0], ast.If):
                return self.chain(chosen[0], keyword)
            if keyword == 'if':
                return self.block(chosen)
            lines, ends = self.block(chosen)
            return (['else:', *indented(lines)], ends) if lines else ([], False)
        body, body_ends = self.block(statement.body)
        lines = [f'{keyword} {ast.unparse(test)}:', *indented(body or ['pass'])]
        if not statement.orelse:
            return (lines, False)
        if len(statement.orelse) == 1 and isinstance(statement.orelse[0], ast.If):
            rest, rest_ends = self.chain(statement.orelse[0], 'elif')
            return (lines + rest, body_ends and rest_ends)
        orelse, orelse_ends = self.block(statement.orelse)
        return (lines, False) if not orelse else (lines + ['else:', *indented(orelse)], body_ends and orelse_ends)


def argument_source(name: str, annotation: ast.expr | None, default: ast.expr | None, annotation_text: Callable[[ast.expr], str], default_text: Callable[[ast.expr], str]) -> str:
    if annotation is None:
        return name if default is None else f'{name}={default_text(default)}'
    source = f'{name}: {annotation_text(annotation)}'
    return source if default is None else f'{source} = {default_text(default)}'


def parameter_sources(arguments: ast.arguments, first: str | None, annotation_text: Callable[[ast.expr], str], default_text: Callable[[ast.expr], str]) -> list[str]:
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
    sources: list[str] = []
    for index, (argument, default) in enumerate(zip(positional, defaults)):
        sources.append(argument_source(first if index == 0 and first is not None else argument.arg, argument.annotation, default, annotation_text, default_text))
        if index + 1 == len(arguments.posonlyargs):
            sources.append('/')
    if arguments.vararg is not None:
        sources.append('*' + argument_source(arguments.vararg.arg, arguments.vararg.annotation, None, annotation_text, default_text))
    elif arguments.kwonlyargs:
        sources.append('*')
    sources.extend(argument_source(arg.arg, arg.annotation, kw_default, annotation_text, default_text) for arg, kw_default in zip(arguments.kwonlyargs, arguments.kw_defaults))
    if arguments.kwarg is not None:
        sources.append('**' + argument_source(arguments.kwarg.arg, arguments.kwarg.annotation, None, annotation_text, default_text))
    return sources


def segment(module: ParsedModule, node: ast.expr) -> str:
    return found if (found := ast.get_source_segment(module.source, node)) is not None and '\n' not in found else ast.unparse(node)


def signature(name: str, parameters: list[str], returns: str | None, indent: str, line_length: int) -> list[str]:
    suffix = '' if returns is None else f' -> {returns}'
    line = f"def {name}({', '.join(parameters)}){suffix}:"
    return [line] if len(indent) + len(line) <= line_length else [f'def {name}(', *(f'    {p},' for p in parameters), f'){suffix}:']


def header_end(source: str, start: int) -> int:
    depth = 0
    lines = source[start:].splitlines(keepends=True)
    line_offsets = [0]
    for line in lines:
        line_offsets.append(line_offsets[-1] + len(line))
    for token in tokenize.generate_tokens(iter(lines).__next__):
        if token.type == tokenize.OP:
            if token.string in '([{':
                depth += 1
            elif token.string in ')]}':
                depth -= 1
            elif token.string == ':' and depth == 0:
                row, column = token.end
                return start + line_offsets[row - 1] + column
    raise ValueError('def header has no closing colon')


def authored_header(module: ParsedModule, function: ast.FunctionDef, first: str | None, annotation_text: Callable[[ast.expr], str]) -> list[str]:
    geometry = SourceTextGeometry(module.source)
    start = geometry.required_node_offsets(function)[0]
    arguments = function.args
    receiver = None if first is None else next(iter([*arguments.posonlyargs, *arguments.args]), None)
    renamed = [] if receiver is None or receiver.arg == first else [SourceTextSpanReplacement.from_offsets(geometry.required_node_offsets(receiver)[0], geometry.required_node_offsets(receiver)[0] + len(receiver.arg), replacement_source=first)]
    annotations = [ann for ann in (*(arg.annotation for arg in (*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg) if arg is not None), function.returns) if ann is not None]
    retyped = [SourceTextSpanReplacement.from_offsets(*geometry.required_node_offsets(ann), replacement_source=annotation_text(ann)) for ann in annotations if annotation_text(ann) != segment(module, ann)]
    head, *rest = geometry.source_with_replacements_in_span(start, header_end(module.source, start), [*renamed, *retyped]).split('\n')
    indent = ' ' * function.col_offset
    return [head, *(line.removeprefix(indent) for line in rest)]


Datum = declare_record('Datum', [('name', 'str'), ('annotation', 'str | None'), ('stored', 'str')])


@dataclass
class MethodBodies:
    name: str
    header: list[str]
    bodies: dict[str, list[str]]
    generic: list[str] | None
    docstring: list[str] = field(default_factory=list)
    def root_body(self, members: tuple[Member, ...]) -> list[str]:
        counts = Counter(tuple(self.bodies[m.name]) for m in members)
        most = max(counts.values())
        root = next(self.bodies[m.name] for m in members if counts[tuple(self.bodies[m.name])] == most)
        return self.generic if self.generic is not None and any(count > 1 for body, count in counts.items() if list(body) != root) else root
    def override(self, member: Member, members: tuple[Member, ...]) -> list[str] | None:
        root = self.root_body(members)
        body = self.bodies[member.name]
        return None if root is self.generic or body == root else body
    def source(self, body: list[str], with_docstring: bool) -> list[str]:
        return indented([*self.header, *indented([*(self.docstring if with_docstring else []), *(body or ['pass'])])])


CaseModel = declare_record('CaseModel', [('enum', 'EnumDeclaration'), ('declared', 'DeclaredRoot'), ('data', 'list[Datum]'), ('expressions', 'dict[str, dict[str, ast.expr]]'), ('literals', 'dict[str, dict[str, object]]'), ('folded', 'dict[str, str | None]'), ('forwarded', 'dict[str, str]'), ('called', 'frozenset[str]'), ('inlined', 'dict[str, dict[str, ast.Lambda]]', field(default_factory=dict))], frozen=False, namespace={'class_names': cached_property(lambda self: {m.name: m.class_name for m in self.enum.members}), 'decided_names': property(lambda self: frozenset(name for name in (*(d.name for d in self.data), *self.folded) if all(name in self.literals[m.name] for m in self.enum.members))), 'decided_reads': property(lambda self: (decided := self.decided_names) | {stored for stored, name in self.forwarded.items() if name in decided}), 'attribute_name': lambda self, attribute: self.forwarded.get(attribute, attribute)})


def _collect_member_refs(node: ast.AST, class_names: dict[str, str], prefixes: frozenset[str]) -> frozenset[str] | None:
    elements = node.elts if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else [node] if isinstance(node, ast.Attribute) else None
    if not elements:
        return None
    names: list[str] = []
    for element in elements:
        if not (isinstance(element, ast.Attribute) and is_name(element.value, prefixes) and element.attr in class_names):
            return None
        names.append(element.attr)
    return frozenset(names)


def _match_held_member_compare(node: ast.AST, receiver: str, held: set[str] | frozenset[str], model: CaseModel, enum_names: frozenset[str]) -> tuple[str, frozenset[str], bool] | None:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    op = node.ops[0]
    if not isinstance(op, (ast.Is, ast.Eq, ast.In, ast.IsNot, ast.NotEq, ast.NotIn)):
        return None
    is_neg = isinstance(op, (ast.IsNot, ast.NotEq, ast.NotIn))
    is_mem = isinstance(op, (ast.In, ast.NotIn))
    if isinstance(node.left, ast.Attribute) and is_name(node.left.value, [receiver]) and node.left.attr in held:
        if (members := _collect_member_refs(node.comparators[0], model.class_names, enum_names)) is not None:
            return (node.left.attr, members, is_neg)
        return None
    if not is_mem and isinstance((right := node.comparators[0]), ast.Attribute) and is_name(right.value, [receiver]) and right.attr in held and (members := _collect_member_refs(node.left, model.class_names, enum_names)) is not None:
        return (right.attr, members, is_neg)
    return None


class CasesFamily(Cases):
    def admitted(self, enum: EnumDeclaration) -> EnumDeclaration:
        return enum
    def claims(self, snapshot: CodemodSourceSnapshot) -> tuple[AuthorityClaim, ...]:
        enum = self.enum(snapshot)
        return (AuthorityClaim(claimed_symbol=enum.name, authority_kind=SemanticAuthorityKind.CLASS_FAMILY, file_path=enum.module.file_path, qualname=enum.name),)
    def prepare_enum_rewrite(self, snapshot: CodemodSourceSnapshot, enum: EnumDeclaration) -> PreparedEnumRewrite:
        model = self.model(enum, snapshot)
        def apply(rewrite: Rewrite, aliases: dict[ParsedModule, ModuleNames]) -> None:
            answer = Answers(self.names)
            self.require_free_class_names(model)
            base = self.root_base(model)
            methods = [self.method(model, rewrite, fn) for fn in enum.methods]
            handled: set[int] = {id(node) for node in ast.walk(enum.node)}
            for site in self.sites(snapshot, model, aliases, answer):
                methods.append(site.install(self, model, rewrite, answer, handled))
            rewrite.replace(enum.module, enum.node, self.family_source(model, rewrite, methods, base))
            for module, names in aliases.items():
                self.rewrite_reads(rewrite, module, names, model, handled)
            ValueReads(model, snapshot, aliases).rewrite(rewrite, handled)
            self.rewrite_called(rewrite, snapshot, model, handled)
            answer.require_complete()
            if self.imported_root(model) is None:
                rewrite.ensure_import(enum.module, model.declared.module, (model.declared.name,))
        return PreparedEnumRewrite.on_enum(enum, apply)
    @staticmethod
    def imported_root(model: CaseModel) -> str | None:
        module, declared = model.enum.module, model.declared
        if module.module_name == declared.module:
            return declared.name
        for stmt in module.module.body:
            if not isinstance(stmt, ast.ImportFrom):
                continue
            source = module.module_path_identity.resolve_import_from_module(imported_module=stmt.module, level=stmt.level)
            for alias in stmt.names:
                if source == declared.module and alias.name == declared.name:
                    return ImportBoundNameProjection(stmt).alias_bound_name(alias)
        return None
    def root_base(self, model: CaseModel) -> str:
        if (local := self.imported_root(model)) is not None:
            return local
        if model.declared.name in module_bound_names(model.enum.module.module):
            raise handback(model.enum.module, model.enum.node, f'{model.declared.name}, the declared family root, is already bound here')
        return model.declared.name
    def model(self, enum: EnumDeclaration, snapshot: CodemodSourceSnapshot) -> CaseModel:
        module = enum.module
        declared = DeclaredRoot.declared_for(Path(module.file_path))
        if enum.node.decorator_list or enum.node.keywords:
            raise handback(module, enum.node, f'enum {enum.name} is decorated or takes class keywords')
        for stmt in body_without_docstring(enum.node.body):
            if isinstance(stmt, ast.AsyncFunctionDef):
                raise handback(module, stmt, 'async enum method; no family form derived')
            if not isinstance(stmt, ast.Assign | ast.AnnAssign | ast.FunctionDef):
                raise handback(module, stmt, ENUM_BODY_STATEMENT_UNMODELED)
            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                raise handback(module, stmt, ENUM_BODY_STATEMENT_UNMODELED)
            if isinstance(stmt, ast.Assign) and not all(isinstance(arg, ast.expr) for m in enum.members for arg in m.arguments):
                raise handback(module, stmt, 'enum member is not a value tuple')
        data, expressions = self.data(enum, declared)
        literals = {m.name: {k: v for k, e in expressions[m.name].items() if (v := literal_value(e)) is not UNKNOWN} for m in enum.members}
        forwarded = self.forwarded(enum, data)
        if declared.value != 'value':
            if 'value' in forwarded:
                raise handback(module, enum.node, f"property {forwarded['value']} forwards value, which {declared.name} carries as {declared.value}")
            forwarded['value'] = declared.value
        data = [Datum(forwarded.get(d.stored, d.name), d.annotation, d.stored) for d in data]
        for m in enum.members:
            literals[m.name] = {forwarded.get(k, k): v for k, v in literals[m.name].items()}
        model = CaseModel(enum, declared, data, expressions, literals, {}, forwarded, frozenset())
        self.fold_properties(model)
        model.called = frozenset(fn.name for fn in enum.properties if fn.name not in model.folded and fn.name not in forwarded.values())
        model.inlined = self.inlined(model, snapshot)
        model.data = [d for d in model.data if d.name not in model.inlined]
        return model
    @staticmethod
    def inlined(model: CaseModel, snapshot: CodemodSourceSnapshot) -> dict[str, dict[str, ast.Lambda]]:
        enum_nodes = {id(node) for node in ast.walk(model.enum.node)}
        inlined: dict[str, dict[str, ast.Lambda]] = {}
        for datum in model.data:
            functions = {m.name: model.expressions[m.name][datum.stored] for m in model.enum.members}
            if not all(map(plain_lambda, functions.values())):
                continue
            lambdas = {name: fn for name, fn in functions.items() if isinstance(fn, ast.Lambda)}
            if len((arities := {len(fn.args.args) for fn in lambdas.values()})) != 1:
                continue
            arity = arities.pop()
            names = {datum.name, datum.stored}
            if all(id(node) in enum_nodes and (not isinstance(node.ctx, ast.Load) or (isinstance(parent, ast.Call) and parent.func is node and len(parent.args) == arity and not parent.keywords and not any(isinstance(a, ast.Starred) for a in parent.args))) for mod in snapshot.parsed_modules for parent in ast.walk(mod.module) for node in ast.iter_child_nodes(parent) if isinstance(node, ast.Attribute) and node.attr in names):
                inlined[datum.name] = lambdas
        return inlined
    def data(self, enum: EnumDeclaration, declared: DeclaredRoot) -> tuple[list[Datum], dict[str, dict[str, ast.expr]]]:
        module = enum.module
        for member in enum.members:
            if not (member.arguments and isinstance(member.arguments[0], ast.Constant) and isinstance(member.arguments[0].value, str)):
                raise handback(module, member.node, f"member {member.name}'s value is not a string literal; {declared.name} carries a str {declared.value}")
        annotations = {s.target.id: ast.unparse(s.annotation) for s in enum.node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
        if (new := enum.new) is None:
            if not all(len(m.arguments) == 1 for m in enum.members):
                raise handback(module, enum.node, 'tuple members without __new__')
            return ([Datum('value', 'str', 'value')], {m.name: {'value': m.arguments[0]} for m in enum.members})
        body = new.body
        parameters = [arg.arg for arg in new.args.args[1:]]
        if not (len(body) >= 2 and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1 and isinstance(body[0].targets[0], ast.Name) and isinstance(body[-1], ast.Return) and is_name(body[-1].value, [body[0].targets[0].id])):
            raise handback(module, new, '__new__ is not create, store fields, return')
        created = body[0].targets[0].id
        stores: dict[str, str] = {}
        for stmt in body[1:-1]:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Attribute) and is_name(stmt.targets[0].value, [created]) and is_name(stmt.value, parameters) and isinstance(stmt.value, ast.Name)):
                raise handback(module, stmt, '__new__ statement does not store one parameter')
            stores[stmt.value.id] = stmt.targets[0].attr
        if set(stores) != set(parameters) or '_value_' not in stores.values():
            raise handback(module, new, '__new__ does not store every parameter once, value included')
        if parameters[0] != (value_param := next(k for k, v in stores.items() if v == '_value_')):
            raise handback(module, new, "the member value is not __new__'s first parameter")
        ann_by_param = {arg.arg: next((ast.unparse(a) for a in declared_annotations(arg)), None) for arg in new.args.args[1:]}
        data = [Datum('value', ann_by_param[value_param], 'value'), *(Datum(stores[p], annotations.get(stores[p], ann_by_param[p]), stores[p]) for p in parameters[1:])]
        expressions: dict[str, dict[str, ast.expr]] = {}
        for member in enum.members:
            fields = dict(member.fields)
            values: dict[str, ast.expr] = {'value': member.arguments[0]}
            for param in parameters[1:]:
                if (expr := fields[param]) is None:
                    raise handback(module, member.node, f'member {member.name} leaves {param} unset')
                values[stores[param]] = expr
            expressions[member.name] = values
        return (data, expressions)
    @staticmethod
    def forwarded(enum: EnumDeclaration, data: list[Datum]) -> dict[str, str]:
        stored = {d.stored for d in data}
        forwarded: dict[str, str] = {}
        for fn in enum.properties:
            if len((body := body_without_docstring(fn.body))) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Attribute) and is_name(body[0].value.value, [fn.args.args[0].arg]) and body[0].value.attr in stored and body[0].value.attr not in forwarded:
                forwarded[body[0].value.attr] = fn.name
        return forwarded
    def fold_properties(self, model: CaseModel) -> None:
        pending: dict[ast.FunctionDef | ast.AsyncFunctionDef, ast.expr] = {}
        for fn in model.enum.properties:
            if fn.name not in model.forwarded.values() and len((body := body_without_docstring(fn.body))) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
                pending[fn] = body[0].value
        progressed = True
        while progressed:
            progressed = False
            for fn, returned_val in list(pending.items()):
                receiver = fn.args.args[0].arg
                values = {m.name: self.evaluated(model, m, receiver, returned_val) for m in model.enum.members}
                if any(v is UNKNOWN for v in values.values()):
                    continue
                for member_name, value in values.items():
                    model.literals[member_name][fn.name] = value
                model.folded[fn.name] = None if fn.returns is None else ast.unparse(fn.returns)
                del pending[fn]
                progressed = True
    def evaluated(self, model: CaseModel, member: Member, receiver: str, node: ast.expr) -> object:
        if (known := self.member_literal(model, member, receiver, node)) is not UNKNOWN:
            return known
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return UNKNOWN if (inner := self.evaluated(model, member, receiver, node.operand)) is UNKNOWN else not inner
        if isinstance(node, ast.BoolOp):
            result: object = UNKNOWN
            for value in node.values:
                if (result := self.evaluated(model, member, receiver, value)) is UNKNOWN:
                    return UNKNOWN
                if bool(result) != isinstance(node.op, ast.And):
                    return result
            return result
        if isinstance(node, ast.Compare):
            values = [self.evaluated(model, member, receiver, operand) for operand in (node.left, *node.comparators)]
            return UNKNOWN if any(v is UNKNOWN for v in values) else Folding.evaluated_chain(values, node.ops)
        return UNKNOWN
    def member_literal(self, model: CaseModel, member: Member, receiver: str, node: ast.AST) -> object:
        if isinstance(node, ast.Attribute) and is_name(node.value, [receiver]) and isinstance(node.ctx, ast.Load):
            return model.literals[member.name].get(model.attribute_name(node.attr), UNKNOWN)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and is_name(node.left, [receiver]):
            if (members := _collect_member_refs(node.comparators[0], model.class_names, frozenset((model.enum.name, receiver, 'cls')))) is None:
                return UNKNOWN
            if isinstance(node.ops[0], ast.Is | ast.Eq | ast.In):
                return member.name in members
            if isinstance(node.ops[0], ast.IsNot | ast.NotEq | ast.NotIn):
                return member.name not in members
        return UNKNOWN
    @staticmethod
    def require_free_class_names(model: CaseModel) -> None:
        bound = module_bound_names(model.enum.module.module)
        for member in model.enum.members:
            if member.class_name in bound:
                raise handback(model.enum.module, member.node, f"{member.class_name} is already bound in the enum's module")
    def method(self, model: CaseModel, rewrite: Rewrite, function: ast.FunctionDef | ast.AsyncFunctionDef) -> MethodBodies | None:
        module = model.enum.module
        if not isinstance(function, ast.FunctionDef):
            raise handback(module, function, 'async enum method')
        references = class_bindings(module, model.enum.node).decorator_references(function)
        decorators = tuple(identity for ref in references for identity in ENUM_METHOD_DECORATORS if ref.has_bound_name(identity))
        if function.name in model.folded or function.name in model.forwarded.values():
            return None
        if len(references) > 1 or len(decorators) != len(references):
            raise handback(module, function, f'enum method decorated {tuple(ref.qualified_name for ref in references)}')
        static = decorators == (STATIC_METHOD_DECORATOR,)
        receiver = None if static else function.args.args[0].arg
        first = None if static else 'cls'
        parameters = parameter_sources(function.args, first, lambda n: member_type(model.enum.name, segment(module, n)), lambda n: segment(module, n))
        returns = next((member_type(model.enum.name, segment(module, ann)) for ann in declared_annotations(function)), None)
        authored = authored_header(module, function, first, lambda n: member_type(model.enum.name, segment(module, n)))
        header = [*(['@staticmethod'] if static else ['@classmethod']), *(authored if all(len(f'    {line}') <= model.declared.line_length for line in authored) else signature(function.name, parameters, returns, '    ', model.declared.line_length))]
        statements = body_without_docstring(function.body)
        documentation = docstring(function.body)
        renames = self.method_renames(model, function, receiver, decorators == (CLASS_METHOD_DECORATOR,))
        applications = [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and receiver is not None and is_name(n.func.value, [receiver]) and model.attribute_name(n.func.attr) in model.inlined]
        bools = self.boolean_names(function)
        bodies: dict[str, list[str]] = {}
        for member in model.enum.members:
            lit_fn = (lambda n, m=member: self.member_literal(model, m, receiver, n)) if receiver is not None and decorators != (CLASS_METHOD_DECORATOR,) else (lambda _n: UNKNOWN)
            app_renames = renames | {id(call): applied(model.inlined[model.attribute_name(call.func.attr)][member.name], [ast.unparse(rebuilt(arg, renames)) for arg in call.args]) for call in applications if isinstance(call.func, ast.Attribute)}
            bodies[member.name], _ = Folding(module, rewrite, lit_fn, app_renames, bools).block(statements)
        return MethodBodies(function.name, header, bodies, None if applications else Folding(module, rewrite, lambda _n: UNKNOWN, renames, bools).block(statements)[0], [] if documentation is None else rewrite.statements_source(module, [documentation]).rstrip('\n').split('\n'))
    def method_renames(self, model: CaseModel, function: ast.FunctionDef, receiver: str | None, is_classmethod: bool) -> dict[int, str]:
        renames: dict[int, str] = {}
        parents = AstParentIndex.of(function).parent_by_node
        for stmt in function.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    if is_name(node.value, [model.enum.name, *([receiver] if receiver else [])]) and node.attr in model.class_names:
                        renames[id(node)] = model.class_names[node.attr]
                        continue
                    if receiver is not None and is_name(node.value, [receiver]):
                        name = model.attribute_name(node.attr)
                        parent = parents.get(node)
                        called = name in model.called and not (isinstance(parent, ast.Call) and parent.func is node)
                        if name != node.attr or called:
                            renames[id(node)] = f'cls.{name}' + ('()' if called else '')
                        continue
                if isinstance(node, ast.Name) and receiver is not None and node.id == receiver and id(node) not in renames:
                    parent = parents.get(node)
                    if is_classmethod and self.iterated(node, parent):
                        renames[id(node)] = f'{model.enum.name}.__subclasses__()'
                    elif not is_classmethod and isinstance(node.ctx, ast.Load):
                        if not (isinstance(parent, ast.Attribute) and id(parent) in renames):
                            renames[id(node)] = 'cls'
                    elif is_classmethod and isinstance(parent, ast.Call) and parent.func is node:
                        renames[id(node)] = f'cls.{model.declared.decoder}'
        return renames
    @staticmethod
    def iterated(node: ast.AST, parent: ast.AST | None) -> bool:
        return (isinstance(parent, ast.For | ast.comprehension) and parent.iter is node) or (isinstance(parent, ast.Call) and is_name(parent.func, BuiltinCallName.key_view_wrapper_names()) and parent.args == [node])
    def boolean_names(self, function: ast.FunctionDef) -> frozenset[str]:
        names = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs) if is_name(arg.annotation, ['bool'])}
        assignments: dict[str, list[ast.expr]] = {}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assignments.setdefault(node.targets[0].id, []).append(node.value)
        for name, values in assignments.items():
            if len(values) == 1 and is_boolean(values[0], frozenset(names)):
                names.add(name)
        return frozenset(names)
    def sites(self, snapshot: CodemodSourceSnapshot, model: CaseModel, aliases: dict[ParsedModule, ModuleNames], answer: Answers) -> list[Site]:
        found: list[Site] = []
        decided = model.decided_reads
        for module in sorted(aliases, key=lambda m: m.file_path):
            if PythonSourcePathPolicy.is_test_path(module.path):
                continue
            names = aliases[module]
            for owner in module.module.body:
                if not isinstance(owner, ast.ClassDef) or owner.name == model.enum.name:
                    continue
                fields = {s.target.id: s for s in owner.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
                held = {name for name, s in fields.items() if is_name(s.annotation, names.enum)}
                for function in owner.body:
                    if isinstance(function, ast.AsyncFunctionDef):
                        self.refuse_member_comparisons(module, function, model, names, frozenset())
                        continue
                    if not isinstance(function, ast.FunctionDef):
                        continue
                    method_sites = list(self.function_sites(module, owner, function, function.args.args[0].arg, held, fields, decided, model, names.enum)) if held and not class_bindings(module, owner).decorated_by(function, (STATIC_METHOD_DECORATOR,)) and function.args.args else []
                    self.refuse_member_comparisons(module, function, model, names, frozenset(id(n) for s in method_sites for stmt in s.statements for n in ast.walk(stmt)))
                    found.extend(method_sites)
        for site in found:
            site.ask(answer)
        return found
    def refuse_member_comparisons(self, module: ParsedModule, function: ast.FunctionDef | ast.AsyncFunctionDef, model: CaseModel, names: ModuleNames, covered: frozenset[int]=frozenset()) -> None:
        for node in ast.walk(function):
            if isinstance(node, ast.If | ast.While | ast.IfExp | ast.match_case):
                test = node.guard if isinstance(node, ast.match_case) else node.test
                if test is None:
                    continue
                for part in ast.walk(test):
                    if id(part) not in covered and isinstance(part, ast.Attribute) and is_name(part.value, names.enum) and part.attr in model.class_names:
                        raise handback(module, part, f'member {part.attr} compared outside the family')
    def function_sites(self, module: ParsedModule, owner: ast.ClassDef, function: ast.FunctionDef, receiver: str, held: set[str], fields: dict[str, ast.AnnAssign], decided: frozenset[str], model: CaseModel, enum_names: frozenset[str]) -> Iterator[Site]:
        body = body_without_docstring(function.body)
        def reads(stmt: ast.stmt) -> str | None:
            for node in ast.walk(stmt):
                if not isinstance(node, ast.If | ast.While | ast.IfExp):
                    continue
                for part in ast.walk(node.test):
                    if isinstance(part, ast.Attribute) and part.attr in decided and isinstance(part.value, ast.Attribute) and part.value.attr in held and is_name(part.value.value, [receiver]):
                        return part.value.attr
                    if (compared := _match_held_member_compare(part, receiver, held, model, enum_names)) is not None:
                        return compared[0]
            return None
        index = 0
        while index < len(body):
            if (held_field := reads(body[index])) is None:
                index += 1
                continue
            if not isinstance(body[index], ast.If):
                raise handback(module, body[index], 'member data decided inside a compound statement')
            end = index + 1
            while end < len(body) and isinstance(body[end], ast.If) and reads(body[end]) == held_field:
                end += 1
            returning = any(isinstance(n, ast.Return) for s in body[index:end] for n in ast.walk(s))
            if returning and not Site.guards(body, index, end):
                end = len(body)
            for start, stop in [(index, end)] if returning else [(pos, pos + 1) for pos in range(index, end)]:
                yield Site.decoded(module, owner, function, receiver, held_field, fields, body, start, stop, enum_names=enum_names)
            index = end
    def family_source(self, model: CaseModel, rewrite: Rewrite, methods: list[MethodBodies | None], base: str) -> str:
        enum, module, declared = model.enum, model.enum.module, model.declared
        rewrite_methods = [m for m in methods if m is not None]
        documentation = docstring(enum.node.body)
        root: list[str] = [f'class {enum.name}({base}):']
        annotated = [*((d.name, d.annotation) for d in model.data if d.name != declared.value), *model.folded.items()]
        if documentation is not None:
            root.extend(indented(rewrite.statements_source(module, [documentation]).rstrip('\n').split('\n')))
            if annotated:
                root.append('')
        root.extend(f"    {name}: {member_type(enum.name, ann or 'object')}" for name, ann in annotated)
        for method in rewrite_methods:
            root.append('')
            root.extend(method.source(method.root_body(enum.members), True))
        if len(root) == 1:
            root.append('    pass')
        classes = ['\n'.join(root)]
        for member in enum.members:
            value = member.arguments[0]
            assert isinstance(value, ast.Constant) and isinstance(value.value, str)
            keywords, carried = declared.carrier.member(declared.value, member.class_name, value.value, segment(module, value))
            lines = [f"class {member.class_name}({', '.join([enum.name, *keywords])}):", *indented(carried)]
            for datum in model.data:
                if datum.name != declared.value:
                    lines.extend(indented(self.assignment(module, datum.name, model.expressions[member.name][datum.stored])))
            lines.extend(f'    {name} = {model.literals[member.name][name]!r}' for name in model.folded)
            for method in rewrite_methods:
                if (body := method.override(member, enum.members)) is not None:
                    lines.append('')
                    lines.extend(method.source(body, False))
            if len(lines) == 1:
                lines.append('    pass')
            classes.append('\n'.join(lines))
        return '\n\n\n'.join(classes)
    @staticmethod
    def assignment(module: ParsedModule, name: str, expression: ast.expr) -> list[str]:
        seg = ast.get_source_segment(module.source, expression)
        if seg is None:
            seg = ast.unparse(expression)
        first, *rest = seg.split('\n')
        return [f'{name} = {first}', *textwrap.dedent('\n'.join(rest)).split('\n')] if rest else [f'{name} = {first}']
    def rewrite_reads(self, rewrite: Rewrite, module: ParsedModule, names: ModuleNames, model: CaseModel, handled: set[int]) -> None:
        parents = module.fact(ModuleNodeIndex).parents
        annotations = {id(n): ann for annotated in ast.walk(module.module) for ann in annotations_of(annotated) for n in type_positions(ann)}
        bound = module_bound_names(module.module)
        local_names = set(names.enum) | ({model.enum.name} if module is model.enum.module else set())
        for node in ast.walk(module.module):
            if id(node) in handled:
                continue
            if id(node) in annotations and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if (text := (member_type(model.enum.name, node.value) if model.enum.name in local_names else node.value)) != node.value:
                    rewrite.replace(module, node, f'"{text}"')
                    handled.add(id(node))
                continue
            if not is_name(node, local_names):
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Attribute) and parent.attr in model.class_names and id(parent) not in handled:
                member_class = model.class_names[parent.attr]
                if module is not model.enum.module and member_class in bound:
                    raise handback(module, parent, f'{member_class} is already bound in this module')
                rewrite.replace(module, parent, member_class)
                handled.add(id(parent))
            elif id(node) in annotations:
                if not (isinstance(parent, ast.Subscript) and is_name(parent.value, ['type'])):
                    rewrite.replace(module, node, f'type[{node.id}]')
            elif self.iterated(node, parent):
                rewrite.replace(module, node, f'{node.id}.__subclasses__()')
            elif isinstance(parent, ast.Call) and parent.func is node and len(parent.args) == 1 and not isinstance(parent.args[0], ast.Starred) and not parent.keywords:
                if not provably_text(parent.args[0], parent, parents):
                    raise handback(module, parent, f'{node.id}(...) also passes a member through, and {model.declared.decoder} is declared for values: decode the argument once where it enters')
                rewrite.replace(module, node, f'{node.id}.{model.declared.decoder}')
            elif isinstance(parent, ast.Call) and (parent.func is node or is_name(parent.func, BuiltinCallName.type_test_names())):
                raise handback(module, node, f'enum {node.id} called or instance-checked; members are classes now')
    def rewrite_called(self, rewrite: Rewrite, snapshot: CodemodSourceSnapshot, model: CaseModel, handled: set[int]) -> None:
        if not model.called:
            return
        for module in snapshot.parsed_modules:
            for node in ast.walk(module.module):
                if isinstance(node, ast.ClassDef) and node is not model.enum.node and any((isinstance(s, ast.FunctionDef | ast.AsyncFunctionDef) and s.name in model.called) or (isinstance(s, ast.AnnAssign | ast.Assign) and stored_names([s]) & model.called) for s in node.body):
                    raise handback(module, node, f'{node.name} also declares one of {sorted(model.called)}')
        for module in snapshot.parsed_modules:
            parents = module.fact(ModuleNodeIndex).parents
            for node in ast.walk(module.module):
                if isinstance(node, ast.Attribute) and node.attr in model.called and isinstance(node.ctx, ast.Load) and id(node) not in handled:
                    if isinstance((parent := parents.get(node)), ast.Call) and parent.func is node:
                        raise handback(module, node, f'{node.attr} is already called')
                    end = rewrite.geometry(module).required_node_offsets(node)[1]
                    rewrite.span(module, end, end, '()')
                    handled.add(id(node))


def provably_text(argument: ast.expr, call: ast.Call, parents: dict[ast.AST, ast.AST]) -> bool:
    return isinstance(argument.value, str) if isinstance(argument, ast.Constant) else isinstance(argument, ast.Name) and is_name(declared_type(argument.id, call, parents), ['str'])


def declared_type(name: str, node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.expr | None:
    if (parent := parents.get(node)) is None:
        return None
    if isinstance(parent, ast.match_case) and isinstance((subject := parents.get(parent)), ast.Match) and any(isinstance(p, ast.MatchMapping) and any(isinstance(v, ast.MatchAs) and not match_patterns(v) and v.name == name for v in p.patterns) for p in ast.walk(parent.pattern)) and isinstance(subject.subject, ast.Name):
        match declared_type(subject.subject.id, subject, parents):
            case ast.Subscript(value=ast.Name(id='dict' | 'Mapping'), slice=ast.Tuple(elts=[_, value])):
                return value
        return None
    if isinstance(parent, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
        return next((p.annotation for p in (*parent.args.posonlyargs, *parent.args.args, *parent.args.kwonlyargs) if p.arg == name), None)
    return declared_type(name, parent, parents)


def held_type(annotation: ast.expr) -> ast.expr:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            return held_type(ast.parse(annotation.value, mode='eval').body)
        except SyntaxError:
            return annotation
    if isinstance(annotation, ast.Subscript) and (is_name(annotation.value, ['Annotated']) or (isinstance(annotation.value, ast.Attribute) and annotation.value.attr == 'Annotated')) and isinstance(annotation.slice, ast.Tuple) and annotation.slice.elts:
        return held_type(annotation.slice.elts[0])
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr) and len((sides := [s for s in (annotation.left, annotation.right) if not CompactValueExpression.project(s).value_is_none_literal])) == 1:
        return held_type(sides[0])
    return annotation


def scope_walk(scope: ast.AST) -> Iterator[ast.AST]:
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            pending.extend(ast.iter_child_nodes(node))


def may_carry_value(annotation: ast.expr) -> bool:
    builtin = set(dir(builtins)) | TYPE_WRAPPERS
    return any((isinstance(n, ast.Attribute) and n.attr not in builtin) or (isinstance(n, ast.Name) and n.id not in builtin) for n in type_positions(held_type(annotation)))


def annotations_of(node: ast.AST) -> tuple[ast.expr, ...]:
    if isinstance(node, ast.arg | ast.FunctionDef | ast.AsyncFunctionDef):
        return declared_annotations(node)
    return (node.annotation,) if isinstance(node, ast.AnnAssign) else ()


def _container_elements(ann: ast.expr) -> tuple[bool, list[ast.expr]]:
    if not (isinstance((held := held_type(ann)), ast.Subscript) and is_name(held.value, CONTAINERS)):
        return (False, [])
    return (is_name(held.value, ['tuple']), held.slice.elts if isinstance(held.slice, ast.Tuple) else [held.slice])


def _element_type(typed: tuple[ParsedModule, ast.expr] | None, index: int | None=None) -> tuple[ParsedModule, ast.expr] | None:
    if typed is None:
        return None
    mod, ann = typed
    is_tuple, elts = _container_elements(ann)
    variadic = len(elts) == 2 and isinstance(elts[1], ast.Constant) and elts[1].value is Ellipsis
    if index is not None and is_tuple and not variadic:
        return (mod, elts[index]) if index < len(elts) else None
    return (mod, elts[0]) if variadic or (len(elts) == 1 and not is_tuple) else None


def _collect_scopes(module: ParsedModule) -> dict[int, tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, str | None]]:
    found: dict[int, tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, str | None]] = {}
    bindings = ModuleNominalBindingAuthority(module).snapshots_before(n.lineno for n in ast.walk(module.module) if isinstance(n, ast.ClassDef))
    def walk(node: ast.AST, owner: ast.ClassDef | None, owner_bindings: ModuleNominalBindingSnapshot | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, child, bindings[child.lineno])
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                args = [*child.args.posonlyargs, *child.args.args, *child.args.kwonlyargs]
                receiver = args[0].arg if owner is not None and owner_bindings is not None and args and not owner_bindings.decorated_by(child, (STATIC_METHOD_DECORATOR,)) else None
                scope_info = (child, owner if receiver is not None else None, receiver)
                for inner in scope_walk(child):
                    found[id(inner)] = scope_info
                walk(child, None, None)
            else:
                walk(child, owner, owner_bindings)
    walk(module.module, None, None)
    return found


@dataclass
class ValueReads:
    model: CaseModel
    snapshot: CodemodSourceSnapshot
    aliases: dict[ParsedModule, ModuleNames]
    def enum_names(self, module: ParsedModule) -> frozenset[str]:
        return frozenset() if (names := self.aliases.get(module)) is None else names.enum
    def holds_member(self, module: ParsedModule, annotation: ast.expr | None) -> bool:
        return annotation is not None and is_name(held_type(annotation), self.enum_names(module))
    @cached_property
    def classes(self) -> dict[str, list[tuple[ParsedModule, ast.ClassDef]]]:
        found: dict[str, list[tuple[ParsedModule, ast.ClassDef]]] = {}
        for mod in self.snapshot.parsed_modules:
            for node in ast.walk(mod.module):
                if isinstance(node, ast.ClassDef):
                    found.setdefault(node.name, []).append((mod, node))
        return found
    @cached_property
    def declarations(self) -> list[tuple[ParsedModule, ast.ClassDef, ast.AnnAssign]]:
        return [(mod, owner, s) for mod in self.snapshot.parsed_modules for owner in ast.walk(mod.module) if isinstance(owner, ast.ClassDef) for s in owner.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
    @cached_property
    def held_fields(self) -> frozenset[str]:
        return frozenset(s.target.id for mod, _, s in self.declarations if isinstance(s.target, ast.Name) and self.holds_member(mod, s.annotation))
    @cached_property
    def ambiguous_fields(self) -> frozenset[str]:
        return frozenset(s.target.id for mod, _, s in self.declarations if isinstance(s.target, ast.Name) and s.target.id in self.held_fields and not self.holds_member(mod, s.annotation) and may_carry_value(s.annotation))
    def _class_field_type(self, owner_mod: ParsedModule, owner_cls: ast.ClassDef, field_name: str, depth: int) -> tuple[ParsedModule, ast.expr] | None:
        if depth > 20:
            return None
        for stmt in owner_cls.body:
            if isinstance(stmt, ast.AnnAssign) and is_name(stmt.target, [field_name]):
                return (owner_mod, stmt.annotation)
        for base in owner_cls.bases:
            if isinstance((held := held_type(base)), ast.Name) and len((found := self.classes.get(held.id, []))) == 1:
                if (ft := self._class_field_type(found[0][0], found[0][1], field_name, depth + 1)) is not None:
                    return ft
        return None
    def _expr_type(self, module: ParsedModule, node: ast.expr, scope: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, str | None] | None, depth: int=0) -> tuple[ParsedModule, ast.expr] | None:
        if depth > 20:
            return None
        if isinstance(node, ast.Attribute):
            if (owner_t := self._expr_type(module, node.value, scope, depth + 1)) is not None and isinstance((held := held_type(owner_t[1])), ast.Name) and len((found := self.classes.get(held.id, []))) == 1:
                return self._class_field_type(found[0][0], found[0][1], node.attr, depth + 1)
            return None
        if not isinstance(node, ast.Name) or scope is None:
            return None
        fn, owner_cls, receiver = scope
        if owner_cls is not None and node.id == receiver:
            return (module, ast.Name(owner_cls.name, ast.Load()))
        for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
            if arg.arg == node.id:
                return next(((module, ann) for ann in declared_annotations(arg)), None)
        bindings = [b for b in scope_walk(fn) if node.id in stored_names([b.target] if isinstance(b, ast.For | ast.comprehension | ast.AnnAssign) else b.targets if isinstance(b, ast.Assign) else [])]
        if len(bindings) != 1:
            return None
        binding = bindings[0]
        if isinstance(binding, ast.AnnAssign):
            return (module, binding.annotation)
        if isinstance(binding, ast.Assign):
            if len(binding.targets) != 1:
                return None
            target, value = binding.targets[0], binding.value
            if isinstance(target, ast.Name):
                return self._expr_type(module, value, scope, depth + 1)
            if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
                for elt, src in zip(target.elts, value.elts):
                    if is_name(elt, [node.id]):
                        return self._expr_type(module, src, scope, depth + 1)
            return None
        assert isinstance(binding, ast.For | ast.comprehension)
        item = _element_type(self._expr_type(module, binding.iter, scope, depth + 1))
        if isinstance(binding.target, ast.Name):
            return item
        if isinstance(binding.target, ast.Tuple):
            for idx, elt in enumerate(binding.target.elts):
                if is_name(elt, [node.id]):
                    return _element_type(self._expr_type(module, binding.iter, scope, depth + 1), idx)
        return None
    def held_subjects(self, module: ParsedModule) -> frozenset[int]:
        names = self.enum_names(module)
        held: set[int] = set()
        for scope in [module.module, *(n for n in ast.walk(module.module) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda))]:
            typed = {a.arg for a in ([] if isinstance(scope, ast.Module) else [*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs]) if self.holds_member(module, a.annotation)}
            typed.update(loop.target.id for loop in scope_walk(scope) if isinstance(loop, ast.For | ast.AsyncFor | ast.comprehension) and is_name(loop.iter, names) and isinstance(loop.target, ast.Name))
            held.update(id(n) for n in scope_walk(scope) if isinstance(n, ast.Name) and n.id in typed)
        for owner in ast.walk(module.module):
            if not isinstance(owner, ast.ClassDef):
                continue
            fields = {s.target.id for s in owner.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and self.holds_member(module, s.annotation)}
            for fn in owner.body:
                if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef) and fn.args.args and fields:
                    held.update(id(n) for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr in fields and is_name(n.value, [fn.args.args[0].arg]))
        return frozenset(held)
    def rewrite(self, rewrite: Rewrite, handled: set[int]) -> None:
        if (attribute := self.model.declared.value) == 'value':
            return
        for module in self.snapshot.parsed_modules:
            held = self.held_subjects(module)
            scopes = _collect_scopes(module)
            names = self.enum_names(module)
            for node in ast.walk(module.module):
                if not (isinstance(node, ast.Attribute) and node.attr == 'value' and isinstance(node.ctx, ast.Load) and id(node) not in handled):
                    continue
                subject = node.value
                do_rename = False
                if id(subject) in held or (isinstance(subject, ast.Call) and is_name(subject.func, names)):
                    do_rename = True
                elif isinstance(subject, ast.Attribute):
                    if is_name(subject.value, names):
                        do_rename = subject.attr in self.model.class_names
                    elif subject.attr in self.held_fields:
                        resolved = self._expr_type(module, subject, scopes.get(id(node)))
                        if resolved is not None:
                            do_rename = self.holds_member(resolved[0], resolved[1])
                        elif subject.attr in self.ambiguous_fields:
                            raise handback(module, subject, f'{ast.unparse(subject)}.value: field {subject.attr} is declared holding the enum and holding another type that may carry value')
                        else:
                            do_rename = True
                if do_rename:
                    end = rewrite.geometry(module).required_node_offsets(node)[1]
                    rewrite.span(module, end - len('value'), end, attribute)
                    handled.add(id(node))


@dataclass
class Site:
    module: ParsedModule
    owner: ast.ClassDef
    function: ast.FunctionDef
    receiver: str
    field_name: str
    fields: dict[str, ast.AnnAssign]
    body: list[ast.stmt]
    start: int
    end: int
    method: str = ''
    enum_names: frozenset[str] = frozenset()
    @classmethod
    def decoded(cls, module: ParsedModule, owner: ast.ClassDef, function: ast.FunctionDef, receiver: str, field_name: str, fields: dict[str, ast.AnnAssign], body: list[ast.stmt], start: int, end: int, *, enum_names: frozenset[str]=frozenset()) -> Site:
        return (Guard if cls.guards(body, start, end) else Block)(module, owner, function, receiver, field_name, fields, body, start, end, enum_names=enum_names)
    @staticmethod
    def guards(body: list[ast.stmt], start: int, end: int) -> bool:
        stmt = body[start]
        return end == start + 1 and end < len(body) and isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return) and literal_value(stmt.body[0].value or ast.Constant(None)) is None
    @property
    def statements(self) -> list[ast.stmt]:
        return self.body[self.start:self.end]
    @property
    def node(self) -> ast.stmt:
        return self.body[self.start]
    def ask(self, answer: Answers) -> None:
        self.method = answer(MethodName(self.module, self.node))
    def field_read(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Attribute) and node.attr == self.field_name and is_name(node.value, [self.receiver])
    def _field_attr_renames(self, roots: Iterable[ast.AST], model: CaseModel) -> dict[int, str]:
        return {id(n): f'cls.{model.attribute_name(n.attr)}' for root in roots for n in ast.walk(root) if isinstance(n, ast.Attribute) and self.field_read(n.value)}
    def literal(self, model: CaseModel, member: Member) -> Callable[[ast.AST], object]:
        held_only = frozenset({self.field_name})
        def read(node: ast.AST) -> object:
            if isinstance(node, ast.Attribute) and self.field_read(node.value):
                return model.literals[member.name].get(model.attribute_name(node.attr), UNKNOWN)
            if self.enum_names and (compared := _match_held_member_compare(node, self.receiver, held_only, model, self.enum_names)) is not None:
                return member.name not in compared[1] if compared[2] else member.name in compared[1]
            return UNKNOWN
        return read
    def install(self, family: CasesFamily, model: CaseModel, rewrite: Rewrite, answer: Answers, handled: set[int]) -> MethodBodies:
        raise NotImplementedError
    def resolvable(self, model: CaseModel, annotation: str) -> str:
        if (missing := sorted(loaded_names([ast.parse(annotation, mode='eval')]) - (module_bound_names(model.enum.module.module) | {model.enum.name} | set(dir(builtins))))):
            raise handback(self.module, self.node, f"annotation {annotation!r} names {missing}, unbound in the family's module")
        return member_type(model.enum.name, annotation)
    def family_call(self, returns: bool, arguments: list[str], col_offset: int) -> str:
        prefix = ('return ' if returns else '') + f'{self.receiver}.{self.field_name}.{self.method}('
        call = f"{prefix}{', '.join(arguments)})"
        return call + '\n' if col_offset + len(call) <= 88 else '\n'.join([prefix, *(f'    {a},' for a in arguments), ')\n'])


@dataclass
class Block(Site):
    def install(self, family: CasesFamily, model: CaseModel, rewrite: Rewrite, answer: Answers, handled: set[int]) -> MethodBodies:
        statements, module = self.statements, self.module
        if any(isinstance(n, ast.Yield | ast.YieldFrom | ast.Await | ast.Global | ast.Nonlocal) for s in statements for n in ast.walk(s)):
            raise handback(module, self.node, 'branch yields, awaits or rebinds an outer scope')
        returns = any(isinstance(n, ast.Return) for s in statements for n in ast.walk(s))
        if stored_names(statements) & loaded_names(self.body[self.end:]):
            raise handback(module, self.node, 'branch binds a name the function reads after it')
        renames = self._field_attr_renames(statements, model)
        parameters: dict[str, str] = {}
        arguments: dict[str, str] = {}
        bound_before = stored_names(self.body[:self.start]) | {a.arg for a in (*self.function.args.args[1:], *self.function.args.kwonlyargs)}
        boolean_names = family.boolean_names(self.function)
        local_annotations = {a.arg: a.annotation for a in (*self.function.args.args[1:], *self.function.args.kwonlyargs)}
        parents = AstParentIndex.of(ast.Module(body=list(statements), type_ignores=[])).parent_by_node
        for stmt in statements:
            for node in ast.walk(stmt):
                if id(node) in renames:
                    continue
                if self.field_read(node):
                    if not (isinstance((parent := parents.get(node)), ast.Attribute) and id(parent) in renames):
                        renames[id(node)] = 'cls'
                elif isinstance(node, ast.Attribute) and is_name(node.value, self.enum_names) and node.attr in model.class_names:
                    renames[id(node)] = model.class_names[node.attr]
                elif isinstance(node, ast.Attribute) and is_name(node.value, [self.receiver]):
                    if node.attr not in self.fields or not isinstance(node.ctx, ast.Load):
                        raise handback(module, node, f'branch reads {self.receiver}.{node.attr}, not a declared field')
                    renames[id(node)] = node.attr
                    parameters.setdefault(node.attr, ast.unparse(self.fields[node.attr].annotation))
                    arguments.setdefault(node.attr, f'{self.receiver}.{node.attr}')
                elif is_name(node, [self.receiver]):
                    if not (isinstance((parent := parents.get(node)), ast.Attribute) and (id(parent) in renames or self.field_read(parent))):
                        raise handback(module, node, f'branch reads {self.receiver} itself')
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in bound_before:
                    if (ann := local_annotations.get(node.id)) is not None:
                        parameters.setdefault(node.id, ast.unparse(ann))
                    elif node.id in boolean_names:
                        parameters.setdefault(node.id, 'bool')
                    else:
                        raise handback(module, node, f'branch reads local {node.id!r} of undeclared type')
                    arguments.setdefault(node.id, node.id)
        if (free := (loaded_names(statements) - stored_names(statements) - set(parameters) - {self.receiver} - (module_bound_names(model.enum.module.module) | set(dir(builtins))))):
            raise handback(module, self.node, f"branch reads {sorted(free)}, unbound in the family's module")
        if 'cls' in parameters:
            raise handback(module, self.node, 'branch parameters collide')
        booleans = frozenset(boolean_names | {k for k, v in parameters.items() if v == 'bool'})
        generic, _ = Folding(module, rewrite, lambda _n: UNKNOWN, renames, booleans).block(statements)
        ret_type = self.resolvable(model, ast.unparse(self.function.returns) if returns and self.function.returns is not None else 'None')
        header = ['@classmethod', *signature(self.method, ['cls', *(f'{k}: {self.resolvable(model, v)}' for k, v in parameters.items())], ret_type, '    ', model.declared.line_length)]
        bodies = {m.name: Folding(module, rewrite, self.literal(model, m), renames, booleans).block(statements)[0] for m in model.enum.members}
        geometry = rewrite.geometry(module)
        rewrite.span(module, geometry.line_offsets[statements[0].lineno - 1], geometry.required_node_offsets(statements[-1])[1], textwrap.indent(self.family_call(returns, list(arguments.values()), statements[0].col_offset), ' ' * statements[0].col_offset).rstrip('\n'))
        handled.update(id(n) for s in statements for n in ast.walk(s))
        return MethodBodies(self.method, header, bodies, generic)


@dataclass
class Guard(Site):
    tail: str = ''
    callback: str = ''
    def ask(self, answer: Answers) -> None:
        super().ask(answer)
        self.tail = answer(TailName(self.module, self.node))
        self.callback = answer(CallbackName(self.module, self.node))
    def install(self, family: CasesFamily, model: CaseModel, rewrite: Rewrite, answer: Answers, handled: set[int]) -> MethodBodies:
        module, guard, rest = self.module, self.node, self.body[self.end:]
        assert isinstance(guard, ast.If)
        args = self.function.args
        if len(args.args) != 1 or any((args.kwonlyargs, args.vararg, args.kwarg)):
            raise handback(module, guard, 'guarded function takes parameters; the tail callback would need them')
        if stored_names(self.body[:self.start]) & loaded_names(rest):
            raise handback(module, guard, 'the rest reads a local bound before the guard')
        if model.enum.name in loaded_names(rest):
            raise handback(module, guard, 'the rest reads the enum itself')
        if any(s.name == self.tail for s in self.owner.body if isinstance(s, ast.FunctionDef)):
            raise handback(module, guard, f'{self.owner.name} already declares {self.tail}')
        generic = [f'if {ast.unparse(rebuilt(guard.test, self._field_attr_renames((guard.test,), model)))}:', '    return', f'return {self.callback}()']
        if (callable_name := next((ImportBoundNameProjection(s).alias_bound_name(a) for s in model.enum.module.module.body if isinstance(s, ast.ImportFrom) and s.module in {'typing', 'collections.abc'} for a in s.names if a.name == 'Callable'), None)) is None:
            rewrite.ensure_import(model.enum.module, 'collections.abc', ('Callable',))
            callable_name = 'Callable'
        indent = ' ' * self.function.col_offset
        tail = textwrap.indent('\n'.join(signature(self.tail, [self.receiver], None if self.function.returns is None else ast.unparse(self.function.returns), indent, model.declared.line_length)) + '\n' + textwrap.indent(rewrite.statements_source(module, rest), '    '), indent)
        ret_type = self.resolvable(model, 'None' if self.function.returns is None else ast.unparse(self.function.returns))
        header = ['@classmethod', *signature(self.method, ['cls', f'{self.callback}: {callable_name}[[], {ret_type}]'], ret_type, '    ', model.declared.line_length)]
        bodies: dict[str, list[str]] = {}
        for m in model.enum.members:
            if not isinstance((test := Folding(module, rewrite, self.literal(model, m), {}, frozenset()).truth(guard.test)), ast.Constant):
                raise handback(module, guard, 'guard is not decided by member data alone')
            bodies[m.name] = ['return'] if test.value else [f'return {self.callback}()']
        geometry = rewrite.geometry(module)
        rewrite.span(module, geometry.line_offsets[guard.lineno - 1], geometry.required_node_offsets(self.function)[1], textwrap.indent(self.family_call(True, [f'{self.receiver}.{self.tail}'], guard.col_offset), ' ' * guard.col_offset) + '\n' + tail.rstrip('\n'))
        handled.update(id(n) for s in self.body[self.start:] for n in ast.walk(s))
        return MethodBodies(self.method, header, bodies, generic)
