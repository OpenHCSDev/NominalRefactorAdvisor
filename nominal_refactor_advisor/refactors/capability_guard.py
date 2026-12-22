from __future__ import annotations
import ast
import copy
import re
from dataclasses import dataclass
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.probe_owner import InferredReceiverType
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod

@dataclass(frozen=True)
class CapabilityGuard:
    statement: ast.If
    subject: ast.expr
    capability: ast.expr
    raised: ast.Raise
    on_class: bool
    exact: bool
    @classmethod
    def in_function(cls, function: ast.FunctionDef | ast.AsyncFunctionDef) -> CapabilityGuard:
        for statement in function.body:
            match statement:
                case ast.If(test=ast.UnaryOp(op=ast.Not(), operand=ast.Call(func=ast.Name(id='issubclass' | 'isinstance' as test), args=[ast.Name() | ast.Attribute() as subject, capability], keywords=[])), body=[ast.Raise() as raised], orelse=[]):
                    return cls(statement, subject, capability, raised, test == 'issubclass', False)
                case ast.If(test=ast.Compare(left=ast.Name() | ast.Attribute() as subject, ops=[ast.IsNot()], comparators=[capability]), body=[ast.Raise() as raised], orelse=[]):
                    return cls(statement, subject, capability, raised, True, True)
        raise ValueError(f'`{function.name}` has no capability guard that raises at its top level')
    def raised_on(self, receiver: str) -> str:
        subject = ast.dump(self.subject)
        class Receiver(ast.NodeTransformer):
            def visit(self, node: ast.AST) -> ast.AST: return ast.Name(id=receiver, ctx=ast.Load()) if isinstance(node, ast.expr) and ast.dump(node) == subject else super().visit(node)
        return ast.unparse(Receiver().visit(copy.deepcopy(self.raised)))

@dataclass(frozen=True, kw_only=True)
class CapabilityGuardToOverrideOperation(RepositorySourceReprovedOperation):
    base: SourceRewriteTarget
    method_name: str
    preflight_passed_message = "Every class the subject can be dispatches to the capability's answer"
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        qualname = self.target.qualname or ''
        class_name, _, function_name = qualname.rpartition('.')
        module = snapshot.module_nodes_by_file_path[source_path]
        owner = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name)) if class_name else None
        if (function := next((node for node in (module.body if owner is None else owner.node.body) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name), None)) is None:
            raise ValueError(f'{qualname!r} is not a function declared in {source_path!r}')
        guard = CapabilityGuard.in_function(function)
        if (capability := (base_answer := AnsweredMethod(snapshot, (base := ResolvedClassTarget.from_rewrite_target(snapshot, self.base)), function)).class_symbol(source_path, guard.capability, (parents := snapshot.parsed_module_for_source_path(source_path).fact(ModuleNodeIndex).parents))) is None:
            raise ValueError(f'`{ast.unparse(guard.capability)}` is not a class the scan declares')
        subject = self.subject_family(snapshot, base_answer, owner, function, guard, parents, source_path)
        base_symbol = base.required_symbol(snapshot)
        if guard.exact and (below := (subject & frozenset(snapshot.required_class_family_index.descendant_symbols(capability)))):
            raise ValueError(f'the guard tests `{ast.unparse(guard.capability)}` itself, and {sorted(below)!r} descend from it: an override would let them pass')
        self.require_dispatch(snapshot, subject, base_symbol, capability)
        capability_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.class_target(snapshot, capability))
        receiver = 'cls' if guard.on_class else 'self'
        decorator = '@classmethod\n' if guard.on_class else ''
        signature = f'def {self.method_name}({receiver}) -> None:'
        replacements: dict[str, list[tuple[int, int, str]]] = {}
        geometries: dict[str, SourceTextGeometry] = {}
        def geometry(file_path: str) -> SourceTextGeometry: return geometries.setdefault(file_path, SourceTextGeometry(snapshot.sources_by_file_path[file_path]))
        def add(file_path: str, start: int, end: int, text: str) -> None: replacements.setdefault(file_path, []).append((start, end, text))
        if owner is not None and owner.required_symbol(snapshot) == base_symbol and (function.name == self.method_name) and ([statement for statement in function.body if not _docstring(statement)] == [guard.statement]):
            start, end = geometry(source_path).required_node_offsets(guard.statement)
            add(source_path, start, end, guard.raised_on(receiver))
        else:
            if self.method_name in base.bound_names: raise ValueError(f'`{base.qualname}` already binds {self.method_name!r}')
            start, end = geometry(source_path).required_node_offsets(guard.statement)
            add(source_path, start, end, f'{ast.unparse(guard.subject)}.{self.method_name}()')
            raised = guard.raised_on(receiver)
            add(base.file_path, *self.appended(geometry(base.file_path), base.node, f'{decorator}{signature}\n    """Refused: only a {capability_class.node.name} passes."""\n    {raised}'))
        if self.method_name in capability_class.bound_names: raise ValueError(f'`{capability_class.qualname}` already binds {self.method_name!r}')
        add(capability_class.file_path, *self.appended(geometry(capability_class.file_path), capability_class.node, f'{decorator}{signature}\n    """Every {capability_class.node.name} passes."""'))
        return tuple((geometry(file_path).nominal_edit(file_path=file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text) for start, end, text in spans)), rationale=self.rationale or f'{capability_class.node.name} answers {self.method_name!r}; the guard asks it.') for file_path, spans in replacements.items()))
    def subject_family(self, snapshot, answered, owner, function, guard, parents, source_path) -> frozenset[str]: return frozenset(((declared := self.declared_subject(snapshot, answered, owner, function, guard, parents, source_path)), *snapshot.required_class_family_index.descendant_symbols(declared)))
    @classmethod
    def declared_subject(cls, snapshot, answered, owner, function, guard, parents, source_path) -> str:
        first = function.args.args[0].arg if function.args.args else None
        annotation: ast.expr | None = None
        match guard.subject:
            case ast.Name(id=name) if owner is not None and name == first: declared = owner.required_symbol(snapshot)
            case ast.Name(id=name):
                annotation = next((argument.annotation for argument in (*function.args.args, *function.args.kwonlyargs) if argument.arg == name), None)
                declared = cls.annotated(answered, guard, parents, source_path, annotation)
            case ast.Attribute(value=ast.Name(id=name), attr=field) if owner is not None and name == first:
                annotation = next((statement.annotation for statement in owner.node.body if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and (statement.target.id == field)), None)
                declared = cls.annotated(answered, guard, parents, source_path, annotation)
            case _: declared = None
        if declared is None and annotation is None: declared = cls.inferred(snapshot, guard.subject, source_path)
        if declared is None: raise ValueError(cls.undeclared(function, guard.subject, annotation))
        return declared
    @staticmethod
    def inferred(snapshot: CodemodSourceSnapshot, subject: ast.expr, source_path: str) -> str | None:
        span = ReceiverSpan.of(source_path, subject)
        if not isinstance((answer := snapshot.type_checker.receiver_types((span,)).get(span)), InferredReceiverType): return None
        spelled = ast.unparse(subject)
        match answer.classes:
            case [symbol] if symbol in snapshot.required_class_family_index.classes_by_symbol:
                if re.search('\\bNone\\b', answer.spelled) or not answer.instances:
                    raise ValueError(f'the type checker infers `{answer.spelled}` for `{spelled}`, whose values are not all instances with methods: it needs the value decoded into the family where it enters')
                return symbol
        raise ValueError(f'the type checker infers `{answer.spelled}` for `{spelled}`, which is not one class the scan declares: it needs the value decoded into the family where it enters')
    @staticmethod
    def undeclared(function: ast.FunctionDef | ast.AsyncFunctionDef, subject: ast.expr, annotation: ast.expr | None) -> str:
        spelled = ast.unparse(subject)
        parameters = {argument.arg for argument in ast.walk(function.args) if isinstance(argument, ast.arg)}
        match subject:
            case _ if annotation is not None: return f'`{spelled}` is annotated `{ast.unparse(annotation)}`, which names no one class the scan declares: it needs the value decoded into the family where it enters'
            case ast.Name(id=name) if name in parameters: return f'`{spelled}` has no annotation naming a class the scan declares: it needs one'
            case ast.Name(): return f"`{spelled}` has no annotation naming a class the scan declares: it is a local of `{function.name}`, and needs its binding's class (an annotation, or the iterable's element type)"
        return f'`{spelled}` has no annotation naming a class the scan declares: it needs the declared class of that expression'
    @staticmethod
    def annotated(answered, guard, parents, source_path, annotation: ast.expr | None) -> str | None:
        match annotation:
            case ast.Subscript(value=ast.Name(id='type'), slice=inner) if guard.on_class: annotation = inner
        match annotation:
            case ast.Subscript(value=inner): annotation = inner
        return None if annotation is None else answered.class_symbol(source_path, annotation, parents)
    def require_dispatch(self, snapshot: CodemodSourceSnapshot, subject: frozenset[str], base: str, capability: str) -> None:
        authority = snapshot.compact_class_index.declared_mro_authority
        for symbol in sorted(subject):
            if (mro := authority.resolve(symbol).mro_type) is None: raise ValueError(f'`{symbol}` has an open MRO')
            if base not in (order := [declaration.symbol for declaration in mro.declarations]) and capability not in order: raise ValueError(f'`{symbol}` reaches neither `{base}` nor `{capability}`')
            for declaration in mro.declarations:
                if declaration.symbol in (base, capability):
                    winner = declaration.symbol
                    break
                if self.method_name in declaration.member_binding_names: raise ValueError(f'`{declaration.symbol}` declares {self.method_name!r} ahead of the answer for `{symbol}`')
            else:
                raise ValueError(f'`{symbol}` reaches no answer')
            if winner != (expected := (capability if capability in order else base)):
                raise ValueError(f'`{symbol}` would dispatch {self.method_name!r} to `{winner}`, not `{expected}`: put the capability ahead of the base in its bases, or name a base below it')
    @staticmethod
    def class_target(snapshot: CodemodSourceSnapshot, symbol: str) -> SourceRewriteTarget: return SourceRewriteTarget(file_path=(declaration := snapshot.required_class_family_index.classes_by_symbol[symbol]).file_path, qualname=declaration.qualname)
    @staticmethod
    def appended(geometry: SourceTextGeometry, node: ast.ClassDef, member: str) -> tuple[int, int, str]:
        last = node.body[-1]
        _start, end = geometry.required_node_offsets(last)
        indent = ' ' * last.col_offset
        return (end, end, ''.join((f'\n{indent}{line}' if line else '\n' for line in ('', *member.splitlines()))))

def _docstring(statement: ast.stmt) -> bool: return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)
