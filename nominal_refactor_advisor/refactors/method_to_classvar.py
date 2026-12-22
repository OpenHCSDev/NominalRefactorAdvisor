from __future__ import annotations
import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.foreign_family import ClassDefinition, Expression, ForeignFamily, FunctionDefinition, NameExpression, ReturnStatement
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, ImportSeparatingScopeBindingCollector
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod, AnsweredProperty
from nominal_refactor_advisor.refactors.function_operations import require_none
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
DECORATOR_KINDS = {'property': 'property', 'classmethod': 'classmethod', 'abstractmethod': 'abstract'}
'The decorators a constant method may carry, by the kind each declares.'

class _MutableValue(ForeignFamily):
    members = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)

class _ComputedValue(ForeignFamily):
    members = (ast.Call, ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.GeneratorExp)

@dataclass(frozen=True)
class _ConstantMethod:
    file_path: str
    class_node: ast.ClassDef
    method: ast.FunctionDef
    kinds: frozenset[str]
    value: ast.expr | None
    @property
    def where(self) -> str: return f'{self.file_path}:{self.method.lineno}'
    @property
    def accessor(self) -> frozenset[str]: return self.kinds & {'property', 'classmethod'}
    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, file_path: str, class_node: ast.ClassDef, method: ast.FunctionDef) -> _ConstantMethod:
        where = f'{file_path}:{method.lineno}'
        if len((*(arguments := method.args).posonlyargs, *arguments.args)) != 1 or any((arguments.vararg, arguments.kwarg, *arguments.kwonlyargs)):
            raise NeedsInput(f'{where} `{method.name}` takes more than its receiver', NeededInput.SOURCE_CHANGE)
        kinds: set[str] = set()
        for decorator in method.decorator_list:
            if (kind := DECORATOR_KINDS.get(chain[-1] if (chain := (ExpressionReference.decoded(decorator).attribute_chain or ())) else '')) is None:
                raise NeedsInput(f'{where} `{method.name}` is decorated with `{ast.unparse(decorator)}`, which a class attribute drops', NeededInput.SOURCE_CHANGE)
            kinds.add(kind)
        body = method.body[1:] if ast.get_docstring(method) is not None else method.body
        returns = cast(list[ast.expr], list(Expression.within((statement.value for statement in ReturnStatement.within(body)))))
        if len(body) == 1 and len(returns) == 1:
            definition = cls(file_path, class_node, method, frozenset(kinds), returns[0])
            definition._require_constant(snapshot, returns[0])
            return definition
        if 'abstract' in kinds: return cls(file_path, class_node, method, frozenset(kinds), None)
        raise NeedsInput(f'{where} `{method.name}` does more than return one value', NeededInput.SOURCE_CHANGE)
    def _require_constant(self, snapshot: CodemodSourceSnapshot, value: ast.expr) -> None:
        if next(_MutableValue.within((value,)), None) is not None:
            raise NeedsInput(f'{self.where} `{self.method.name}` returns a fresh `{ast.unparse(value)}` on every call; a class attribute would share one, so it needs an immutable value (a tuple) first', NeededInput.SOURCE_CHANGE)
        module = snapshot.module_nodes_by_file_path[self.file_path]
        identity = snapshot.parsed_module_for_source_path(self.file_path).module_path_identity
        known = snapshot.required_class_family_index.classes_by_symbol
        module_name = snapshot.module_import_graph.required_module_name_for_file_path(self.file_path)
        collector = ImportSeparatingScopeBindingCollector()
        declared: set[str] = set()
        for statement in module.body:
            if statement.lineno >= self.class_node.lineno: continue
            collector.visit(statement)
            declared.update((_node.name for _node in ClassDefinition.within((statement,)) if f'{module_name}.{_node.name}' in known))
        classes = frozenset(declared) | frozenset((bound for statement in collector.imports for bound, qualified in ImportBoundNameProjection(statement).qualified_origins(identity) if qualified in known))
        if next(_MutableValue.within((nodes := tuple(ast.walk(value)))), None) is not None or next(_ComputedValue.within(nodes), None) is not None:
            raise NeedsInput(f'{self.where} `{self.method.name}` returns `{ast.unparse(value)}`, which is computed, not a constant', NeededInput.SOURCE_CHANGE)
        if (read := sorted({node.id for node in NameExpression.within(nodes)} - classes)):
            raise NeedsInput(f'{self.where} `{self.method.name}` returns `{ast.unparse(value)}`, which reads `{read[0]}`, not a class bound before this one: if it is a module import, declare the import on the family once and derive the value from it instead', NeededInput.SOURCE_CHANGE)
    def require_value(self) -> None: NeedsInput.fail_if(self.value is None, f'{self.where} `{self.method.name}` is abstract below the base', NeededInput.SOURCE_CHANGE)
    def _value_text(self, source: str) -> str: return '' if self.value is None else ast.get_source_segment(source, self.value) or ast.unparse(self.value)
    def declaration(self, source: str, declared_type: str) -> str:
        value = self._value_text(source)
        return f"{' ' * self.method.col_offset}{self.method.name}: ClassVar[{declared_type}]{(f' = {value}' if value else '')}\n"
    def assignment(self, source: str) -> str: return f"{' ' * self.method.col_offset}{self.method.name} = {self._value_text(source)}\n"
    def span(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        lines = geometry.source.splitlines(keepends=True)
        first = statement_start_line(self.method)
        last = self.method.end_lineno or self.method.lineno
        return (sum((len(line) for line in lines[:first - 1])), sum((len(line) for line in lines[:last])))

def _infer_constant_return_type(members: Sequence[_ConstantMethod]) -> str:
    scalar_types: set[str] = set()
    has_none = False
    tuple_elem_types: set[str] | None = None
    saw_value = False
    for m in members:
        if m.value is None: continue
        saw_value = True
        v = m.value
        if isinstance(v, ast.Constant):
            if v.value is None: has_none = True
            elif isinstance(v.value, bool): scalar_types.add('bool')
            elif isinstance(v.value, int): scalar_types.add('int')
            elif isinstance(v.value, float): scalar_types.add('float')
            elif isinstance(v.value, str): scalar_types.add('str')
            else: return ''
        elif isinstance(v, ast.Tuple):
            if tuple_elem_types is None: tuple_elem_types = set()
            for elt in v.elts:
                if not isinstance(elt, ast.Constant) or elt.value is None: return ''
                if isinstance(elt.value, bool): tuple_elem_types.add('bool')
                elif isinstance(elt.value, int): tuple_elem_types.add('int')
                elif isinstance(elt.value, float): tuple_elem_types.add('float')
                elif isinstance(elt.value, str): tuple_elem_types.add('str')
                else: return ''
        else:
            return ''
    if not saw_value: return ''
    if tuple_elem_types is not None:
        if scalar_types: return ''
        base_t = f"tuple[{next(iter(tuple_elem_types))}, ...]" if len(tuple_elem_types) == 1 else 'tuple[object, ...]'
        return f'{base_t} | None' if has_none else base_t
    if len(scalar_types) == 1:
        t = next(iter(scalar_types))
        return f'{t} | None' if has_none else t
    if scalar_types == {'int', 'float'}:
        return 'float | None' if has_none else 'float'
    return ''


@dataclass(frozen=True, kw_only=True)
class MethodToClassVarOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if((qualname := self.target.qualname) is None or '.' not in qualname, 'method_to_classvar needs a Class.method target', NeededInput.OPERATION)
        source_path = self.required_source_path(snapshot, self.operation_key())
        class_name, name = qualname.rsplit('.', 1)
        base = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name))
        base_method = self._declared(base.node, name, f'{source_path}:{base.node.lineno}')
        declared_type = base_method.returns
        base_definition = _ConstantMethod.of(snapshot, source_path, base.node, base_method)
        members = [base_definition]
        answered_family = AnsweredMethod(snapshot, base, base_method)
        classes = snapshot.required_class_family_index.classes_by_symbol
        for symbol in sorted(answered_family.descendants):
            declaration = classes[symbol]
            member = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(declaration.file_path, declaration.qualname))
            if name not in {node.name for node in FunctionDefinition.within(member.node.body)}: continue
            definition = _ConstantMethod.of(snapshot, declaration.file_path, member.node, self._declared(member.node, name, declaration.qualname))
            definition.require_value()
            members.append(definition)
        NeedsInput.fail_if(len({definition.accessor for definition in members}) != 1, f'`{qualname}` is a method in some members and a property in others', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(len(members) < 2, f'`{qualname}` has no member that overrides it', NeededInput.SOURCE_CHANGE)
        if declared_type is not None:
            type_text = ast.get_source_segment(snapshot.sources_by_file_path[source_path], declared_type) or ast.unparse(declared_type)
        elif not (type_text := _infer_constant_return_type(members)):
            raise NeedsInput(f'{source_path}:{base_method.lineno} `{qualname}` needs a return annotation to type the class attribute', NeededInput.SOURCE_CHANGE)
        answered = (AnsweredProperty if 'property' in base_definition.accessor else AnsweredMethod)(snapshot, base, base_method)
        require_none(answered)
        replacements: dict[str, list[tuple[tuple[int, int], str]]] = {}
        for definition in members:
            source = snapshot.sources_by_file_path[definition.file_path]
            replacements.setdefault(definition.file_path, []).append((definition.span(SourceTextGeometry(source)), definition.declaration(source, type_text) if definition is base_definition else definition.assignment(source)))
        if 'property' not in base_definition.accessor:
            for use in answered.answering_calls():
                if (call := ExpressionReference.decoded(use.node)).arguments or call.keywords.entries: raise NeedsInput(f'{use.where} calls `{name}` with arguments', NeededInput.SOURCE_CHANGE)
                source = snapshot.sources_by_file_path[use.file_path]
                offsets = SourceTextGeometry(source).required_node_offsets(use.node)
                replacements.setdefault(use.file_path, []).append((offsets, ast.get_source_segment(source, use.attribute) or ast.unparse(use.attribute)))
        rationale = self.rationale or f'State `{qualname}` once as a class attribute.'
        edits: list[NominalSourceEdit] = [SourceTextGeometry(snapshot.sources_by_file_path[file_path]).nominal_edit(file_path=file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text) for (start, end), text in sorted(file_replacements))), rationale=rationale) for file_path, file_replacements in replacements.items()]
        edits.extend(self.required_import_mutations(source_path, import_source='from typing import ClassVar', default_rationale='The base declares the attribute as a `ClassVar`.'))
        return tuple(edits)
    @staticmethod
    def _declared(class_node: ast.ClassDef, name: str, where: str) -> ast.FunctionDef:
        NeedsInput.fail_if((method := next((node for node in FunctionDefinition.within(class_node.body) if node.name == name), None)) is None or not isinstance(method, ast.FunctionDef), f'{where} declares no plain method `{name}`', NeededInput.SOURCE_CHANGE)
        return method
