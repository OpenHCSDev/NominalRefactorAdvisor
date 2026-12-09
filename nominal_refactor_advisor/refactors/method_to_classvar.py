"""Turn a method every family member overrides only to return a constant into one class attribute."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.foreign_family import ClassDefinition, ForeignFamily, FunctionDefinition
from nominal_refactor_advisor.lexical_bindings import (
    ImportBoundNameProjection,
    ImportSeparatingScopeBindingCollector,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod, AnsweredProperty
from nominal_refactor_advisor.refactors.function_operations import _MethodNameStrings

DECORATOR_KINDS = {"property": "property", "classmethod": "classmethod", "abstractmethod": "abstract"}
"""The decorators a constant method may carry, by the kind each declares."""


class _MutableValue(ForeignFamily):
    """A display or comprehension: it builds a fresh object each time it runs."""

    members = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)


class _ComputedValue(ForeignFamily):
    """An expression whose value depends on running it."""

    members = (ast.Call, ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.GeneratorExp)


class _NameRead(ForeignFamily):
    """A bare name an expression reads."""

    members = (ast.Name,)

    id: str


class _Expression(ForeignFamily):
    """An expression node: what a `return` with a value holds."""

    members = (ast.expr,)


class _ReturnStatement(ForeignFamily):
    """`return value`."""

    members = (ast.Return,)

    value: ast.expr | None


@dataclass(frozen=True)
class _ConstantMethod:
    """One family member's declaration of the method: it takes only its receiver, and its
    body returns one value that class creation can evaluate. An abstract declaration
    (`@abstractmethod`, no value) is the base's alone."""

    file_path: str
    class_node: ast.ClassDef
    method: ast.FunctionDef
    kinds: frozenset[str]
    value: ast.expr | None

    @property
    def where(self) -> str:
        return f"{self.file_path}:{self.method.lineno}"

    @property
    def accessor(self) -> frozenset[str]:
        """How callers reach it: a property is read, a method or classmethod is called."""

        return self.kinds & {"property", "classmethod"}

    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, file_path: str, class_node: ast.ClassDef, method: ast.FunctionDef) -> _ConstantMethod:
        where = f"{file_path}:{method.lineno}"
        arguments = method.args
        positional = (*arguments.posonlyargs, *arguments.args)
        if len(positional) != 1 or any((arguments.vararg, arguments.kwarg, *arguments.kwonlyargs)):
            raise NeedsInput(f"{where} `{method.name}` takes more than its receiver", NeededInput.SOURCE_CHANGE)
        kinds: set[str] = set()
        for decorator in method.decorator_list:
            chain = ExpressionReference.decoded(decorator).attribute_chain or ()
            kind = DECORATOR_KINDS.get(chain[-1] if chain else "")
            if kind is None:
                raise NeedsInput(
                    f"{where} `{method.name}` is decorated with `{ast.unparse(decorator)}`, which a class attribute drops",
                    NeededInput.SOURCE_CHANGE,
                )
            kinds.add(kind)
        body = method.body[1:] if ast.get_docstring(method) is not None else method.body
        returns = cast(
            list[ast.expr],
            list(_Expression.within(statement.value for statement in _ReturnStatement.within(body))),
        )
        if len(body) == 1 and len(returns) == 1:
            definition = cls(file_path, class_node, method, frozenset(kinds), returns[0])
            definition._require_constant(snapshot, returns[0])
            return definition
        if "abstract" in kinds:
            return cls(file_path, class_node, method, frozenset(kinds), None)
        raise NeedsInput(f"{where} `{method.name}` does more than return one value", NeededInput.SOURCE_CHANGE)

    def _require_constant(self, snapshot: CodemodSourceSnapshot, value: ast.expr) -> None:
        """The value is a literal, a tuple of them, or a scanned class the file imports or
        declares before this class: class creation evaluates it once, unchanged. A module
        (`skimage`, `skimage.__version__`) is not a constant: it is a declared import the
        family should state once (`library_import`) and derive the value from."""

        if next(_MutableValue.within((value,)), None) is not None:
            raise NeedsInput(
                f"{self.where} `{self.method.name}` returns a fresh `{ast.unparse(value)}` on every call; "
                "a class attribute would share one, so it needs an immutable value (a tuple) first",
                NeededInput.SOURCE_CHANGE,
            )
        classes = self._classes_before_class(snapshot)
        nodes = tuple(ast.walk(value))
        if next(_MutableValue.within(nodes), None) is not None or next(_ComputedValue.within(nodes), None) is not None:
            raise NeedsInput(
                f"{self.where} `{self.method.name}` returns `{ast.unparse(value)}`, which is computed, not a constant",
                NeededInput.SOURCE_CHANGE,
            )
        read = sorted({node.id for node in _NameRead.within(nodes)} - classes)
        if read:
            raise NeedsInput(
                f"{self.where} `{self.method.name}` returns `{ast.unparse(value)}`, which reads `{read[0]}`, "
                "not a class bound before this one: if it is a module import, declare the import on the "
                "family once and derive the value from it instead",
                NeededInput.SOURCE_CHANGE,
            )

    def _classes_before_class(self, snapshot: CodemodSourceSnapshot) -> frozenset[str]:
        """The names the module binds, before this class, to a class the scan declares:
        an import of one, or a class statement."""

        module = snapshot.module_nodes_by_file_path[self.file_path]
        identity = snapshot.parsed_module_for_source_path(self.file_path).module_path_identity
        known = snapshot.required_class_family_index.classes_by_symbol
        module_name = snapshot.module_import_graph.required_module_name_for_file_path(self.file_path)
        collector = ImportSeparatingScopeBindingCollector()
        declared: set[str] = set()
        for statement in module.body:
            if statement.lineno >= self.class_node.lineno:
                continue
            collector.visit(statement)
            declared.update(
                node.name for node in ClassDefinition.within((statement,)) if f"{module_name}.{node.name}" in known
            )
        return frozenset(declared) | frozenset(
            bound
            for statement in collector.imports
            for bound, qualified in ImportBoundNameProjection(statement).qualified_origins(identity)
            if qualified in known
        )

    def require_value(self) -> None:
        """A member below the base states the value: only the base may be abstract."""

        if self.value is None:
            raise NeedsInput(f"{self.where} `{self.method.name}` is abstract below the base", NeededInput.SOURCE_CHANGE)

    def _value_text(self, source: str) -> str:
        return "" if self.value is None else ast.get_source_segment(source, self.value) or ast.unparse(self.value)

    def declaration(self, source: str, declared_type: str) -> str:
        """The base's class-body line: the attribute's type, and its value when it has one."""

        value = self._value_text(source)
        assigned = f" = {value}" if value else ""
        return f"{' ' * self.method.col_offset}{self.method.name}: ClassVar[{declared_type}]{assigned}\n"

    def assignment(self, source: str) -> str:
        """A member's class-body line: its value, in the method's place."""

        return f"{' ' * self.method.col_offset}{self.method.name} = {self._value_text(source)}\n"

    def span(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        """The method's lines, decorators included."""

        lines = geometry.source.splitlines(keepends=True)
        first = min((decorator.lineno for decorator in self.method.decorator_list), default=self.method.lineno)
        last = self.method.end_lineno or self.method.lineno
        return sum(len(line) for line in lines[: first - 1]), sum(len(line) for line in lines[:last])


@dataclass(frozen=True, kw_only=True)
class MethodToClassVarOperation(RepositorySourceReprovedOperation):
    """Every member of a class family states one fact by overriding a method that takes
    only its receiver and returns a constant. Declare it once on the base as
    `name: ClassVar[T]` (T from the base's return annotation), make each member's
    method `name = value`, and turn every call `x.name()` into the read `x.name`.

    Proved before writing: each declaration is such a method (the base may be abstract),
    all share one accessor (method, classmethod or property), every value is a literal,
    a tuple, or a scanned class bound before its class; no value is
    mutable and none reads a module; every use of a method is a call with no arguments on a family receiver; and
    no string names it while an attribute lookup by name reaches the family."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        qualname = self.target.qualname
        if qualname is None or "." not in qualname:
            raise NeedsInput("method_to_classvar needs a Class.method target", NeededInput.OPERATION)
        source_path = self.required_source_path(snapshot, self.operation_key())
        class_name, name = qualname.rsplit(".", 1)
        base = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name))
        base_method = self._declared(base.node, name, f"{source_path}:{base.node.lineno}")
        declared_type = base_method.returns
        if declared_type is None:
            raise NeedsInput(
                f"{source_path}:{base_method.lineno} `{qualname}` needs a return annotation to type the class attribute",
                NeededInput.SOURCE_CHANGE,
            )
        base_definition = _ConstantMethod.of(snapshot, source_path, base.node, base_method)
        members = [base_definition]
        answered_family = AnsweredMethod(snapshot, base, base_method)
        classes = snapshot.required_class_family_index.classes_by_symbol
        for symbol in sorted(answered_family.descendants):
            declaration = classes[symbol]
            member = ResolvedClassTarget.from_rewrite_target(
                snapshot, SourceRewriteTarget.for_symbol(declaration.file_path, declaration.qualname)
            )
            if name not in {node.name for node in FunctionDefinition.within(member.node.body)}:
                continue
            definition = _ConstantMethod.of(
                snapshot, declaration.file_path, member.node, self._declared(member.node, name, declaration.qualname)
            )
            definition.require_value()
            members.append(definition)
        if len({definition.accessor for definition in members}) != 1:
            raise NeedsInput(
                f"`{qualname}` is a method in some members and a property in others", NeededInput.SOURCE_CHANGE
            )
        if len(members) < 2:
            raise NeedsInput(f"`{qualname}` has no member that overrides it", NeededInput.SOURCE_CHANGE)
        answered = (AnsweredProperty if "property" in base_definition.accessor else AnsweredMethod)(
            snapshot, base, base_method
        )
        _MethodNameStrings.require_none(answered)
        replacements: dict[str, list[tuple[tuple[int, int], str]]] = {}
        base_source = snapshot.sources_by_file_path[source_path]
        type_text = ast.get_source_segment(base_source, declared_type) or ast.unparse(declared_type)
        for definition in members:
            source = snapshot.sources_by_file_path[definition.file_path]
            replacements.setdefault(definition.file_path, []).append(
                (
                    definition.span(SourceTextGeometry(source)),
                    definition.declaration(source, type_text)
                    if definition is base_definition
                    else definition.assignment(source),
                )
            )
        if "property" not in base_definition.accessor:
            for use in answered.answering_calls():
                call = ExpressionReference.decoded(use.node)
                if call.arguments or call.keywords.entries:
                    raise NeedsInput(f"{use.where} calls `{name}` with arguments", NeededInput.SOURCE_CHANGE)
                source = snapshot.sources_by_file_path[use.file_path]
                offsets = SourceTextGeometry(source).required_node_offsets(use.node)
                replacements.setdefault(use.file_path, []).append(
                    (offsets, ast.get_source_segment(source, use.attribute) or ast.unparse(use.attribute))
                )
        rationale = self.rationale or f"State `{qualname}` once as a class attribute."
        edits: list[NominalSourceEdit] = [
            SourceTextGeometry(snapshot.sources_by_file_path[file_path]).nominal_edit(
                file_path=file_path,
                replacements=tuple(
                    SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text)
                    for (start, end), text in sorted(file_replacements)
                ),
                rationale=rationale,
            )
            for file_path, file_replacements in replacements.items()
        ]
        edits.extend(
            self.required_import_mutations(
                source_path,
                import_source="from typing import ClassVar",
                default_rationale="The base declares the attribute as a `ClassVar`.",
            )
        )
        return tuple(edits)

    @staticmethod
    def _declared(class_node: ast.ClassDef, name: str, where: str) -> ast.FunctionDef:
        method = next((node for node in FunctionDefinition.within(class_node.body) if node.name == name), None)
        if method is None or not isinstance(method, ast.FunctionDef):
            raise NeedsInput(f"{where} declares no plain method `{name}`", NeededInput.SOURCE_CHANGE)
        return method
