"""Turn a strict getter and a lenient view of it into one fact with a known/unknown state."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.foreign_family import AttributeAccess, BooleanOperation, Expression, ForeignFamily, FunctionDefinition, NestedScope, ReturnStatement
from nominal_refactor_advisor.name_algebra import ClassNameAlgebra
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import FamilySuperReads

Method = ast.FunctionDef | ast.AsyncFunctionDef


def _methods(body: Iterable[ast.AST]) -> Iterator[Method]:
    return cast(Iterator[Method], FunctionDefinition.within(body))


class _OrOperator(ForeignFamily):
    members = (ast.Or,)


@dataclass(frozen=True)
class _Conversion:
    """The call the lenient view wraps the strict value in; empty when it is the value."""

    callee: str = ""

    def applied(self, value: str) -> str:
        return f"{self.callee}({value})" if self.callee else value


@dataclass(frozen=True)
class _StrictRead:
    """`CONV(self.STRICT(args))`, or `self.STRICT(args)` itself: the lenient view of the
    strict value. `conversion` is the call wrapping it, absent when none does."""

    call: ast.expr
    conversion: _Conversion

    inherited: bool = False
    """`super().LENIENT(...)`: the parent's view, already the fact after the rewrite."""

    @classmethod
    def of(cls, expression: ast.expr, strict: str, lenient: str) -> _StrictRead | None:
        if cls._calls_parent_view(expression, lenient):
            return cls(expression, _Conversion(), inherited=True)
        reference = ExpressionReference.decoded(expression)
        if reference.callee.attribute_chain == ("self", strict):
            return cls(expression, _Conversion())
        if len(reference.arguments) == 1 and not reference.keywords.entries:
            inner = reference.arguments[0]
            if ExpressionReference.decoded(inner).callee.attribute_chain == ("self", strict):
                return cls(inner, _Conversion(ast.unparse(reference.callee.referenced)))
        return None

    @staticmethod
    def _calls_parent_view(expression: ast.expr, lenient: str) -> bool:
        access = next(AttributeAccess.within((ExpressionReference.decoded(expression).callee.referenced,)), None)
        return (
            access is not None
            and access.attr == lenient
            and ExpressionReference.decoded(access.value).callee.attribute_chain == ("super",)
        )


@dataclass(frozen=True)
class _LenientShape:
    """One family declaration of the lenient method whose every `return` gives the strict
    value (`CONV(self.STRICT(...))`, `super().LENIENT(...)`, or `CONV(...) or D`) or one
    sentinel: the explicit unknown. Its other statements (locals, guards, `try`) stay."""

    file_path: str
    method: Method
    known: tuple[ast.expr, ...]
    """Each returned expression that answers the strict value."""
    unknown: tuple[ast.expr, ...]
    """Each returned sentinel."""
    or_fallbacks: tuple[ast.BoolOp, ...] = ()
    """Each returned `CONV(self.STRICT(...)) or D`: known when truthy, else unknown."""

    @classmethod
    def of(cls, file_path: str, method: Method, strict: str, lenient: str) -> _LenientShape:
        where = f"{file_path}:{method.lineno} `{method.name}`"
        known: list[ast.expr] = []
        unknown: list[ast.expr] = []
        fallbacks: list[ast.BoolOp] = []
        for statement in _returns(method.body):
            value = statement.value
            if value is None:
                raise NeedsInput(f"{where} line {statement.lineno} returns nothing", NeededInput.SOURCE_CHANGE)
            fallback = _strict_or(value, strict, lenient)
            if fallback is not None:
                fallbacks.append(fallback)
                unknown.append(fallback.values[1])
            elif _StrictRead.of(value, strict, lenient) is not None:
                known.append(value)
            else:
                unknown.append(value)
        if not known and not fallbacks:
            raise NeedsInput(
                f"{where} never returns `{strict}`'s value; this lenient view computes its own fact, "
                f"and merging it into `{strict}` would erase that distinction",
                NeededInput.SOURCE_CHANGE,
            )
        return cls(file_path, method, tuple(known), tuple(unknown), tuple(fallbacks))

    def require_sentinel(self, sentinel: str) -> None:
        """Every non-strict return is the family's one unknown sentinel."""

        for value in self.unknown:
            if ast.unparse(value) != sentinel:
                raise NeedsInput(
                    f"{self.file_path}:{value.lineno} `{self.method.name}` returns `{ast.unparse(value)}`, "
                    f"neither the strict value nor the unknown `{sentinel}`: this view computes its own fact",
                    NeededInput.SOURCE_CHANGE,
                )


def _strict_or(value: ast.expr, strict: str, lenient: str) -> ast.BoolOp | None:
    """`CONV(self.STRICT(...)) or D`: the strict view, or the sentinel when it is falsy."""

    either = next(BooleanOperation.within((value,)), None)
    if either is None or next(_OrOperator.within((either.op,)), None) is None:
        return None
    first, *rest = either.values
    strict_first = len(rest) == 1 and _StrictRead.of(first, strict, lenient) is not None
    return cast(ast.BoolOp, either) if strict_first else None


def _returns(statements: Iterable[ast.AST]) -> Iterator[ast.Return]:
    for statement in statements:
        if next(NestedScope.within((statement,)), None) is not None:
            continue
        found = next(ReturnStatement.within((statement,)), None)
        if found is not None:
            yield cast(ast.Return, found)
            continue
        yield from _returns(ast.iter_child_nodes(statement))


@dataclass(frozen=True, kw_only=True)
class MergeFactPairOperation(RepositorySourceReprovedOperation):
    """A family answers one fact twice: STRICT returns it or raises, and LENIENT returns
    a view of STRICT's value or a sentinel when the fact is explicitly unknown. Make them
    one fact: a state family `New` (`KnownNew(value)` / `UnknownNew()`, each answering
    `require()` and `view()`), and one family method `new(...) -> New` in LENIENT's place,
    built from the same guards; every `h.LENIENT(...)` becomes `h.new(...).view()`.

    Proved per declaration of LENIENT (base and overrides): every `return` gives
    `CONV(self.STRICT(...))`, `super().LENIENT(...)`, `CONV(self.STRICT(...)) or D`, or the
    one sentinel D; locals, guards and `try` around them stay. Refuses, naming the line, a
    declaration that returns any other value (it computes its own fact) (a separate fact: merging it would erase the distinction); a
    conversion or sentinel that differs between declarations; no sentinel at all (the
    view is a pure forwarder: inline-forwarder deletes it)."""

    strict: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    new_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        qualname = self.target.qualname
        if qualname is None or "." not in qualname:
            raise NeedsInput("merge_fact_pair needs a Class.lenient_method target", NeededInput.OPERATION)
        source_path = self.required_source_path(snapshot, self.operation_key())
        class_name, lenient = qualname.rsplit(".", 1)
        base = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name))
        base_lenient = self._declared(base.node, lenient, f"{source_path}:{base.node.lineno} `{class_name}`")
        base_strict = self._declared(base.node, self.strict, f"{source_path}:{base.node.lineno} `{class_name}`")
        strict_type, view_type = base_strict.returns, base_lenient.returns
        if strict_type is None or view_type is None:
            raise NeedsInput(
                f"{source_path}:{base.node.lineno} `{self.strict}` and `{lenient}` need return annotations "
                "to type the fact's `require()` and `view()`",
                NeededInput.SOURCE_CHANGE,
            )
        classes = snapshot.required_class_family_index.classes_by_symbol
        declarations = [_LenientShape.of(source_path, base_lenient, self.strict, lenient)]
        for symbol in sorted(snapshot.required_class_family_index.descendant_symbols(base.required_symbol(snapshot))):
            member = classes[symbol]
            node = ResolvedClassTarget.from_rewrite_target(
                snapshot, SourceRewriteTarget.for_symbol(member.file_path, member.qualname)
            ).node
            method = next((method for method in _methods(node.body) if method.name == lenient), None)
            if method is not None:
                declarations.append(_LenientShape.of(member.file_path, method, self.strict, lenient))
        conversions = {
            read.conversion
            for declaration in declarations
            for known in declaration.known
            if (read := _StrictRead.of(known, self.strict, lenient)) is not None and not read.inherited
        }
        sentinels = {ast.unparse(unknown) for unknown in declarations[0].unknown} or {
            ast.unparse(unknown) for declaration in declarations[1:] for unknown in declaration.unknown[:1]
        }
        if len(conversions) > 1:
            raise NeedsInput(
                f"`{lenient}` converts `{self.strict}`'s value differently across the family: "
                f"{sorted(conversion.callee or 'itself' for conversion in conversions)}",
                NeededInput.SOURCE_CHANGE,
            )
        if len(sentinels) != 1:
            raise NeedsInput(
                f"`{lenient}` returns {'no' if not sentinels else 'different'} unknown sentinels "
                f"({sorted(sentinels)}); with none it is a plain view: `nra codemod inline-forwarder` deletes it",
                NeededInput.SOURCE_CHANGE,
            )
        conversion = next(iter(conversions), _Conversion())
        sentinel = next(iter(sentinels))
        for declaration in declarations:
            declaration.require_sentinel(sentinel)
        fact = ClassNameAlgebra.pascal_identifier(self.new_name)
        names = _FactNames(fact, f"Known{fact}", f"Unknown{fact}", self.new_name)
        edits: dict[str, list[tuple[int, int, str]]] = {}
        for declaration in declarations:
            self._rewrite_declaration(snapshot, declaration, names, lenient, conversion, edits)
        inside = {id(node) for declaration in declarations for node in ast.walk(declaration.method)}
        answered = FamilySuperReads(snapshot, base, base_lenient)
        for use in answered.answering_calls():
            if id(use.node) in inside:
                continue
            source = snapshot.sources_by_file_path[use.file_path]
            geometry = SourceTextGeometry(source)
            _, attribute_end = geometry.required_node_offsets(use.attribute)
            _, call_end = geometry.required_node_offsets(use.node)
            edits.setdefault(use.file_path, []).extend(
                ((attribute_end - len(lenient), attribute_end, self.new_name), (call_end, call_end, ".view()"))
            )
        base_source = snapshot.sources_by_file_path[source_path]
        _, class_end = SourceTextGeometry(base_source).required_node_offsets(base.node)
        line_end = base_source.find("\n", class_end)
        insert_at = len(base_source) if line_end == -1 else line_end + 1
        edits.setdefault(source_path, []).append(
            (
                insert_at,
                insert_at,
                names.declarations(
                    ast.get_source_segment(base_source, strict_type) or ast.unparse(strict_type),
                    ast.get_source_segment(base_source, view_type) or ast.unparse(view_type),
                    conversion,
                    sentinel,
                    self.strict,
                    lenient,
                ),
            )
        )
        rationale = self.rationale or f"`{self.strict}` and `{lenient}` answer one fact: state it once as `{fact}`."
        result: list[NominalSourceEdit] = [
            SourceTextGeometry(snapshot.sources_by_file_path[file_path]).nominal_edit(
                file_path=file_path,
                replacements=tuple(
                    SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text)
                    for start, end, text in sorted(set(file_edits))
                ),
                rationale=rationale,
            )
            for file_path, file_edits in edits.items()
        ]
        for import_source in ("from abc import ABC, abstractmethod", "from dataclasses import dataclass"):
            result.extend(
                self.required_import_mutations(
                    source_path, import_source=import_source, default_rationale=f"`{fact}` is a state family."
                )
            )
        return tuple(result)

    def _rewrite_declaration(
        self,
        snapshot: CodemodSourceSnapshot,
        declaration: _LenientShape,
        names: _FactNames,
        lenient: str,
        conversion: _Conversion,
        edits: dict[str, list[tuple[int, int, str]]],
    ) -> None:
        source = snapshot.sources_by_file_path[declaration.file_path]
        geometry = SourceTextGeometry(source)
        file_edits = edits.setdefault(declaration.file_path, [])
        method_start, _ = geometry.required_node_offsets(declaration.method)
        name_at = source.index(f"def {lenient}", method_start) + len("def ")
        file_edits.append((name_at, name_at + len(lenient), names.method))
        for annotation in Expression.within((declaration.method.returns,)):
            start, end = geometry.required_node_offsets(cast(ast.expr, annotation))
            file_edits.append((start, end, names.family))
        for known in declaration.known:
            read = _StrictRead.of(known, self.strict, lenient)
            assert read is not None
            if read.inherited:
                access = next(AttributeAccess.within((ExpressionReference.decoded(known).callee.referenced,)))
                _, attribute_end = geometry.required_node_offsets(cast(ast.expr, access))
                file_edits.append((attribute_end - len(lenient), attribute_end, names.method))
                continue
            start, end = geometry.required_node_offsets(known)
            strict_text = ast.get_source_segment(source, read.call) or ast.unparse(read.call)
            file_edits.append((start, end, f"{names.known}({strict_text})"))
        fallback_sentinels = {id(fallback.values[1]) for fallback in declaration.or_fallbacks}
        for unknown in declaration.unknown:
            if id(unknown) in fallback_sentinels:
                continue
            start, end = geometry.required_node_offsets(unknown)
            file_edits.append((start, end, f"{names.unknown}()"))
        for fallback in declaration.or_fallbacks:
            read = _StrictRead.of(fallback.values[0], self.strict, lenient)
            assert read is not None
            strict_text = ast.get_source_segment(source, read.call) or ast.unparse(read.call)
            test = conversion.applied(f"(_value := {strict_text})")
            start, end = geometry.required_node_offsets(fallback)
            file_edits.append((start, end, f"{names.known}(_value) if {test} else {names.unknown}()"))

    @staticmethod
    def _declared(class_node: ast.ClassDef, name: str, where: str) -> Method:
        method = next((method for method in _methods(class_node.body) if method.name == name), None)
        if method is None:
            raise NeedsInput(f"{where} declares no method `{name}`", NeededInput.SOURCE_CHANGE)
        return method


@dataclass(frozen=True)
class _FactNames:
    family: str
    known: str
    unknown: str
    method: str

    def declarations(
        self, strict_type: str, view_type: str, conversion: _Conversion, sentinel: str, strict: str, lenient: str
    ) -> str:
        viewed = conversion.applied("self.value")
        return (
            f"\n\nclass {self.family}(ABC):\n"
            f'    """One fact, known or explicitly unknown: `{strict}` raised for the unknown, and\n'
            f'    `{lenient}` answered it with `{sentinel}`."""\n\n'
            f"    @abstractmethod\n"
            f"    def require(self) -> {strict_type}:\n"
            f'        """The value; an unknown fact raises."""\n\n'
            f"    @abstractmethod\n"
            f"    def view(self) -> {view_type}:\n"
            f'        """The value as `{lenient}` gave it, or `{sentinel}` when unknown."""\n\n\n'
            f"@dataclass(frozen=True)\n"
            f"class {self.known}({self.family}):\n"
            f"    value: {strict_type}\n\n"
            f"    def require(self) -> {strict_type}:\n"
            f"        return self.value\n\n"
            f"    def view(self) -> {view_type}:\n"
            f"        return {viewed}\n\n\n"
            f"class {self.unknown}({self.family}):\n"
            f"    def require(self) -> {strict_type}:\n"
            f'        raise LookupError("{self.method} is unknown")\n\n'
            f"    def view(self) -> {view_type}:\n"
            f"        return {sentinel}\n"
        )
