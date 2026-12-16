"""Whose field a foreign absence probe reads, and how that owner was found.

A probe `receiver.field is None` restates a state of the receiver's class. The
owner is that class. Per module the receiver is recorded as its declared
receiver path (`DeclaredPathProbeOwner`, `declared_receivers.ReceiverPath`);
across the scan the path resolves through the declarations alone to the class
(`ResolvedProbeOwner`) or the classes of one family (`DeclaredFamilyProbeOwner`).
A receiver no declaration types waits for the type checker's answer
(`UndeclaredProbeOwner`, then `TypeCheckerProbeOwner`); `UnresolvedProbeOwner`
says which step failed.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactRepositoryPublicExposureIndex,
    PROPERTY_DECORATORS,
    module_import_aliases,
    installed_class_declarations_declaration,
    is_nominal_non_protocol_class,
)
from nominal_refactor_advisor.declared_receivers import (
    DeclaredReceiverTyping,
    ReceiverPath,
    ReceiverPathBuilder,
)
from nominal_refactor_advisor.lexical_bindings import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ScopeBindingCollector,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput


@dataclass(frozen=True)
class ReceiverSpan:
    """Where a probe's receiver expression is, as the type checker addresses it."""

    file_path: str
    line: int
    column: int
    end_line: int
    end_column: int

    @classmethod
    def of(cls, file_path: str, node: ast.expr) -> ReceiverSpan:
        return cls(
            file_path,
            node.lineno,
            node.col_offset,
            node.end_lineno or node.lineno,
            node.end_col_offset or node.col_offset,
        )

    @property
    def location(self) -> str:
        """`file:line:column:end_line:end_column`, one-based columns, end inclusive."""

        return (
            f"{self.file_path}:{self.line}:{self.column + 1}:"
            f"{self.end_line}:{self.end_column}"
        )


@dataclass(frozen=True)
class ScannedClasses:
    """The scan's classes by qualified symbol."""

    by_symbol: Mapping[str, CompactIndexedClass]

    @cached_property
    def _by_file_qualname(self) -> dict[tuple[str, str], str]:
        return {
            (indexed.file_path, indexed.qualname): symbol
            for symbol, indexed in self.by_symbol.items()
        }

    def enclosing_class_symbol(self, file_path: str, symbol: str) -> str | None:
        """The innermost scanned class enclosing a method or nested function `symbol`."""

        by_file_qualname = self._by_file_qualname
        if (file_path, symbol) in by_file_qualname:
            return None
        candidate = symbol.rpartition(".")[0]
        while candidate:
            found = by_file_qualname.get((file_path, candidate))
            if found is not None:
                return found
            candidate = candidate.rpartition(".")[0]
        return None

    def is_ancestor_or_self(
        self, ancestor_symbol: str, descendant_symbol: str
    ) -> bool:
        """Whether `ancestor_symbol` equals `descendant_symbol` or is a resolved base of it."""

        if ancestor_symbol == descendant_symbol:
            return True
        pending = [descendant_symbol]
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            indexed = self.by_symbol.get(current)
            if indexed is None:
                continue
            for base_symbol in indexed.resolved_base_symbols:
                if base_symbol == ancestor_symbol:
                    return True
                if base_symbol not in seen:
                    pending.append(base_symbol)
        return False

    def enclosing_scope(self, file_path: str, symbol: str) -> EnclosingClassScope:
        """Scope owning the probe site's enclosing scanned class family, if any."""

        enclosing = self.enclosing_class_symbol(file_path, symbol)
        if enclosing is None:
            return _NO_ENCLOSING_CLASS_SCOPE
        return ScannedEnclosingClassScope(self, enclosing)

    def describe_field(self, qualified_name: str, field_name: str) -> str:
        if qualified_name not in self.by_symbol:
            return f"owner `{qualified_name}` is not a scanned class"
        owner = self.by_symbol[qualified_name]
        where = f"`{qualified_name}` ({owner.file_path}:{owner.line})"
        for member in owner.direct_member_declarations:
            if member.name == field_name:
                return (
                    f"owner {where} declares `{field_name}: "
                    f"{member.annotation_expression}`"
                )
        return f"owner {where} declares no `{field_name}` directly"


class EnclosingClassScope(ABC):
    """Whether a scanned class symbol belongs to the probe site's enclosing class family."""

    @abstractmethod
    def owns(self, symbol: str) -> bool:
        raise NotImplementedError


class NoEnclosingClassScope(EnclosingClassScope):
    """Probe site outside any scanned class (module-level or top-level function)."""

    def owns(self, symbol: str) -> bool:
        del symbol
        return False


@dataclass(frozen=True)
class ScannedEnclosingClassScope(EnclosingClassScope):
    """Probe site inside `enclosing_symbol`, owning itself and every subclass."""

    classes: ScannedClasses
    enclosing_symbol: str

    def owns(self, symbol: str) -> bool:
        return self.classes.is_ancestor_or_self(self.enclosing_symbol, symbol)


_NO_ENCLOSING_CLASS_SCOPE = NoEnclosingClassScope()


@dataclass(frozen=True)
class ProbeOwnerContext:
    """The scan's classes and the type checker's owners for unannotated receivers."""

    classes: ScannedClasses
    typed: Mapping[ReceiverSpan, ProbeOwner]
    typing: DeclaredReceiverTyping


class ProbeOwner(ABC):
    """The declared class whose field a foreign absence probe reads, or why none is known."""

    @abstractmethod
    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        raise NotImplementedError

    def type_checker_spans(self) -> tuple[ReceiverSpan, ...]:
        """Receivers this owner needs the type checker for: none once it is known."""

        return ()

    def resolved(self, typing: DeclaredReceiverTyping) -> ProbeOwner:
        """This owner once the scan's declarations have typed it: itself, unless a path."""

        return self

    def resolved_in(self, context: ProbeOwnerContext) -> ProbeOwner:
        """This owner once both declarations and any type-checker answers are applied."""

        return self

    def class_symbols(self) -> tuple[str, ...]:
        """The scanned class the receiver is known to be, if any."""

        return ()

    def instance_class_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]:
        """Scanned class symbols when declarations prove this receiver is an instance."""

        del typing
        return ()

    def is_foreign_scanned_owner(
        self,
        classes: ScannedClasses,
        scope: EnclosingClassScope,
        *,
        external_decoded: Callable[[str], bool] = lambda _: False,
    ) -> bool:
        """Whether probing this owner restates state of a scanned class outside
        `scope` (or an unresolved/top-type/decoded-external receiver)."""

        del classes, scope, external_decoded
        return True


@dataclass(frozen=True)
class ResolvedProbeOwner(ProbeOwner):
    """The receiver's declared annotation binds to this qualified class."""

    qualified_name: str

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        return context.classes.describe_field(self.qualified_name, field_name)

    def class_symbols(self) -> tuple[str, ...]:
        return (self.qualified_name,)

    def is_foreign_scanned_owner(
        self,
        classes: ScannedClasses,
        scope: EnclosingClassScope,
        *,
        external_decoded: Callable[[str], bool] = lambda _: False,
    ) -> bool:
        if self.qualified_name == "builtins.object":
            return True
        if self.qualified_name not in classes.by_symbol:
            return external_decoded(self.qualified_name)
        return not scope.owns(self.qualified_name)


@dataclass(frozen=True)
class TypeCheckerProbeOwner(ProbeOwner):
    """The type checker infers the receiver as the one scanned class of this name."""

    qualified_name: str
    inferred: str

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        return (
            f"{context.classes.describe_field(self.qualified_name, field_name)} "
            f"(the type checker infers `{self.inferred}`)"
        )

    def class_symbols(self) -> tuple[str, ...]:
        return (self.qualified_name,)

    def is_foreign_scanned_owner(
        self,
        classes: ScannedClasses,
        scope: EnclosingClassScope,
        *,
        external_decoded: Callable[[str], bool] = lambda _: False,
    ) -> bool:
        del classes, external_decoded
        return not scope.owns(self.qualified_name)


@dataclass(frozen=True)
class ExternalProbeOwner(ProbeOwner):
    """The type checker proves the receiver is an instance of external unscanned class(es)."""

    qualified_names: tuple[str, ...]
    inferred: str

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        del field_name, context
        return (
            f"owner external: the type checker infers `{self.inferred}`, "
            "which is not a scanned class"
        )

    def is_foreign_scanned_owner(
        self,
        classes: ScannedClasses,
        scope: EnclosingClassScope,
        *,
        external_decoded: Callable[[str], bool] = lambda _: False,
    ) -> bool:
        del classes, scope
        return any(external_decoded(name) for name in self.qualified_names)


@dataclass(frozen=True)
class UnresolvedProbeOwner(ProbeOwner):
    """No class is known for the receiver; the reason says which step failed."""

    reason: str

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        return f"owner unresolved: {self.reason}"


class ReceiverType(ABC):
    """The type checker's answer for one receiver span."""

    @abstractmethod
    def owner(self, classes: ScannedClasses) -> ProbeOwner:
        raise NotImplementedError

    @abstractmethod
    def require_namespace_unseen(self, read: str, sees: Callable[[str], bool]) -> None:
        """Needs a proof unless no value of the receiver is a class whose namespace
        `sees` admits: every value is an instance that is not a class, or a class of
        families (`type[C]`) none of which `sees`."""

        raise NotImplementedError

    def record_single_inferred_class(self, candidate_symbols):
        """Record this receiver's sole inferred class symbol when present."""
        pass

    def is_provably_non_none(self) -> bool:
        """Whether the type checker proved this receiver cannot be `None` or `Any`/`Unknown`."""
        return False

    def untyped_detail(self) -> str:
        """Why this answer types no receiver, for a refusal to name."""
        return "the type checker gives no type for the receiver"

    def require_inferred(self, context: str) -> InferredReceiverType:
        """Return this receiver as an inferred type, or raise `NeedsInput` naming `context`."""
        raise NeedsInput(f"{context}: {self.untyped_detail()}", NeededInput.PROOF)

    def inferred_instance_classes(self) -> tuple[str, ...]:
        """Inferred class symbols when every runtime value of this receiver is an instance."""
        return ()

    def reaches_method_owner(
        self,
        reaching_symbols: frozenset[str],
        *,
        file_path: str,
        line: int,
        method_name: str,
    ) -> bool:
        """Whether this receiver can bind to a method on `reaching_symbols`, or raise `NeedsInput` if unproved."""
        del reaching_symbols
        raise NeedsInput(
            f"{file_path}:{line} accesses `.{method_name}` on an unproved receiver",
            NeededInput.PROOF,
        )


@dataclass(frozen=True)
class InferredReceiverType(ReceiverType):
    """The type the checker reports, and the classes it is: one for `X`,
    `type[X]` or `X | None`; none or several for anything else."""

    spelled: str
    classes: tuple[str, ...]
    instances: bool
    """Every value is an instance that is not a class: no `type[...]`, metaclass,
    `object`, protocol or unknown type is among what the checker inferred."""
    families: tuple[str, ...]
    """When every value is a class: the classes `C` of `type[C]` it is one of, each
    value being `C` or a subclass; empty when any value is not known so."""
    conjunctions: tuple[tuple[str, ...], ...] = ()
    """Union branches of conjunctive class bounds (`((A, B),)` for `<subclass of A and B>`)."""

    def require_inferred(self, context: str) -> InferredReceiverType:
        del context
        return self

    def require_classes(self, read: str) -> None:
        """Needs input when the checker's answer names no class: a receiver it types as
        `Any` is usually an annotation naming something its module never binds."""

        if not self.classes:
            raise NeedsInput(
                f"{read}: the type checker types the receiver as `{self.spelled}`, which names no "
                "class; check that the annotation it comes from (on the variable, or on the "
                "attribute it reads) names a class its module imports",
                NeededInput.SOURCE_CHANGE,
            )

    def branch_conjunctions(self) -> tuple[tuple[str, ...], ...]:
        """Union branches of conjunctive class bounds, defaulting to singleton branches."""

        if self.conjunctions:
            return self.conjunctions
        return tuple((symbol,) for symbol in self.classes)

    def require_namespace_unseen(self, read: str, sees: Callable[[str], bool]) -> None:
        if self.instances:
            return
        if not self.families:
            raise NeedsInput(
                f"{read}; the type checker infers `{self.spelled}`, whose values can be classes",
                NeededInput.PROOF,
            )
        if any(sees(family) for family in self.families):
            raise NeedsInput(
                f"{read}; the type checker infers `{self.spelled}`, whose values can be that class",
                NeededInput.PROOF,
            )

    def owner(self, classes: ScannedClasses) -> ProbeOwner:
        match self.classes:
            case (symbol,) if symbol in classes.by_symbol:
                return TypeCheckerProbeOwner(symbol, self.spelled)
            case symbols if (
                symbols
                and self.instances
                and all(
                    symbol != "builtins.object" and symbol not in classes.by_symbol
                    for symbol in symbols
                )
            ):
                return ExternalProbeOwner(symbols, self.spelled)
            case (_,):
                return UnresolvedProbeOwner(
                    f"the type checker infers `{self.spelled}`, which is not a scanned class"
                )
        return UnresolvedProbeOwner(
            f"the type checker infers `{self.spelled}`, not one class"
        )

    def record_single_inferred_class(self, candidate_symbols):
        if len(self.classes) == 1:
            candidate_symbols.add(self.classes[0])

    def inferred_instance_classes(self) -> tuple[str, ...]:
        return self.classes if self.instances else ()

    def is_provably_non_none(self) -> bool:
        return bool(self.spelled) and not re.search(
            r"\b(?:None|NoneType|Any|Unknown|object)\b", self.spelled
        )

    def reaches_method_owner(
        self,
        reaching_symbols: frozenset[str],
        *,
        file_path: str,
        line: int,
        method_name: str,
    ) -> bool:
        candidates = (*self.classes, *self.families)
        if not candidates and re.search(
            r"\b(?:Any|Unknown|object)\b", self.spelled
        ):
            raise NeedsInput(
                f"{file_path}:{line} accesses `.{method_name}` on `{self.spelled}`",
                NeededInput.PROOF,
            )
        return any(sym in reaching_symbols for sym in candidates)


@dataclass(frozen=True)
class FailedReceiverType(ReceiverType):
    """The type checker gave no type: not installed, the build failed, or it typed nothing there."""

    reason: str

    def require_namespace_unseen(self, read: str, sees: Callable[[str], bool]) -> None:
        raise NeedsInput(f"{read}; type checker: {self.reason}", NeededInput.PROOF)

    def untyped_detail(self) -> str:
        return f"the type checker gives no type for the receiver ({self.reason})"

    def owner(self, classes: ScannedClasses) -> ProbeOwner:
        return UnresolvedProbeOwner(f"type checker: {self.reason}")


@dataclass(frozen=True)
class DeclaredFamilyProbeOwner(ProbeOwner):
    """The receiver's declarations admit these classes, all of one family."""

    qualified_names: tuple[str, ...]

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        return "; ".join(
            context.classes.describe_field(name, field_name)
            for name in self.qualified_names
        )

    def class_symbols(self) -> tuple[str, ...]:
        return self.qualified_names

    def is_foreign_scanned_owner(
        self,
        classes: ScannedClasses,
        scope: EnclosingClassScope,
        *,
        external_decoded: Callable[[str], bool] = lambda _: False,
    ) -> bool:
        if not self.qualified_names or any(
            name == "builtins.object" for name in self.qualified_names
        ):
            return True
        scanned = tuple(
            name for name in self.qualified_names if name in classes.by_symbol
        )
        if not scanned:
            return any(external_decoded(name) for name in self.qualified_names)
        return not all(scope.owns(symbol) for symbol in scanned)


@dataclass(frozen=True)
class UndeclaredProbeOwner(ProbeOwner):
    """No declaration types the receiver: its owner is whatever the type checker infers."""

    reason: str
    span: ReceiverSpan

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        return context.typed[self.span].describe(field_name, context)

    def resolved_in(self, context: ProbeOwnerContext) -> ProbeOwner:
        return context.typed.get(self.span, self)

    def type_checker_spans(self) -> tuple[ReceiverSpan, ...]:
        return (self.span,)


@dataclass(frozen=True)
class DeclaredPathProbeOwner(ProbeOwner):
    """A receiver as its module declares it; the scan's declarations resolve the path."""

    path: ReceiverPath
    span: ReceiverSpan

    def resolved(self, typing: DeclaredReceiverTyping) -> ProbeOwner:
        declared = self.path.declared(typing)
        match declared.class_symbols():
            case ("builtins.object",):
                return UndeclaredProbeOwner("declared as `object`", self.span)
            case (symbol,):
                return ResolvedProbeOwner(symbol)
            case ():
                return UndeclaredProbeOwner(declared.why_no_class(), self.span)
            case symbols:
                return DeclaredFamilyProbeOwner(symbols)

    def describe(self, field_name: str, context: ProbeOwnerContext) -> str:
        return self.resolved(context.typing).describe(field_name, context)

    def resolved_in(self, context: ProbeOwnerContext) -> ProbeOwner:
        return self.resolved(context.typing).resolved_in(context)

    def instance_class_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]:
        return self.path.declared(typing).instance_symbols()

    def outside_family_symbols(
        self, typing: DeclaredReceiverTyping, family: frozenset[str]
    ) -> tuple[str, ...]:
        """Declared scanned instance symbols of this expression that lie outside `family`."""

        return tuple(
            symbol
            for symbol in self.path.declared(typing).instance_symbols()
            if symbol not in family
        )


@dataclass(frozen=True)
class ProbeOwnerResolver(ParsedModuleFact):
    """Records each probe receiver as the path its module declares it by."""

    file_path: str
    builder: ReceiverPathBuilder

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> ProbeOwnerResolver:
        return cls(
            parsed_module.file_path,
            ReceiverPathBuilder(
                parsed_module.module_name,
                parsed_module.module,
                module_import_aliases(parsed_module),
                parsed_module.syntax_index.parent_index,
            ),
        )

    @classmethod
    def of(cls, parsed_module: ParsedModule) -> ProbeOwnerResolver:
        return parsed_module.fact(cls)

    def owner(self, receiver: ast.expr) -> DeclaredPathProbeOwner:
        return DeclaredPathProbeOwner(
            self.builder.path_of(receiver), ReceiverSpan.of(self.file_path, receiver)
        )


_EMPTY_EXPOSURE_INDEX = CompactRepositoryPublicExposureIndex(())
_PROTOCOL_BASES = frozenset(("typing.Protocol", "typing_extensions.Protocol"))


@dataclass
class MethodOwnerReceiverProof:
    """Decides whether a receiver expression can dispatch to `reaching_symbols`,
    using mypy first and falling back to declared/installed receiver types when
    mypy degrades an unfollowed import to `Any`/`Unknown`/`object`."""

    class_index: CompactClassFamilyIndex
    declared_typing: DeclaredReceiverTyping
    reaching_symbols: frozenset[str]
    _ancestors: frozenset[str] | None = None
    _scanned_modules: frozenset[str] | None = None
    _nominal_cache: dict[str, bool] | None = None

    def _collect_installed_ancestors(self, seed_names: set[str], target: set[str]) -> None:
        pending = [
            name
            for name in seed_names
            if name != "builtins.object" and name not in self.class_index.classes_by_symbol
        ]
        seen: set[str] = set(pending)
        while pending:
            current = pending.pop()
            decl = installed_class_declarations_declaration(current, _EMPTY_EXPOSURE_INDEX)
            if decl is None:
                continue
            for ref in decl.base_references:
                base_name = ref.qualified_name
                if base_name == "builtins.object":
                    continue
                target.add(base_name)
                if base_name not in seen and base_name not in self.class_index.classes_by_symbol:
                    seen.add(base_name)
                    pending.append(base_name)

    def _reaching_ancestors(self) -> frozenset[str]:
        if self._ancestors is None:
            ancestors: set[str] = set(self.reaching_symbols)
            authority = self.class_index.declared_mro_authority
            for symbol in self.reaching_symbols:
                mro = authority.resolve(symbol).mro_type
                if mro is not None:
                    for decl in mro.declarations:
                        ancestors.add(decl.symbol)
                        ancestors.update(ref.qualified_name for ref in decl.base_references)
                indexed = self.class_index.class_for(symbol)
                if indexed is not None:
                    ancestors.update(ref.qualified_name for ref in indexed.base_references)
            self._collect_installed_ancestors(set(ancestors), ancestors)
            self._ancestors = frozenset(ancestors)
        return self._ancestors

    def _is_nominal_class(self, qualified_name: str) -> bool:
        if self._nominal_cache is None:
            self._nominal_cache = {}
        cached = self._nominal_cache.get(qualified_name)
        if cached is not None:
            return cached
        if qualified_name in {"builtins.object", "typing.Any", "typing_extensions.Any"}:
            result = False
        elif qualified_name in self.class_index.classes_by_symbol:
            ancestors: set[str] = set()
            authority = self.class_index.declared_mro_authority
            mro = authority.resolve(qualified_name).mro_type
            if mro is not None:
                for decl in mro.declarations:
                    ancestors.add(decl.symbol)
                    ancestors.update(ref.qualified_name for ref in decl.base_references)
            indexed = self.class_index.class_for(qualified_name)
            if indexed is not None:
                ancestors.update(ref.qualified_name for ref in indexed.base_references)
            self._collect_installed_ancestors(set(ancestors), ancestors)
            result = not bool(ancestors & _PROTOCOL_BASES)
        else:
            if self._scanned_modules is None:
                self._scanned_modules = frozenset(
                    decl.module_name for decl in self.class_index.classes_by_symbol.values()
                )
            if qualified_name.rpartition(".")[0] in self._scanned_modules:
                result = False
            else:
                result = is_nominal_non_protocol_class(
                    qualified_name, _EMPTY_EXPOSURE_INDEX
                )
        self._nominal_cache[qualified_name] = result
        return result

    @staticmethod
    def _name_shadowed_in_enclosing_scopes(
        parsed_module: ParsedModule, node: ast.AST, name: str
    ) -> bool:
        parents = parsed_module.syntax_index.parent_index
        current = parents.get(node)
        while current is not None and not isinstance(current, ast.Module):
            match current:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                    if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(current):
                        return True
                    body = current.body if isinstance(current.body, list) else [current.body]
                    collector = ScopeBindingCollector()
                    for statement in body:
                        collector.visit(statement)
                    if name in collector.binding_nodes:
                        return True
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    collector = ScopeBindingCollector()
                    for generator in current.generators:
                        collector.visit(generator.target)
                    if name in collector.binding_nodes:
                        return True
                case ast.ClassDef():
                    collector = ScopeBindingCollector()
                    for statement in current.body:
                        collector.visit(statement)
                    if name in collector.binding_nodes:
                        return True
            current = parents.get(current)
        return False

    @classmethod
    def _is_unshadowed_imported_module(
        cls, parsed_module: ParsedModule, receiver_expr: ast.expr
    ) -> bool:
        """True when `receiver_expr` is an unshadowed `import`-bound module (or submodule
        chain such as `email.message`), which can never be an instance of a scanned class."""

        root: ast.expr = receiver_expr
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return False
        name = root.id
        imported_roots: set[str] = set()
        for statement in parsed_module.module.body:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    imported_roots.add(alias.asname or alias.name.split(".", 1)[0])
        if name not in imported_roots:
            return False
        non_import_collector = ScopeBindingCollector()
        for statement in parsed_module.module.body:
            if not isinstance(statement, ast.Import):
                non_import_collector.visit(statement)
        if name in non_import_collector.binding_nodes:
            return False
        return not cls._name_shadowed_in_enclosing_scopes(parsed_module, receiver_expr, name)

    def _is_disjoint_super_receiver(
        self, parsed_module: ParsedModule, receiver_expr: ast.expr
    ) -> bool:
        """True when `receiver_expr` is an unshadowed zero-arg `super()` inside a scanned
        class whose own and descendant MROs are completely disjoint from `reaching_symbols`."""

        match receiver_expr:
            case ast.Call(func=ast.Name(id="super"), args=[], keywords=[]):
                pass
            case _:
                return False
        module_collector = ScopeBindingCollector()
        for statement in parsed_module.module.body:
            module_collector.visit(statement)
        if "super" in module_collector.binding_nodes:
            return False
        if self._name_shadowed_in_enclosing_scopes(parsed_module, receiver_expr, "super"):
            return False
        parents = parsed_module.syntax_index.parent_index
        class_names: list[str] = []
        current = parents.get(receiver_expr)
        while current is not None:
            if isinstance(current, ast.ClassDef):
                class_names.append(current.name)
            current = parents.get(current)
        if not class_names:
            return False
        enclosing_symbol = f"{parsed_module.module_name}.{'.'.join(reversed(class_names))}"
        if self.class_index.class_for(enclosing_symbol) is None:
            return False
        for symbol in (enclosing_symbol, *self.class_index.descendant_symbols(enclosing_symbol)):
            if symbol in self.reaching_symbols:
                return False
            if self.reaching_symbols.intersection(self.class_index.ancestor_symbols(symbol)):
                return False
        return True

    def _is_order_compared_non_call(
        self, parsed_module: ParsedModule, receiver_expr: ast.expr, method_name: str
    ) -> bool:
        """True when `receiver_expr.<method_name>` is directly compared with `<`, `<=`,
        `>`, or `>=` (never called) while every reaching declaration of `method_name` is
        a plain method (Python bound methods do not support ordering comparisons)."""

        parents = parsed_module.syntax_index.parent_index
        parent = parents.get(receiver_expr)
        match parent:
            case ast.Attribute(value=value, attr=attr) if (
                value is receiver_expr and attr == method_name
            ):
                pass
            case _:
                return False
        grandparent = parents.get(parent)
        match grandparent:
            case ast.Compare(ops=ops) if any(
                isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in ops
            ):
                pass
            case _:
                return False
        found_method = False
        checked: set[str] = set()
        for symbol in self.reaching_symbols:
            for owner_symbol in (symbol, *self.class_index.ancestor_symbols(symbol)):
                if owner_symbol in checked:
                    continue
                checked.add(owner_symbol)
                indexed = self.class_index.class_for(owner_symbol)
                if indexed is None:
                    continue
                for decl in indexed.body_declarations:
                    if decl.name != method_name:
                        continue
                    if not decl.kind.is_method:
                        return False
                    if any(
                        qualified in PROPERTY_DECORATORS
                        for _, qualified in decl.bindings
                    ):
                        return False
                    found_method = True
        return found_method

    def declared_verdict(
        self,
        parsed_module: ParsedModule,
        receiver_expr: ast.expr,
        *,
        method_name: str,
    ) -> bool | None:
        """Fast static verdict on whether `receiver_expr.<method_name>` can reach
        `self.reaching_symbols`, before falling back to mypy."""

        declared = (
            ProbeOwnerResolver.of(parsed_module)
            .builder.path_of(receiver_expr)
            .declared(self.declared_typing)
        )
        verdict = declared.reaches_method_owner(
            self.reaching_symbols,
            self._reaching_ancestors(),
            self._is_nominal_class,
        )
        if verdict is not None:
            return verdict
        if self._is_unshadowed_imported_module(parsed_module, receiver_expr):
            return False
        if self._is_disjoint_super_receiver(parsed_module, receiver_expr):
            return False
        if self._is_order_compared_non_call(parsed_module, receiver_expr, method_name):
            return False
        return None

    def reaches(
        self,
        answer: ReceiverType | None,
        parsed_module: ParsedModule,
        receiver_expr: ast.expr,
        *,
        method_name: str,
        line: int,
    ) -> bool:
        try:
            if answer is None:
                raise NeedsInput(
                    f"{parsed_module.file_path}:{line} accesses `.{method_name}` on an unproved receiver",
                    NeededInput.PROOF,
                )
            return answer.reaches_method_owner(
                self.reaching_symbols,
                file_path=parsed_module.file_path,
                line=line,
                method_name=method_name,
            )
        except NeedsInput:
            verdict = self.declared_verdict(
                parsed_module, receiver_expr, method_name=method_name
            )
            if verdict is not None:
                return verdict
            raise


__all__ = (
    "DeclaredFamilyProbeOwner",
    "DeclaredPathProbeOwner",
    "EnclosingClassScope",
    "ExternalProbeOwner",
    "FailedReceiverType",
    "InferredReceiverType",
    "MethodOwnerReceiverProof",
    "NoEnclosingClassScope",
    "ProbeOwner",
    "ProbeOwnerContext",
    "ProbeOwnerResolver",
    "ReceiverSpan",
    "ReceiverType",
    "ResolvedProbeOwner",
    "ScannedClasses",
    "ScannedEnclosingClassScope",
    "TypeCheckerProbeOwner",
    "UndeclaredProbeOwner",
    "UnresolvedProbeOwner",
)
