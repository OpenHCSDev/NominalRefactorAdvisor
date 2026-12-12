"""Narrow an unused abstract stub contract to an existing descendant owner."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from functools import cached_property

from nominal_refactor_advisor.ast_tools import statements_without_docstring
from nominal_refactor_advisor.class_index import ABSTRACT_METHOD_DECORATOR
from nominal_refactor_advisor.class_member_lookup import (
    ClassMemberLookupProof,
    ClassNamespaceDelta,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.refactors.class_member_authority import (
    ClassMemberMoveSelection,
    MoveClassMembersOperationABC,
)
from nominal_refactor_advisor.refactors.member_delete import DeletedMember
from nominal_refactor_advisor.source_native_mro import SourceNativeClassMro


@dataclass(frozen=True)
class SunkAbstractMemberReads(DeletedMember):
    """Use the deletion reader proof only for classes losing this declaration."""

    losing_classes: frozenset[str]

    @cached_property
    def family(self) -> frozenset[str]:
        return self.losing_classes


@dataclass(frozen=True, kw_only=True)
class SinkAbstractMethodsToDescendantOperation(MoveClassMembersOperationABC):
    """Narrow unused abstract stub obligations to an existing descendant.

    Removing the obligation from other branches is the requested contract change;
    all remaining reads and every surviving lookup still need their existing proof.
    """

    def selection(self, snapshot: CodemodSourceSnapshot) -> ClassMemberMoveSelection:
        source = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        destination = ResolvedClassTarget.from_rewrite_target(snapshot, self.destination)
        selection = ClassMemberMoveSelection.selected(
            snapshot, source, destination, self.member_names
        )
        index = snapshot.required_class_family_index
        source_symbol = source.required_symbol(snapshot)
        destination_symbol = destination.required_symbol(snapshot)
        if source_symbol not in index.ancestor_symbols(destination_symbol):
            raise ValueError("Abstract-method sink needs an existing nominal descendant")
        context = replace(
            selection.context,
            admitted_decorators=(
                selection.context.admitted_decorators | {ABSTRACT_METHOD_DECORATOR}
            ),
        )
        for member in selection.members:
            match member.statement:
                case ast.FunctionDef() | ast.AsyncFunctionDef() as method:
                    pass
                case _:
                    raise ValueError("Abstract-method sink only moves method declarations")
            if method.name.startswith("__"):
                raise ValueError(
                    "Abstract-method sink does not move runtime hooks or private names"
                )
            match statements_without_docstring(method.body):
                case [ast.Expr(value=ast.Constant(value=value))] if value is Ellipsis:
                    pass
                case _:
                    raise ValueError("Abstract-method sink requires an ellipsis stub body")
            if not all(
                bindings.decorated_by(method, {ABSTRACT_METHOD_DECORATOR})
                for bindings in context.binding_snapshots
            ):
                raise ValueError(
                    "Abstract-method sink requires the same bound abstractmethod decorator"
                )
            member.require_safe_move(context)

        classes = index.classes_by_symbol
        source_declaration = classes[source_symbol]
        destination_declaration = classes[destination_symbol]
        names = frozenset(self.member_names)
        changes = (
            ClassNamespaceDelta(source_declaration, removed_names=names),
            ClassNamespaceDelta(destination_declaration, added_names=names),
        )
        hierarchy = SourceNativeClassMro(snapshot)
        kept = frozenset(
            (destination_symbol, *index.descendant_symbols(destination_symbol))
        )
        losing: dict[str, set[str]] = {name: set() for name in self.member_names}
        for symbol in (source_symbol, *index.descendant_symbols(source_symbol)):
            mro_type = hierarchy.for_source_class(classes[symbol])
            before = ClassMemberLookupProof(mro_type)
            after = ClassMemberLookupProof(mro_type, changes)
            for name in self.member_names:
                previous = before.owner_of(name)
                if previous is source_declaration:
                    if symbol in kept:
                        after.require_owner(name, destination_declaration)
                    else:
                        if after.owner_of(name) is not None:
                            raise ValueError(
                                f"Sinking {name!r} would expose another inherited implementation"
                            )
                        losing[name].add(symbol)
                elif previous is not None:
                    after.require_owner(name, previous)
        for member in selection.members:
            name = member.name
            if name is None:
                raise ValueError("Selected abstract method has no declared name")
            reads = SunkAbstractMemberReads(
                snapshot, source, member.statement, name, frozenset(losing[name])
            )
            reads.require_no_remaining_reads()
            reads.require_no_lookup_by_name()
        return replace(selection, context=context)
