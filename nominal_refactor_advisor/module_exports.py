"""Explicit initial module bindings, separate from source declarations and calls.

A supplied initialized module can contain values with no declaration in its source:
class factories and cached module hooks are ordinary examples. Its namespace owns
those identities. This input does not manufacture source definitions, establish a
factory's execution, or transport a binding to another lookup cut.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from types import ModuleType

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.captured_reference import (
    CapturedNativeObject,
    InitialNativeIsland,
    NativeNamespace,
)


@dataclass(frozen=True)
class InitialModuleExports:
    """Bindings of one actual module supplied in an initial native world.

    The original island owns the namespace and retained objects. A lookup checks
    the current slot against that original capture; it never invokes a hook or
    equates a generated class with an indexed class declaration.
    """

    initial: InitialNativeIsland
    source: ParsedModule

    @property
    def module_name(self) -> str:
        return self.source.module_name

    def __post_init__(self) -> None:
        if self.module_name not in self.initial.modules_by_name:
            raise ValueError("Module export input has no admitted initial module")
        self.namespace.require_admitted(self.initial)

    @property
    def module(self) -> ModuleType:
        return self.initial.modules_by_name[self.module_name]

    @cached_property
    def namespace(self) -> NativeNamespace:
        return self.initial.namespace_for_storage(vars(self.module))

    def member(self, name: str) -> CapturedNativeObject | None:
        """Current initial dictionary slot only; absence is not an attribute verdict."""
        return self.namespace.require_current_member(name)

    @property
    def computed_names(self) -> frozenset[str]:
        """Observed slots absent from the original source declaration index."""
        return self.names.difference(
            LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.source.module.body)
        )

    @property
    def names(self) -> frozenset[str]:
        """Declared string slots, without calling __dir__ or materializing hooks."""
        return frozenset(
            name for name in self.namespace.initial_names if isinstance(name, str)
        )
