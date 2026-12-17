"""Shared domain-role class suffixes and method-name classification helpers.

Kept strictly stdlib-only so both `nra query` (sub-second startup) and
compact detectors / `--diff-base` share one owner with zero duplication.
"""

from __future__ import annotations

from typing import ClassVar

from nominal_refactor_advisor.resident_store import sheddable_lru_cache

DOMAIN_ROLE_SUFFIXES: tuple[str, ...] = (
    "Orchestrator",
    "CachePolicy",
    "CacheStore",
    "Prefetcher",
    "Dispatcher",
    "Controller",
    "Evaluator",
    "Scheduler",
    "Collector",
    "Validator",
    "Pipeline",
    "Registry",
    "Renderer",
    "Profiler",
    "Batcher",
    "Trainer",
    "Manager",
    "Tracker",
    "Planner",
    "Session",
    "Monitor",
    "Builder",
    "Watcher",
    "Sampler",
    "Loader",
    "Runner",
    "Worker",
    "Engine",
    "Router",
    "Writer",
    "Reader",
    "Feeder",
    "Buffer",
    "Cache",
    "Store",
    "Queue",
    "Pool",
)

EXTERNAL_NON_FAMILY_BASES: frozenset[str] = frozenset(
    {
        "Exception",
        "BaseException",
        "Protocol",
        "TypedDict",
        "NamedTuple",
        "Enum",
        "StrEnum",
        "IntEnum",
        "Flag",
        "IntFlag",
    }
)

class NameDispatchConvention:
    """A framework base that calls its subclasses' methods by name.

    The framework declares the contract, not an ancestor method: it composes a
    method name from a prefix and a runtime value (a node class, a message
    type, a reactive attribute) and looks it up on the instance. Subclasses
    that each declare such a method answer different messages; they restate
    nothing a common base could own.
    """

    roots: ClassVar[frozenset[str]]
    """Qualified names of the framework classes that dispatch."""
    prefixes: ClassVar[tuple[str, ...]]
    """The method-name prefixes the framework composes."""

    @classmethod
    def conventions(cls) -> tuple[type[NameDispatchConvention], ...]:
        return tuple(cls.__subclasses__())

    @classmethod
    def dispatches(cls, method_name: str) -> bool:
        return method_name.startswith(cls.prefixes)

    @classmethod
    def root_simple_names(cls) -> frozenset[str]:
        return frozenset(root.rsplit(".", 1)[-1] for root in cls.roots)


class AstNodeVisitorDispatch(NameDispatchConvention):
    """`ast.NodeVisitor.visit` calls `visit_<node class name>`."""

    roots = frozenset({"ast.NodeVisitor", "ast.NodeTransformer"})
    prefixes = ("visit_",)


class TextualMessagePumpDispatch(NameDispatchConvention):
    """Textual's `MessagePump` calls `on_<namespace>_<message>` (and `_on_…`)
    for each message, `watch_`/`compute_`/`validate_` for reactives,
    `action_` for actions and `key_` for key bindings."""

    roots = frozenset({"textual.message_pump.MessagePump"})
    prefixes = tuple(
        f"{private}{verb}_"
        for verb in ("on", "watch", "compute", "validate", "action", "key")
        for private in ("", "_")
    )


VISITOR_BASE_NAMES: frozenset[str] = AstNodeVisitorDispatch.root_simple_names() | {
    "ShallowAstNodeProbe"
}

GENERIC_CONSTRUCTOR_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "of",
        "from_raw",
        "from_dict",
        "from_json",
        "from_wire",
        "from_str",
        "from_text",
        "from_path",
        "parse",
        "decode",
    }
)


@sheddable_lru_cache(maxsize=8_192)
def trailing_role_suffix(class_name: str) -> str | None:
    """Return the longest matching domain role suffix when `class_name` carries a prefix."""

    stripped = class_name.lstrip("_")
    for suffix in DOMAIN_ROLE_SUFFIXES:
        if stripped.endswith(suffix) and len(stripped) > len(suffix):
            return suffix
    return None


def is_non_dunder_method(method_name: str) -> bool:
    """Whether `method_name` is not a Python dunder method (`__foo__`)."""

    return not (method_name.startswith("__") and method_name.endswith("__"))


__all__ = [
    "DOMAIN_ROLE_SUFFIXES",
    "EXTERNAL_NON_FAMILY_BASES",
    "GENERIC_CONSTRUCTOR_METHOD_NAMES",
    "VISITOR_BASE_NAMES",
    "AstNodeVisitorDispatch",
    "NameDispatchConvention",
    "TextualMessagePumpDispatch",
    "is_non_dunder_method",
    "trailing_role_suffix",
]
