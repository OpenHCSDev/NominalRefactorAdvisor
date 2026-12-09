"""Shared domain-role class suffixes and method-name classification helpers.

Kept strictly stdlib-only so both `nra query` (sub-second startup) and
compact detectors / `--diff-base` share one owner with zero duplication.
"""

from __future__ import annotations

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

VISITOR_BASE_NAMES: frozenset[str] = frozenset(
    {"NodeVisitor", "NodeTransformer", "ShallowAstNodeProbe"}
)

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
    "is_non_dunder_method",
    "trailing_role_suffix",
]
