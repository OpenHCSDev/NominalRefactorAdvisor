from __future__ import annotations
from typing import ClassVar
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
DOMAIN_ROLE_SUFFIXES: tuple[str, ...] = ('Orchestrator', 'CachePolicy', 'CacheStore', 'Prefetcher', 'Dispatcher', 'Controller', 'Evaluator', 'Scheduler', 'Collector', 'Validator', 'Pipeline', 'Registry', 'Renderer', 'Profiler', 'Batcher', 'Trainer', 'Manager', 'Tracker', 'Planner', 'Session', 'Monitor', 'Builder', 'Watcher', 'Sampler', 'Loader', 'Runner', 'Worker', 'Engine', 'Router', 'Writer', 'Reader', 'Feeder', 'Buffer', 'Cache', 'Store', 'Queue', 'Pool')
EXTERNAL_NON_FAMILY_BASES: frozenset[str] = frozenset({'Exception', 'BaseException', 'Protocol', 'TypedDict', 'NamedTuple', 'Enum', 'StrEnum', 'IntEnum', 'Flag', 'IntFlag'})
class NameDispatchConvention:
    roots: ClassVar[frozenset[str]]
    prefixes: ClassVar[tuple[str, ...]]
    @classmethod
    def conventions(cls): return tuple(cls.__subclasses__())
    @classmethod
    def dispatches(cls, method_name): return method_name.startswith(cls.prefixes)
    @classmethod
    def root_simple_names(cls): return frozenset((root.rsplit('.', 1)[-1] for root in cls.roots))
class AstNodeVisitorDispatch(NameDispatchConvention):
    roots = frozenset({'ast.NodeVisitor', 'ast.NodeTransformer'})
    prefixes = ('visit_',)
class TextualMessagePumpDispatch(NameDispatchConvention):
    roots = frozenset({'textual.message_pump.MessagePump'})
    prefixes = tuple((f'{private}{verb}_' for verb in ('on', 'watch', 'compute', 'validate', 'action', 'key') for private in ('', '_')))
VISITOR_BASE_NAMES: frozenset[str] = AstNodeVisitorDispatch.root_simple_names() | {'ShallowAstNodeProbe'}
GENERIC_CONSTRUCTOR_METHOD_NAMES: frozenset[str] = frozenset({'of', 'from_raw', 'from_dict', 'from_json', 'from_wire', 'from_str', 'from_text', 'from_path', 'parse', 'decode'})

@sheddable_lru_cache(maxsize=8192)
def trailing_role_suffix(class_name: str) -> str | None:
    stripped = class_name.lstrip('_')
    return next((suffix for suffix in DOMAIN_ROLE_SUFFIXES if stripped.endswith(suffix) and len(stripped) > len(suffix)), None)

def is_non_dunder_method(method_name: str) -> bool: return not (method_name.startswith('__') and method_name.endswith('__'))

__all__ = ['DOMAIN_ROLE_SUFFIXES', 'EXTERNAL_NON_FAMILY_BASES', 'GENERIC_CONSTRUCTOR_METHOD_NAMES', 'VISITOR_BASE_NAMES', 'AstNodeVisitorDispatch', 'NameDispatchConvention', 'TextualMessagePumpDispatch', 'is_non_dunder_method', 'trailing_role_suffix']
