from __future__ import annotations
from nominal_refactor_advisor.relocation_escape_observations import scan_site_family
from nominal_refactor_advisor.restated_fact_observations import restating_site
from dataclasses import dataclass
import ast
from collections.abc import Iterator, Mapping, Sequence
import re
from nominal_refactor_advisor.ast_field_decoders import exception_types
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.detectors._base import FocusedCompactScopeContext
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import ScanModule
from nominal_refactor_advisor.semantic_match import base_simple_name
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.relocation_escape_observations import ScanFactsT
from nominal_refactor_advisor.detectors._restated_facts import ContextT
from nominal_refactor_advisor.detectors._relocation_escapes import ScanJoinedEscapeDetector
from nominal_refactor_advisor.relocation_escape_observations import ScanSiteT
_KNOWN_NON_EXCEPTION_BASES = frozenset({'object', 'ABC', 'Protocol', 'Generic', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'NamedTuple', 'TypedDict', 'dict', 'list', 'tuple', 'set', 'frozenset', 'str', 'int', 'float', 'bytes'})

def _builtin_exception_names() -> frozenset[str]:
    names, stack = (set(), [BaseException])
    while stack:
        if (cur := stack.pop()).__module__ == 'builtins': names.add(cur.__name__)
        stack.extend(cur.__subclasses__())
    return frozenset(names)

_BUILTIN_EXCEPTION_NAMES = _builtin_exception_names()
@dataclass(frozen=True)
class ClassBaseHierarchyFacts:
    class_bases: tuple[tuple[str, tuple[str, ...]], ...]

def _provably_non_exception_class_names(all_defs: dict[str, list[tuple[str, ...]]]) -> frozenset[str]:
    cache: dict[str, bool] = {}
    def _is_non_exc(name: str, visiting: frozenset[str]) -> bool:
        if name in cache: return cache[name]
        if name in _BUILTIN_EXCEPTION_NAMES:
            cache[name] = False
            return False
        if name in _KNOWN_NON_EXCEPTION_BASES:
            cache[name] = True
            return True
        if name in visiting or name not in all_defs: return False
        nxt = visiting | {name}
        res = cache[name] = all((_is_non_exc(b, nxt) for bases in all_defs[name] for b in bases))
        return res
    return frozenset((name for name in all_defs if _is_non_exc(name, frozenset())))

def _non_exception_except_handler_site_family_facts(parsed_module: ParsedModule) -> ClassBaseHierarchyFacts:
    if 'class ' not in parsed_module.source:
        return ClassBaseHierarchyFacts(())
    return ClassBaseHierarchyFacts(tuple(((n.name, tuple((leaf for b in n.bases if (leaf := base_simple_name(b))))) for n in ast.walk(parsed_module.module) if isinstance(n, ast.ClassDef))))
def _non_exception_except_handler_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'except' not in parsed_module.source:
        return
    for node in ast.walk(parsed_module.module):
        if not isinstance(node, (ast.Try, ast.TryStar)):
            continue
        for h in node.handlers:
            for exc in exception_types(h):
                names = (exc.id,) if isinstance(exc, ast.Name) else tuple((nid for e in exc.elts if (nid := ExpressionReference.decoded(e).identifier))) if isinstance(exc, ast.Tuple) else ()
                for name in names:
                    yield restating_site(parsed_module, h, name, name, (name,))
NonExceptionExceptHandlerSiteFamily = scan_site_family('NonExceptionExceptHandlerSiteFamily', _non_exception_except_handler_site_family_sites, _non_exception_except_handler_site_family_facts, item_type=ScanModule)

class NonExceptionExceptHandlerDetector(ScanJoinedEscapeDetector[RestatingSite, ClassBaseHierarchyFacts, frozenset[str]]):
    module_projection_family = NonExceptionExceptHandlerSiteFamily
    supports_focused_report_scope = True
    restated = RestatedFact(fact='This `except` handler catches a scanned class whose closed inheritance hierarchy does not inherit `BaseException`: the first time the guarded block raises, Python crashes with `TypeError: catching classes that do not inherit from BaseException is not allowed` (BOUND-7 / IMPL-10).', owner='Exception classes must inherit `Exception` / `BaseException`, and `except` clauses must catch real exception types rather than plain records or aliases.', factoring='Either inherit `Exception` on the caught class (`class MyError(Exception): ...`) or replace the non-exception class in `except (...):` with the actual `BaseException` subclass raised by the `try` block.')
    finding_spec = restated.spec(PatternId.NON_EXCEPTION_EXCEPT_HANDLER, 'Except handler catches non-BaseException class', 'every `except` target inherits `BaseException`', '`except` handler names a scanned class with a closed non-`BaseException` hierarchy', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (frontier := {s.group for i in scope_context.target_items_by_family.get(NonExceptionExceptHandlerSiteFamily, ()) if isinstance(i, ScanModule) for s in i.sites if s.group not in _BUILTIN_EXCEPTION_NAMES}): return {}
        req_mods = set(scope_context.target_module_names)
        by_leaf: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
        for idx in scope_context.class_index.classes_by_symbol.values():
            by_leaf.setdefault(idx.simple_name, []).append((idx.module_name, tuple((b.rpartition('.')[2] for b in idx.declared_base_names))))
        resolved: set[str] = set()
        skip = _BUILTIN_EXCEPTION_NAMES | _KNOWN_NON_EXCEPTION_BASES
        while frontier:
            resolved.update(frontier)
            nxt: set[str] = set()
            for name in frontier:
                for mname, bases in by_leaf.get(name, ()):
                    req_mods.add(mname)
                    nxt.update((b for b in bases if b not in resolved and b not in skip))
            pat = re.compile('\\bclass\\s+(?:' + '|'.join((re.escape(n) for n in sorted(frontier))) + ')\\b(?:\\s*\\(([^:]*)\\))?\\s*:')
            for mname in scope_context.modules_defining_classes(frontier):
                matched = False
                for m in pat.finditer(scope_context.sources_by_mod[mname]):
                    matched = True
                    if (bt := m.group(1)): nxt.update((t for t in re.findall('[A-Za-z_]\\w*', bt) if t not in resolved and t not in skip))
                if matched: req_mods.add(mname)
            frontier = nxt
        return {NonExceptionExceptHandlerSiteFamily: frozenset(req_mods)}
    def joined(self, modules: Sequence[ScanModule[RestatingSite, ClassBaseHierarchyFacts]]) -> frozenset[str]:
        all_defs: dict[str, list[tuple[str, ...]]] = {}
        for m in modules:
            for cname, bases in m.facts.class_bases: all_defs.setdefault(cname, []).append(bases)
        return _provably_non_exception_class_names(all_defs)
    def describe(self, sites: Sequence[RestatingSite], context: frozenset[str]) -> str: return f"{len(sites)} `except` handler(s) catch non-`BaseException` class(es) {_listed((f'`{s.group}`' for s in sites))} — guaranteed `TypeError` crash the first time the `try` block raises."

    def restates(self, site, context): return site.group in context

    def restater_of(self, site, context): return (site.file_path, '', '')

__all__ = ['ClassBaseHierarchyFacts', 'NonExceptionExceptHandlerDetector', 'NonExceptionExceptHandlerSiteFamily']
