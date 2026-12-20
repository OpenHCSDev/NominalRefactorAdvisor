from __future__ import annotations

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.analysis import ParsedModule
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.product_flow_authority import (
    CompactProductFlowRepository,
    TopLevelReturnAnnotationsFamily,
    _private_multi_param_names_from_source,
    _top_level_return_tokens_from_source,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.value_graph import FastSlottedState, _dataclass_slot_setter


@dataclass(frozen=True)
class _DictState1(FastSlottedState):
    solo: int


@dataclass(frozen=True)
class _DictState4(FastSlottedState):
    alpha: int
    beta: str
    gamma: tuple[int, ...]
    delta: bool


@dataclass(frozen=True)
class _DictState11(FastSlottedState):
    owner: str
    scope: str
    calls: int
    reads: int
    writes: int
    returns: int
    params: int
    attrs: int
    guards: int
    flags: int
    lineno: int


@dataclass(frozen=True)
class _DictState7(FastSlottedState):
    k0: int
    k1: int
    k2: int
    k3: int
    k4: int
    k5: int
    k6: int


def test_top_level_return_tokens_matches_ast_family() -> None:
    source = '''
from __future__ import annotations

def plain(a: int, b: str = "-> Fake:") -> AuthorityA | None:
    def nested() -> NestedOnly:
        return NestedOnly()
    return None

async def async_factory(
    x: tuple[int, str] = (1, "a"),  # comment with ) -> Ignored:
) -> "list[AuthorityB]":
    return []

def generic_factory[T](item: T) -> AuthorityC[T]:
    return AuthorityC(item)

def no_return(x: int):
    return x

class Holder:
    def method(self) -> MethodOnly:
        return MethodOnly()
'''
    parsed = ParsedModule(
        path=Path("sample_ret.py"),
        module_name="sample_ret",
        source=source,
        module=ast.parse(source),
    )
    fast = _top_level_return_tokens_from_source(source)
    family_items = TopLevelReturnAnnotationsFamily.collect(parsed)
    expected = {
        name: frozenset(tokens)
        for item in family_items
        for name, tokens in item.entries
    }
    assert fast == expected
    assert "nested" not in fast
    assert "method" not in fast
    assert "no_return" not in fast


def test_private_multi_param_names_fast_skip_and_filters() -> None:
    assert (
        _private_multi_param_names_from_source("def public(a, b):\n    pass\n")
        == frozenset()
    )
    src = """
def _single(a):
    pass
def __dunder__(a, b):
    pass
def _conveyor(a: int, b: str) -> None:
    pass
"""
    assert _private_multi_param_names_from_source(src) == frozenset({"_conveyor"})


def test_focused_module_names_step4_splits_priv_vs_auth_callers_without_family_preload() -> None:
    target_src = """
from dataclasses import dataclass

@dataclass(frozen=True)
class TargetAuth:
    a: int
    b: int

def _target_priv(a: int, b: int) -> int:
    return a + b
"""
    unrelated_auth_src = """
from dataclasses import dataclass

@dataclass(frozen=True)
class UnrelatedAuth:
    x: int
    y: int
"""
    shared_priv_src = """
def _shared_priv(a: int, b: int) -> int:
    return a + b
"""
    auth_only_caller_src = """
from target_mod import TargetAuth
from unrelated_auth_mod import UnrelatedAuth
from shared_priv_mod import _shared_priv

def run(t: TargetAuth, u: UnrelatedAuth) -> int:
    return _shared_priv(t.a, t.b)
"""
    priv_caller_src = """
from target_mod import _target_priv
from priv_caller_auth_mod import PrivCallerAuth

def run(p: PrivCallerAuth) -> int:
    return _target_priv(p.x, p.y)
"""
    priv_caller_auth_src = """
from dataclasses import dataclass

@dataclass(frozen=True)
class PrivCallerAuth:
    x: int
    y: int
"""
    sources = {
        "target_mod": target_src,
        "unrelated_auth_mod": unrelated_auth_src,
        "shared_priv_mod": shared_priv_src,
        "auth_only_caller_mod": auth_only_caller_src,
        "priv_caller_mod": priv_caller_src,
        "priv_caller_auth_mod": priv_caller_auth_src,
    }
    parsed = tuple(
        ParsedModule(
            path=Path(f"{name}.py"),
            module_name=name,
            source=src,
            module=ast.parse(src),
        )
        for name, src in sources.items()
    )
    bindings = {
        "target_mod": (frozenset(), {}),
        "unrelated_auth_mod": (frozenset(), {}),
        "shared_priv_mod": (frozenset(), {}),
        "auth_only_caller_mod": (
            frozenset({"target_mod", "unrelated_auth_mod", "shared_priv_mod"}),
            {
                "target_mod": frozenset({"TargetAuth"}),
                "unrelated_auth_mod": frozenset({"UnrelatedAuth"}),
                "shared_priv_mod": frozenset({"_shared_priv"}),
            },
        ),
        "priv_caller_mod": (
            frozenset({"target_mod", "priv_caller_auth_mod"}),
            {
                "target_mod": frozenset({"_target_priv"}),
                "priv_caller_auth_mod": frozenset({"PrivCallerAuth"}),
            },
        ),
        "priv_caller_auth_mod": (frozenset(), {}),
    }

    with ScanCache.isolated_scope():
        class_index = CompactClassFamilyIndex.from_modules(parsed)
        selected = CompactProductFlowRepository.focused_module_names(
            class_index=class_index,
            bindings_by_mod=bindings,
            sources_by_mod=sources,
            target_names=frozenset({"target_mod"}),
            include_return_factories=True,
            parsed_by_mod={m.module_name: m for m in parsed},
        )

    assert "target_mod" in selected
    assert "auth_only_caller_mod" in selected
    assert "shared_priv_mod" in selected
    assert "priv_caller_mod" in selected
    assert "priv_caller_auth_mod" in selected
    assert "unrelated_auth_mod" not in selected


def test_fast_dict_slot_setters_roundtrip_pickle() -> None:
    assert _dataclass_slot_setter(_DictState1).__name__ == "_dict_set1"
    assert _dataclass_slot_setter(_DictState4).__name__ == "_dict_set4"
    assert _dataclass_slot_setter(_DictState11).__name__ == "_dict_set11"
    assert _dataclass_slot_setter(_DictState7).__name__ == "_dict_setn"

    for sample in (
        _DictState1(7),
        _DictState4(1, "x", (2, 3), True),
        _DictState11("o", "s", 1, 2, 3, 4, 5, 6, 7, 8, 9),
        _DictState7(0, 1, 2, 3, 4, 5, 6),
    ):
        restored = pickle.loads(pickle.dumps(sample))
        assert restored == sample
