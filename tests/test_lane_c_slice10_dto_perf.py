"""Tests for Lane C Slice 10: DTO overlap prefix filtering and ClassDef suite walker."""

from __future__ import annotations

import ast
from itertools import combinations

from nominal_refactor_advisor.query_verbs.state_shapes import (
    _prefix_filter_shared_name_pairs,
)
from nominal_refactor_advisor.refactors.converter_chain import (
    _collect_class_defs_by_qualname,
)


def _reference_class_defs(tree: ast.Module) -> dict[str, ast.ClassDef]:
    stack: list[str] = []
    out: dict[str, ast.ClassDef] = {}

    class _RefVisitor(ast.NodeVisitor):
        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            stack.append(node.name)
            out[".".join(stack)] = node
            self.generic_visit(node)
            stack.pop()

    _RefVisitor().visit(tree)
    return out


def test_collect_class_defs_by_qualname_matches_full_ast_visitor() -> None:
    src = """
class TopA:
    x: int = 1
    class NestedB:
        class DeepC:
            pass

def func():
    class InFunc:
        pass

async def afunc():
    class InAsyncFunc:
        pass

if True:
    class InIf:
        pass
else:
    class InElse:
        pass

for _ in range(1):
    class InFor:
        pass
else:
    class InForElse:
        pass

while False:
    class InWhile:
        pass
else:
    class InWhileElse:
        pass

with open("x"):
    class InWith:
        pass

try:
    class InTry:
        pass
except Exception:
    class InExcept:
        pass
else:
    class InTryElse:
        pass
finally:
    class InFinally:
        pass

match 1:
    case 1:
        class InMatch:
            pass
"""
    tree = ast.parse(src)
    got = _collect_class_defs_by_qualname(tree)
    expected = _reference_class_defs(tree)
    assert set(got) == set(expected)
    for qn, node in expected.items():
        assert got[qn] is node


def test_prefix_filter_exact_parity_across_min_shared_thresholds() -> None:
    name_sets = [
        frozenset({"name", "path", "line", "a"}),
        frozenset({"name", "path", "line", "b"}),
        frozenset({"name", "path", "x", "y", "z"}),
        frozenset({"name", "x", "y", "z"}),
        frozenset({"x", "y", "z"}),
        frozenset({"name", "path"}),
        frozenset({"solo"}),
        frozenset({"name", "path", "line", "x", "y", "z"}),
    ]
    for min_shared in (1, 2, 3, 4, 5):
        got = _prefix_filter_shared_name_pairs(name_sets, min_shared)
        expected = [
            (i, j, len(name_sets[i] & name_sets[j]))
            for i, j in combinations(range(len(name_sets)), 2)
            if len(name_sets[i] & name_sets[j]) >= min_shared
        ]
        assert got == expected
