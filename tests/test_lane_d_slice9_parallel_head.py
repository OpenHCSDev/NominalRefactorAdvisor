from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    analyze_modules_with_cache,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    PythonModulePathIdentity,
    SourceModule,
    statements_without_docstring,
    walk_function_body_nodes,
)


def _reference_walk_function_body_nodes(body: list[ast.stmt]) -> tuple[ast.AST, ...]:
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(statements_without_docstring(body)))
    while stack:
        node = stack.pop()
        nodes.append(node)
        if type(node).__name__ in {"ClassDef", "FunctionDef", "AsyncFunctionDef"}:
            continue
        stack.extend(reversed(tuple(ast.iter_child_nodes(node))))
    return tuple(nodes)


def test_walk_function_body_nodes_exact_order_parity() -> None:
    source = '''
"""Docstring that must be skipped."""
total = [x + 1 for x in b if x > 0]
def inner(y: int) -> int:
    return y * 2
async def async_inner(z: int) -> int:
    return z + 3
class Nested:
    value = 42
    def method(self) -> int:
        return self.value
try:
    for idx, item in enumerate(total):
        if item > a:
            a += inner(item)
except ValueError as exc:
    raise RuntimeError("boom") from exc
'''
    tree = ast.parse(source)
    actual = walk_function_body_nodes(tree.body)
    expected = _reference_walk_function_body_nodes(tree.body)
    assert actual == expected
    assert [type(n).__name__ for n in actual] == [type(n).__name__ for n in expected]


def _large_module_source(prefix: str, count: int) -> str:
    blocks = [
        "from __future__ import annotations\n",
        "from dataclasses import dataclass\n\n",
    ]
    for i in range(count):
        blocks.append(
            f"@dataclass\n"
            f"class {prefix}Record{i}:\n"
            f"    value_{i}: int\n"
            f"    label_{i}: str = 'item_{i}'\n\n"
            f"    def compute_{i}(self, step: int) -> int:\n"
            f"        items = [self.value_{i} + j for j in range(step)]\n"
            f"        if not items:\n"
            f"            return self.value_{i}\n"
            f"        return sum(items) + len(self.label_{i})\n\n"
        )
    return "".join(blocks)


def test_parallel_sharded_head_and_prewarm_exact_parity(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    mod_a = pkg / "alpha.py"
    mod_b = pkg / "beta.py"
    src_a = _large_module_source("Alpha", 95)
    src_b = _large_module_source("Beta", 95)
    mod_a.write_text(src_a, encoding="utf-8")
    mod_b.write_text(src_b, encoding="utf-8")
    assert mod_a.stat().st_size + mod_b.stat().st_size >= 32_768

    modules = ParsedModuleSet.of(
        (
            SourceModule.from_path_identity(
                PythonModulePathIdentity(mod_a.resolve(), "pkg.alpha"),
                src_a,
            ).parse(),
            SourceModule.from_path_identity(
                PythonModulePathIdentity(mod_b.resolve(), "pkg.beta"),
                src_b,
            ).parse(),
        )
    )
    scope = AnalysisPathScope(analysis_roots=(pkg.resolve(),), report_roots=(mod_a.resolve(), mod_b.resolve()))
    serial = analyze_modules_with_cache(
        (tmp_path,),
        modules,
        analysis_cache_dir=tmp_path / "cache_serial",
        report_scope=scope,
        analysis_workers=1,
    )
    parallel = analyze_modules_with_cache(
        (tmp_path,),
        modules,
        analysis_cache_dir=tmp_path / "cache_parallel",
        report_scope=scope,
        analysis_workers=4,
    )

    assert parallel.findings == serial.findings
