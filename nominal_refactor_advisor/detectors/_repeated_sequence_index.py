from __future__ import annotations
import ast
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import DetectorConfig, PerModuleIssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import ObservationTag
_MAX_TRIVIAL_LITERAL_LEN = 4
_IndexHit = tuple[int, str, str, tuple[str, ...]]

def _loaded_names(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)}

def _target_names(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}

def _is_trivial_literal_receiver(node: ast.expr) -> bool:
    return (isinstance(node, (ast.Tuple, ast.List, ast.Set)) and len(node.elts) <= _MAX_TRIVIAL_LITERAL_LEN) or (isinstance(node, ast.Constant) and isinstance(node.value, str))

def _walk_generators(generators: Sequence[ast.comprehension], active: frozenset[str], out: list[_IndexHit]) -> frozenset[str]:
    cur = active
    for gen in generators:
        _collect_loop_index_hits(gen.iter, cur, out)
        cur = cur | _target_names(gen.target)
        for cond in gen.ifs: _collect_loop_index_hits(cond, cur, out)
    return cur

def _collect_loop_index_hits(node: ast.AST, active: frozenset[str], out: list[_IndexHit]) -> None:
    match node:
        case ast.For() | ast.AsyncFor():
            _collect_loop_index_hits(node.iter, active, out)
            inner = active | _target_names(node.target)
            for stmt in node.body: _collect_loop_index_hits(stmt, inner, out)
            for stmt in node.orelse: _collect_loop_index_hits(stmt, active, out)
        case ast.ListComp() | ast.SetComp() | ast.GeneratorExp():
            _collect_loop_index_hits(node.elt, _walk_generators(node.generators, active, out), out)
        case ast.DictComp():
            cur = _walk_generators(node.generators, active, out)
            _collect_loop_index_hits(node.key, cur, out)
            _collect_loop_index_hits(node.value, cur, out)
        case ast.Call():
            if active and node.args and isinstance(node.func, ast.Attribute) and node.func.attr == 'index' and not _is_trivial_literal_receiver(node.func.value) and not (_loaded_names(node.func.value) & active) and (matched := sorted(_loaded_names(node.args[0]) & active)):
                out.append((node.lineno, ast.unparse(node.func.value), ast.unparse(node.args[0]), tuple(matched)))
            for child in ast.iter_child_nodes(node): _collect_loop_index_hits(child, active, out)
        case _:
            for child in ast.iter_child_nodes(node): _collect_loop_index_hits(child, active, out)

def _iter_function_scopes(node: ast.Module | ast.ClassDef, prefix: str = '') -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    for stmt in node.body:
        if isinstance(stmt, ast.ClassDef): yield from _iter_function_scopes(stmt, f'{prefix}.{stmt.name}' if prefix else stmt.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): yield (f'{prefix}.{stmt.name}' if prefix else stmt.name, stmt)

class RepeatedSequenceIndexInLoopDetector(PerModuleIssueDetector):
    detector_id = 'repeated_sequence_index_in_loop'
    finding_spec = finding_spec_template(PatternId.REPEATED_SEQUENCE_INDEX_IN_LOOP, 'Repeated sequence .index(...) scan inside a loop or comprehension', 'Calling `<outer_seq>.index(<loop_var>)` inside a loop or comprehension performs an O(N*M) linear scan on every iteration.', 'Pre-index the sequence into a dict once before the loop (or extend the existing index-map owner).', 'Repeated linear `.index(...)` lookup over an outer sequence keyed by a loop variable.', observation_tags=(ObservationTag.METHOD_ROLE,))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if any((token not in module.source for token in ('def ', 'for ', '.index('))): return []
        file_path, findings = (str(module.path), [])
        with module.transient_ast() as tree:
            for qualname, func_node in _iter_function_scopes(tree):
                hits: list[_IndexHit] = []
                for stmt in func_node.body: _collect_loop_index_hits(stmt, frozenset(), hits)
                if not hits: continue
                owners: list[str] = []
                seen: set[str] = set()
                for node in ast.walk(func_node):
                    recv = node.value if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) else node.func.value if isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' else node.comparators[0] if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) else None
                    if isinstance(recv, ast.Attribute) and (text := ast.unparse(recv)) not in seen:
                        seen.add(text)
                        owners.append(text)
                for line, receiver_expr, arg_expr, loop_vars in hits:
                    other_maps = [m for m in owners if m != receiver_expr]
                    map_hint = f" This scope already indexes map owner(s) {', '.join((f'`{m}`' for m in other_maps[:3]))}; pre-index the fallback sequence into the same index map once before the loop." if other_maps else ' Pre-build a `{item: idx}` lookup dict once before the loop instead of scanning with `.index(...)` on every iteration.'
                    findings.append(self.build_finding(f"`{qualname}` calls `{receiver_expr}.index({arg_expr})` inside a loop/comprehension over `{', '.join(loop_vars)}` (O(N*M) repeated linear scan).{map_hint}", (SourceLocation(file_path=file_path, line=line, symbol=qualname),)))
        return findings
