from __future__ import annotations
import ast
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, optional_values
from nominal_refactor_advisor.ast_projection import LOOP_STATEMENT_NODES
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod, AnsweredUse

def _tuple_return_kind(node: ast.Return) -> str | None:
    if (value := node.value) is None: return None
    if isinstance(value, ast.Tuple):
        if len(value.elts) == 0: return 'empty'
        if len(value.elts) == 1: return 'value'
    return None

def _find_returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Return]:
    returns: list[ast.Return] = []
    _collect_returns(function.body, returns)
    return returns

def _collect_returns(stmts: list[ast.stmt], into: list[ast.Return]) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.Return): into.append(stmt)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): pass
        elif isinstance(stmt, (ast.If, ast.With, ast.AsyncWith)):
            _collect_returns(stmt.body, into)
            if hasattr(stmt, 'orelse'): _collect_returns(stmt.orelse, into)
        elif isinstance(stmt, LOOP_STATEMENT_NODES):
            _collect_returns(stmt.body, into)
            _collect_returns(stmt.orelse, into)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            _collect_returns(stmt.body, into)
            for handler in stmt.handlers:
                if handler.body: _collect_returns(handler.body, into)
            _collect_returns(stmt.orelse, into)
            _collect_returns(stmt.finalbody, into)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases: _collect_returns(case.body, into)

def _classify_returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[ast.Return, str]]:
    classified: list[tuple[ast.Return, str]] = []
    for ret in _find_returns(function):
        if (kind := _tuple_return_kind(ret)) is None: raise ValueError(f'return at line {ret.lineno} does not return a zero-or-one tuple')
        classified.append((ret, kind))
    return classified

@dataclass(frozen=True, kw_only=True)
class FlattenTupleReturnOperation(RepositorySourceReprovedOperation):
    method_name: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        if (qualname := self.target.qualname) is None: raise ValueError('flatten_tuple_return requires a class target')
        base = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        base_symbol = base.required_symbol(snapshot)
        if (function := self._find_method(base.node, self.method_name)) is None: raise ValueError(f'`{qualname}` does not declare `{self.method_name}`')
        all_symbols = [base_symbol, *snapshot.required_class_family_index.descendant_symbols(base_symbol)]
        overrides: list[tuple[ResolvedClassTarget, ast.FunctionDef | ast.AsyncFunctionDef]] = [(resolved, method) for symbol in all_symbols if (cls := snapshot.required_class_family_index.class_for(symbol)) is not None if (method := self._find_method((resolved := ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=cls.file_path, qualname=cls.qualname))).node, self.method_name)) is not None]
        replacements: dict[str, list[SourceTextSpanReplacement]] = {}
        geometries: dict[str, SourceTextGeometry] = {}
        def geometry(file_path: str) -> SourceTextGeometry: return geometries.setdefault(file_path, SourceTextGeometry(snapshot.sources_by_file_path[file_path]))
        def add(file_path: str, start: int, end: int, text: str) -> None: replacements.setdefault(file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text))
        for resolved_class, method in overrides:
            for ret, kind in _classify_returns(method):
                geo = geometry(resolved_class.file_path)
                for optional_value in optional_values(ret):
                    start, end = geo.required_node_offsets(optional_value)
                    if kind == 'empty': add(resolved_class.file_path, start, end, 'None')
                    elif kind == 'value':
                        assert isinstance(optional_value, ast.Tuple) and len(optional_value.elts) == 1
                        add(resolved_class.file_path, start, end, ast.unparse(optional_value.elts[0]))
            for declared_annotation in declared_annotations(method):
                geo = geometry(resolved_class.file_path)
                start, end = geo.required_node_offsets(declared_annotation)
                if (new_annotation := self._flatten_annotation((annotation_src := ast.unparse(declared_annotation)))) != annotation_src: add(resolved_class.file_path, start, end, new_annotation)
        for use in AnsweredMethod(snapshot, base, function).answering_calls():
            geo = geometry(use.file_path)
            self._rewrite_reader(use, snapshot, geo, replacements)
        return tuple((geometry(file_path).nominal_edit(file_path=file_path, replacements=tuple(sorted(file_replacements, key=lambda r: r.start_offset)), rationale=self.rationale or f'Flatten `{qualname}.{self.method_name}` from zero-or-one tuple to Optional.') for file_path, file_replacements in replacements.items() if file_replacements))
    @staticmethod
    def _find_method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None: return next((node for node in class_node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name), None)
    @staticmethod
    def _flatten_annotation(source: str) -> str:
        try: node = ast.parse(source, mode='eval').body
        except SyntaxError: return source
        return f'{ast.unparse(node.slice.elts[0])} | None' if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and (node.value.id == 'tuple') and isinstance(node.slice, ast.Tuple) and (len(node.slice.elts) == 2) and isinstance(node.slice.elts[1], ast.Constant) and (node.slice.elts[1].value is Ellipsis) else source
    def _rewrite_reader(self, use: AnsweredUse, snapshot: CodemodSourceSnapshot, geometry: SourceTextGeometry, replacements: dict[str, list[SourceTextSpanReplacement]]) -> None:
        if (parent := (parents := snapshot.parsed_module_for_source_path(use.file_path).fact(ModuleNodeIndex).parents).get((call_node := use.node))) is None:
            raise ValueError(f'{use.where} calls `{self.method_name}` but the call has no parent in the AST')
        if isinstance(parent, ast.For) and parent.iter is call_node:
            self._rewrite_for_loop(use, parent, geometry, replacements)
            return
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and (parent.func.id == 'iter') and (len(parent.args) == 1) and isinstance((grandparent := parents.get(parent)), ast.Call) and isinstance(grandparent.func, ast.Name) and (grandparent.func.id == 'next') and (len(grandparent.args) >= 1):
            self._rewrite_next_iter(use, grandparent, geometry, replacements)
            return
        if isinstance(parent, (ast.If, ast.BoolOp)): return
        if isinstance(parent, ast.Return) and parent.value is call_node:
            self._rewrite_return(use, parent, geometry, replacements)
            return
        if isinstance(parent, ast.Starred) and parent.value is call_node: return
        raise ValueError(f"{use.where} reads `{self.method_name}` in a context this operation cannot rewrite: {type(parent).__name__} at line {getattr(parent, 'lineno', '?')}")
    def _rewrite_for_loop(self, use: AnsweredUse, for_node: ast.For, geometry: SourceTextGeometry, replacements: dict[str, list[SourceTextSpanReplacement]]) -> None:
        if for_node.orelse: raise ValueError(f'{use.where} has an else clause on the for loop; flatten_tuple_return cannot rewrite for/else')
        target_src = ast.unparse(for_node.target)
        call_src = ast.unparse(use.node)
        start, _end = geometry.required_node_offsets(for_node)
        header_line = geometry.source[start:].split('\n', 1)[0]
        new_header = f'{header_line[:len(header_line) - len(header_line.lstrip())]}if ({target_src} := {call_src}) is not None:'
        replacements.setdefault(use.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=start + len(header_line), replacement_source=new_header))
    def _rewrite_next_iter(self, use: AnsweredUse, next_call: ast.Call, geometry: SourceTextGeometry, replacements: dict[str, list[SourceTextSpanReplacement]]) -> None:
        call_src = ast.unparse(use.node)
        start, end = geometry.required_node_offsets(next_call)
        replacements.setdefault(use.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=call_src))
    def _rewrite_return(self, use: AnsweredUse, return_node: ast.Return, geometry: SourceTextGeometry, replacements: dict[str, list[SourceTextSpanReplacement]]) -> None:
        call_src = ast.unparse(use.node)
        assert return_node.value is not None
        start, end = geometry.required_node_offsets(return_node.value)
        replacements.setdefault(use.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=f'((_r := {call_src}),) if _r is not None else ()'))
