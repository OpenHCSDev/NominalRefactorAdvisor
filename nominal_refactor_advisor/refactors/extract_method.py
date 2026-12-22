from __future__ import annotations
import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, end_line_numbers, statement_start_line
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_payload import EmptyDefaultStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef

def _source_segment_single_line(source: str, node: ast.AST) -> str: return '' if not (segment := ast.get_source_segment(source, node)) else ' '.join((part.strip() for part in segment.splitlines())).strip()

def _end_line_of(stmt: ast.stmt) -> int: return ends[0] if (ends := end_line_numbers(stmt)) else stmt.lineno

def _all_param_names(args: ast.arguments) -> tuple[str, ...]:
    names: list[str] = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg: names.append(args.vararg.arg)
    if args.kwarg: names.append(args.kwarg.arg)
    return tuple(names)

def _decorator_leaf_name(node: ast.AST) -> str:
    match node:
        case ast.Name(): return node.id
        case ast.Attribute(): return node.attr
    return ''

def _collect_local_annotations(source: str, stmts: Sequence[ast.stmt]) -> dict[str, str]:
    return {stmt.target.id: rendered for stmt in stmts if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and (rendered := _source_segment_single_line(source, stmt.annotation))}

def _locate_function(root: ast.Module, owner_qualname: str, method_name: str) -> tuple[list[_FunctionNode], set[str]]:
    target_parts = tuple(p for p in owner_qualname.split('.') if p)
    matched: list[_FunctionNode] = []
    siblings: set[str] = set()
    def walk_body(body: Sequence[ast.stmt], stack: tuple[str, ...]) -> None:
        if stack == target_parts:
            for stmt in body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    siblings.add(stmt.name)
                    if stmt.name == method_name: matched.append(stmt)
                elif isinstance(stmt, ast.ClassDef):
                    siblings.add(stmt.name)
            return
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                walk_body(stmt.body, (*stack, stmt.name))
    walk_body(root.body, ())
    return (matched, siblings)

def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    out.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))

class _ScopeBindingCollector:
    def __init__(self) -> None:
        self.reads_in_order: list[str] = []
        self._reads_seen: set[str] = set()
        self.stored_in_order: list[str] = []
        self._stored_seen: set[str] = set()
        self._shadow_scopes: list[set[str]] = []
    def _is_shadowed(self, name: str) -> bool: return any((name in scope for scope in self._shadow_scopes))
    def _record_read(self, name: str) -> None:
        if self._is_shadowed(name): return
        if name not in self._stored_seen and name not in self._reads_seen:
            self._reads_seen.add(name)
            self.reads_in_order.append(name)
    def _record_store(self, name: str) -> None:
        if self._is_shadowed(name): return
        if name not in self._stored_seen:
            self._stored_seen.add(name)
            self.stored_in_order.append(name)
    def scan(self, node: ast.AST) -> None: _scan_scope_binding(node, self)
    def scan_comprehension(self, generators: Sequence[ast.comprehension], body_exprs: Sequence[ast.expr]) -> None:
        if not generators:
            for expr in body_exprs: self.scan(expr)
            return
        self.scan(generators[0].iter)
        scope: set[str] = set()
        self._shadow_scopes.append(scope)
        try:
            for idx, gen in enumerate(generators):
                if idx > 0: self.scan(gen.iter)
                _collect_target_names(gen.target, scope)
                for cond in gen.ifs: self.scan(cond)
            for expr in body_exprs: self.scan(expr)
        finally: self._shadow_scopes.pop()

def _scan_scope_binding(node: ast.AST, collector: _ScopeBindingCollector) -> None:
    match node:
        case ast.Name():
            match node.ctx:
                case ast.Load(): collector._record_read(node.id)
                case ast.Store() | ast.Del(): collector._record_store(node.id)
        case ast.AugAssign():
            if isinstance(node.target, ast.Name):
                collector._record_read(node.target.id)
                collector.scan(node.value)
                collector._record_store(node.target.id)
                return
            collector.scan(node.target)
            collector.scan(node.value)
        case ast.ExceptHandler():
            if node.type: collector.scan(node.type)
            if node.name: collector._record_store(node.name)
            for stmt in node.body: collector.scan(stmt)
        case ast.Import():
            for alias in node.names:
                bound = alias.asname if alias.asname else alias.name.split('.', 1)[0]
                collector._record_store(bound)
        case ast.ImportFrom():
            for alias in node.names:
                if alias.name == '*': continue
                bound = alias.asname if alias.asname else alias.name
                collector._record_store(bound)
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            for dec in node.decorator_list: collector.scan(dec)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default: collector.scan(default)
            collector._record_store(node.name)
            collector._shadow_scopes.append(set(_all_param_names(node.args)))
            try:
                for stmt in node.body: collector.scan(stmt)
            finally: collector._shadow_scopes.pop()
        case ast.ClassDef():
            for dec in node.decorator_list: collector.scan(dec)
            for base in node.bases: collector.scan(base)
            for kw in node.keywords: collector.scan(kw.value)
            collector._record_store(node.name)
        case ast.Lambda():
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default: collector.scan(default)
            collector._shadow_scopes.append(set(_all_param_names(node.args)))
            try: collector.scan(node.body)
            finally: collector._shadow_scopes.pop()
        case ast.ListComp() | ast.SetComp() | ast.GeneratorExp(): collector.scan_comprehension(node.generators, (node.elt,))
        case ast.DictComp(): collector.scan_comprehension(node.generators, (node.key, node.value))
        case _:
            for child in ast.iter_child_nodes(node): _scan_scope_binding(child, collector)

def _control_flow_probe(roots: Iterable[ast.AST]) -> tuple[bool, bool, bool, bool]:
    has_outer_loop_jump = has_return = has_scope_mutation = has_yield = False
    def scan(node: ast.AST, loop_depth: int) -> None:
        nonlocal has_outer_loop_jump, has_return, has_scope_mutation, has_yield
        match node:
            case ast.Return(): has_return = True
            case ast.Yield() | ast.YieldFrom(): has_yield = True
            case ast.Global() | ast.Nonlocal(): has_scope_mutation = True
            case ast.Break() | ast.Continue():
                if loop_depth == 0: has_outer_loop_jump = True
            case ast.For() | ast.AsyncFor() | ast.While():
                for child in ast.iter_child_nodes(node): scan(child, loop_depth + 1)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case _:
                for child in ast.iter_child_nodes(node): scan(child, loop_depth)
    for root in roots: scan(root, 0)
    return (has_outer_loop_jump, has_return, has_scope_mutation, has_yield)

def _stmt_always_returns(_stmt: ast.stmt) -> bool:
    match _stmt:
        case ast.Return() | ast.Raise(): return True
        case ast.If(): return bool(_stmt.orelse) and _stmts_always_return(_stmt.body) and _stmts_always_return(_stmt.orelse)
        case ast.With() | ast.AsyncWith(): return _stmts_always_return(_stmt.body)
        case ast.Try():
            return True if _stmt.finalbody and _stmts_always_return(_stmt.finalbody) else (_stmts_always_return(_stmt.body) or (bool(_stmt.orelse) and _stmts_always_return(_stmt.orelse))) and all((_stmts_always_return(h.body) for h in _stmt.handlers))
    return False

def _stmts_always_return(stmts: Sequence[ast.stmt]) -> bool: return any((_stmt_always_returns(stmt) for stmt in stmts))

def _dedent_and_reindent(lines: Sequence[str], target_indent: str) -> str:
    min_indent = min((len(line) - len(line.lstrip(' ')) for line in [line for line in lines if line.strip()]), default=0)
    rendered: list[str] = []
    for line in lines:
        if not line.strip(): rendered.append('\n')
        else: rendered.append(f'{target_indent}{line[min_indent:]}')
    return ''.join(rendered)

@dataclass(frozen=True, kw_only=True)
class ExtractMethodOperation(RepositorySourceReprovedOperation):
    owner_qualname: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec())
    method_name: str
    start_line: int
    end_line: int
    helper_name: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        if not self.helper_name.isidentifier(): raise ValueError(f'invalid helper name {self.helper_name!r}')
        if self.start_line < 1 or self.end_line < self.start_line: raise ValueError(f'invalid line range {self.start_line}-{self.end_line}: must satisfy 1 <= start <= end')
        if not (source_path := self.target.file_path): raise ValueError('extract-method requires a target file_path')
        parsed = snapshot.parsed_module_for_source_path(source_path)
        _locator_matched, _locator_sibling_names = _locate_function(parsed.module, self.owner_qualname, self.method_name)
        if len(_locator_matched) != 1:
            raise ValueError(f"expected exactly one definition of {(f'{self.owner_qualname}.' if self.owner_qualname else '')}{self.method_name} in {source_path}; found {len(_locator_matched)}")
        if self.helper_name in _locator_sibling_names: raise ValueError(f'helper name {self.helper_name!r} already exists in target scope')
        fn_node = _locator_matched[0]
        is_async = isinstance(fn_node, ast.AsyncFunctionDef)
        selected_indices: list[int] = []
        for idx, stmt in enumerate(fn_node.body):
            s_start = statement_start_line(stmt)
            if (s_end := _end_line_of(stmt)) < self.start_line or s_start > self.end_line: continue
            if s_start < self.start_line or s_end > self.end_line: raise ValueError(f'line range {self.start_line}-{self.end_line} cuts through statement at lines {s_start}-{s_end}')
            selected_indices.append(idx)
        if not selected_indices: raise ValueError(f'no top-level statements in {self.method_name} fall within lines {self.start_line}-{self.end_line}')
        if selected_indices != list(range((first_idx := selected_indices[0]), (last_idx := selected_indices[-1]) + 1)): raise ValueError('selected statements must form a contiguous span')
        before_stmts = fn_node.body[:first_idx]
        span_stmts = fn_node.body[first_idx:last_idx + 1]
        after_stmts = fn_node.body[last_idx + 1:]
        _cf_has_outer_loop_jump, _cf_has_return, _cf_has_scope_mutation, _cf_has_yield = _control_flow_probe(span_stmts)
        if _cf_has_yield: raise ValueError('cannot extract a statement span containing yield / yield from')
        if _cf_has_scope_mutation: raise ValueError('cannot extract a statement span containing global / nonlocal')
        if _cf_has_outer_loop_jump: raise ValueError('cannot extract a statement span containing break / continue targeting an outer loop')
        tail_returns = False
        if _cf_has_return:
            if after_stmts or not _stmts_always_return(span_stmts): raise ValueError('cannot extract a span with an early return that falls through to later statements')
            tail_returns = True
        decorators = tuple((_name for dec in fn_node.decorator_list if (_name := _decorator_leaf_name(dec))))
        all_params = _all_param_names(fn_node.args)
        receiver_param = ''
        helper_decorator = ''
        call_prefix = ''
        if self.owner_qualname:
            if 'staticmethod' in decorators:
                helper_decorator = '@staticmethod'
                call_prefix = f"{self.owner_qualname.rsplit('.', 1)[-1]}."
            elif 'classmethod' in decorators:
                receiver_param = all_params[0] if all_params else 'cls'
                helper_decorator = '@classmethod'
                call_prefix = f'{receiver_param}.'
            else:
                receiver_param = all_params[0] if all_params else 'self'
                call_prefix = f'{receiver_param}.'
        before_collector = _ScopeBindingCollector()
        for stmt in before_stmts: before_collector.scan(stmt)
        bound_before: set[str] = set(all_params) | set(before_collector.stored_in_order)
        span_collector = _ScopeBindingCollector()
        for stmt in span_stmts: span_collector.scan(stmt)
        after_collector = _ScopeBindingCollector()
        for stmt in after_stmts: after_collector.scan(stmt)
        free_inputs = tuple((name for name in span_collector.reads_in_order if name in bound_before and name != receiver_param))
        after_reads = set(after_collector.reads_in_order)
        live_outputs = tuple((name for name in span_collector.stored_in_order if name in after_reads and name != receiver_param))
        source, args = (parsed.source, fn_node.args)
        annotations: dict[str, str] = {}
        all_args: list[ast.arg] = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if args.vararg: all_args.append(args.vararg)
        if args.kwarg: all_args.append(args.kwarg)
        annotations.update({arg.arg: rendered for arg in all_args if (decls := declared_annotations(arg)) and (rendered := _source_segment_single_line(source, decls[0]))})
        ann_map = annotations
        ann_map.update(_collect_local_annotations(parsed.source, before_stmts))
        formatted_params: list[str] = []
        if receiver_param: formatted_params.append(receiver_param)
        for name in free_inputs:
            ann = ann_map.get(name, '')
            formatted_params.append(f'{name}: {ann}' if ann else name)
        ret_ann_suffix = ''
        if tail_returns:
            if (fn_ret_decls := declared_annotations(fn_node)) and (ret_src := _source_segment_single_line(parsed.source, fn_ret_decls[0])): ret_ann_suffix = f' -> {ret_src}'
        elif not live_outputs: ret_ann_suffix = ' -> None'
        lines = parsed.source.splitlines(keepends=True)
        _offsets = [0]
        for line in parsed.source.splitlines(keepends=True): _offsets.append(_offsets[-1] + len(line))
        offsets = _offsets
        span_start_line = statement_start_line(span_stmts[0])
        span_end_line = _end_line_of(span_stmts[-1])
        fn_indent = ' ' * fn_node.col_offset
        body_indent = f'{fn_indent}    '
        stmt_indent = ' ' * span_stmts[0].col_offset
        if not (helper_body := _dedent_and_reindent(lines[span_start_line - 1:span_end_line], body_indent)).endswith('\n'): helper_body += '\n'
        if not tail_returns and live_outputs: helper_body += f"{body_indent}return {', '.join(live_outputs)}\n"
        header_lines: list[str] = ['\n']
        if helper_decorator: header_lines.append(f'{fn_indent}{helper_decorator}\n')
        header_lines.append(f"{fn_indent}{('async def' if is_async else 'def')} {self.helper_name}({', '.join(formatted_params)}){ret_ann_suffix}:\n")
        helper_source = ''.join(header_lines) + helper_body
        call_args = ', '.join(free_inputs)
        call_expr = f"{('await ' if is_async else '')}{call_prefix}{self.helper_name}({call_args})"
        call_line = f'{stmt_indent}return {call_expr}\n' if tail_returns else f"{stmt_indent}{', '.join(live_outputs)} = {call_expr}\n" if live_outputs else f'{stmt_indent}{call_expr}\n'
        insert_offset = offsets[_end_line_of(fn_node)]
        replacements = (SourceTextSpanReplacement.from_offsets(start_offset=offsets[span_start_line - 1], end_offset=offsets[span_end_line], replacement_source=call_line), SourceTextSpanReplacement.from_offsets(start_offset=insert_offset, end_offset=insert_offset, replacement_source=helper_source))
        return (SourceTextGeometry(parsed.source).nominal_edit(file_path=source_path, replacements=replacements),)
