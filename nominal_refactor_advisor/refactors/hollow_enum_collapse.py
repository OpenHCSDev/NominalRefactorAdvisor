from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _REGISTERING_FAMILY_BASE_NAMES, _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _declared_member_names, _non_direct_import_refusal_reason, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _TopLevelBindingsCollector
from nominal_refactor_advisor.refactors.collapse_protocol import _has_dataclass_decorator
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.horizontal_collapse import CollapseHollowSubclassesOperation, _active_targets_in_module, _coalesce_line_span_edits, _find_declared_family_usage_hit, _module_calls_subclasses_on_names, _node_accesses_subclasses_dunder, _prune_all_exports_edits, _prune_dropped_imports_and_add_canonical, _TextSpanEdit
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin, visit_children
from nominal_refactor_advisor.semantic_match import as_ast, name_id
_ENUM_BASE_NAMES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum'})
_EXCEPTION_BASE_NAMES: frozenset[str] = frozenset({'Exception', 'BaseException'})
_NON_DECLARED_FAMILY_REGISTERING_BASES: frozenset[str] = _REGISTERING_FAMILY_BASE_NAMES - {DeclaredFamily.__name__}
_DISALLOWED_BASE_DECORATORS: frozenset[str] = frozenset({'classmethod'})
_DISALLOWED_AST_BASE_DECORATORS: frozenset[str] = frozenset({'abstractmethod', 'classmethod'})
_REGISTRY_CLASS_KEYWORDS: frozenset[str] = frozenset({'registry_key', 'registry_config', 'declared_name'})
_STANDARD_METACLASS_NAMES: frozenset[str] = frozenset({'ABCMeta', 'type'})
_REGISTRATION_MEMBER_NAMES: frozenset[str] = frozenset({'__registry_config__', '__registry_key__', '__registry_family__', '__registry__'})
_STANDARD_SKIP_PROVIDERS: frozenset[str] = frozenset({'builtins.object'})
_CAMEL_SPLIT_RE = re.compile('(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_INDENT = '    '

class _LiteralValueProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self._str_val: str | None = None
        self._ellipsis: bool = False
        self._attr_owner: str = ''
        self._dec_leaf: str = ''
    def string_constant(self, node: ast.AST) -> str | None: return _string_constant(node)
    def is_ellipsis(self, node: ast.AST) -> bool:
        self._ellipsis = False
        self.visit(node)
        return self._ellipsis
    def attr_owner_name(self, node: ast.AST) -> str:
        self._attr_owner = ''
        self.visit(node)
        return self._attr_owner
    def decorator_leaf_name(self, node: ast.AST) -> str:
        self._dec_leaf = ''
        self.visit(node)
        return self._dec_leaf
    def has_decorator_in(self, node: ast.AST, names: frozenset[str]) -> bool: return self.decorator_leaf_name(node) in names
    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is Ellipsis: self._ellipsis = True
    def visit_Name(self, node: ast.Name) -> None: self._dec_leaf = node.id
    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._dec_leaf = node.attr
        self._attr_owner = name_id(node.value) or ''
    def visit_Call(self, node: ast.Call) -> None: self.visit(node.func)

def _upper_snake(name: str) -> str: return 'MEMBER' if not (cleaned := name.lstrip('_')) else _CAMEL_SPLIT_RE.sub('_', cleaned).replace('__', '_').upper()

class _ConstantLiteralProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_pure = True
        self.is_tuple = False
        self._depth = 0
    def check(self, node: ast.expr) -> tuple[bool, bool]:
        self.is_pure = True
        self.is_tuple = False
        self._depth = 0
        self.visit(node)
        return (self.is_pure, self.is_tuple)
    def visit_Constant(self, node: ast.Constant) -> None: del node
    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        self._depth += 1
        self.visit(node.operand)
        self._depth -= 1
    def visit_BinOp(self, node: ast.BinOp) -> None:
        self._depth += 1
        self.visit(node.left)
        self.visit(node.right)
        self._depth -= 1
    def visit_Tuple(self, node: ast.Tuple) -> None:
        if self._depth == 0: self.is_tuple = True
        self._depth += 1
        for elt in node.elts: self.visit(elt)
        self._depth -= 1
    def visit_List(self, node: ast.List) -> None:
        self._depth += 1
        for elt in node.elts: self.visit(elt)
        self._depth -= 1
    def visit_Set(self, node: ast.Set) -> None:
        self._depth += 1
        for elt in node.elts: self.visit(elt)
        self._depth -= 1
    def visit_Dict(self, node: ast.Dict) -> None:
        self._depth += 1
        for key in node.keys:
            if key is None:
                self.is_pure = False
                return
            self.visit(key)
        for val in node.values: self.visit(val)
        self._depth -= 1
    def visit_Name(self, node: ast.Name) -> None: self.is_pure = False
    def visit_Call(self, node: ast.Call) -> None: self.is_pure = False
    def visit_Attribute(self, node: ast.Attribute) -> None: self.is_pure = False
    def visit_Subscript(self, node: ast.Subscript) -> None: self.is_pure = False
    def visit_JoinedStr(self, node: ast.JoinedStr) -> None: self.is_pure = False
    def visit_Lambda(self, node: ast.Lambda) -> None: self.is_pure = False

class _ClassBodyAttrExtractor(FunctionDefVisitorMixin, ast.NodeVisitor):
    def __init__(self, source: str) -> None:
        self._source = source
        self.docstring: str = ''
        self.attr_order: list[str] = []
        self.attr_annotations: dict[str, str] = {}
        self.attr_values: dict[str, str] = {}
        self.attr_is_pure: dict[str, bool] = {}
        self.attr_is_tuple: dict[str, bool] = {}
        self.methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.unsupported_reason: str = ''
        self._const_probe = _ConstantLiteralProbe()
    def inspect_class(self, cls_node: ast.ClassDef) -> None:
        for idx, stmt in enumerate(cls_node.body):
            is_first = idx == 0
            self._current_is_first = is_first
            self.visit(stmt)
            if self.unsupported_reason: return
    def _record_name(self, name: str) -> bool:
        if name.startswith('__') and name.endswith('__'):
            self.unsupported_reason = f'declares dunder attribute `{name}`'
            return False
        if name not in self.attr_order: self.attr_order.append(name)
        return True
    def _record_value(self, name: str, value: ast.expr) -> None:
        raw_val = ast.get_source_segment(self._source, value) or ast.unparse(value)
        pure, is_tup = self._const_probe.check(value)
        self.attr_values[name] = raw_val
        self.attr_is_pure[name] = pure
        self.attr_is_tuple[name] = is_tup
    def visit_Pass(self, node: ast.Pass) -> None: del node
    def visit_Expr(self, node: ast.Expr) -> None:
        lit_probe = _LiteralValueProbe()
        if self._current_is_first and lit_probe.string_constant(node.value) is not None:
            raw = ast.get_source_segment(self._source, node)
            self.docstring = raw if raw is not None else ast.unparse(node)
            return
        if lit_probe.is_ellipsis(node.value): return
        self.unsupported_reason = f'contains non-docstring expression at line {node.lineno}'
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (name := name_id(node.target)) is None:
            self.unsupported_reason = f'unsupported annotated target at line {node.lineno}'
            return
        if not self._record_name(name): return
        stripped = (ast.get_source_segment(self._source, node.annotation) or ast.unparse(node.annotation)).strip()
        self.attr_annotations[name] = next((stripped[len(prefix):-1].strip() for prefix in ('ClassVar[', 'typing.ClassVar[') if stripped.startswith(prefix) and stripped.endswith(']')), stripped)
        if (value_node := node.value) is not None: self._record_value(name, value_node)
    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            self.unsupported_reason = f'multi-target assignment at line {node.lineno}'
            return
        if (name := name_id(node.targets[0])) is None:
            self.unsupported_reason = f'non-name assignment target at line {node.lineno}'
            return
        if not self._record_name(name): return
        self._record_value(name, node.value)
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None: self.methods.append(node)
    def generic_visit(self, node: ast.AST) -> None: self.unsupported_reason = 'unsupported statement in class body'

class _ClassmethodOrInitCheck(ast.NodeVisitor):
    def __init__(self) -> None: self.refusal_reason: str = ''
    def check_methods(self, methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> str:
        for fn in methods:
            if fn.name in ('__init__', '__new__', '__init_subclass__'): return f'base declares `{fn.name}`'
            for dec in fn.decorator_list:
                if _LiteralValueProbe().has_decorator_in(dec, _DISALLOWED_BASE_DECORATORS): return f'base declares `@classmethod def {fn.name}`'
        return ''

def _hollow_enum_ref_rewriter(_root, *, member_by_leaf: Mapping[str, str], excluded_class_ids: frozenset[int], base_name: str, rewrite_type_base: bool):
    _s_span_edits = []
    _s_rewritten_leaves = set()
    _s_used_bare_class_ref = False
    _s_used_zero_arg_call = False
    _s_unsafe_reason = ''
    _s__in_annotation = False
    def _h__fail(lineno: int, reason: str):
        nonlocal _s__in_annotation, _s_unsafe_reason, _s_used_bare_class_ref, _s_used_zero_arg_call
        if not _s_unsafe_reason: _s_unsafe_reason = f'line {lineno}: {reason}'
    def _h__record_span(node: ast.expr, replacement: str):
        nonlocal _s__in_annotation, _s_unsafe_reason, _s_used_bare_class_ref, _s_used_zero_arg_call
        if node.end_col_offset is None or node.lineno != node.end_lineno:
            _h__fail(node.lineno, f'multi-line expression `{ast.unparse(node)}` cannot be rewritten inline')
            return
        _s_span_edits.append(_TextSpanEdit.for_node(node, replacement))
    def _h__visit_function(node: ast.FunctionDef | ast.AsyncFunctionDef):
        nonlocal _s__in_annotation, _s_unsafe_reason, _s_used_bare_class_ref, _s_used_zero_arg_call
        for dec in node.decorator_list: _visit(dec)
        all_args: list[ast.arg] = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        if (vararg := node.args.vararg) is not None: all_args.append(vararg)
        if (kwarg := node.args.kwarg) is not None: all_args.append(kwarg)
        for arg in all_args:
            if (ann := arg.annotation) is not None: _h__visit_annotation(ann)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): _visit(default)
        if (ret := node.returns) is not None: _h__visit_annotation(ret)
        for stmt in node.body: _visit(stmt)
    def _h__visit_annotation(ann: ast.expr):
        nonlocal _s__in_annotation, _s_unsafe_reason, _s_used_bare_class_ref, _s_used_zero_arg_call
        prev = _s__in_annotation
        _s__in_annotation = True
        try: _visit(ann)
        finally: _s__in_annotation = prev
    def _h__try_rewrite_builtin_type_check(node: ast.Call, callee: str):
        nonlocal _s__in_annotation, _s_unsafe_reason, _s_used_bare_class_ref, _s_used_zero_arg_call
        if len(node.args) != 2 or node.keywords: return False
        if callee == 'isinstance':
            if (second := name_id(node.args[1])) is not None and second in member_by_leaf:
                _h__record_span(node, f'({ast.unparse(node.args[0])} is {base_name}.{member_by_leaf[second]})')
                _s_rewritten_leaves.add(second)
                _visit(node.args[0])
                return True
            return False
        if callee == 'issubclass':
            second = name_id(node.args[1])
            if second in member_by_leaf or name_id(node.args[0]) in member_by_leaf:
                _h__fail(node.lineno, '`issubclass(...)` inspects hollow leaf identity')
                return True
        return False
    def _visit(_node):
        nonlocal _s__in_annotation, _s_unsafe_reason, _s_used_bare_class_ref, _s_used_zero_arg_call
        match _node:
            case ast.ClassDef() as node:
                if id(node) in excluded_class_ids: return
                for base in node.bases:
                    if (bname := name_id(base)) in member_by_leaf:
                        _h__fail(node.lineno, f'class `{node.name}` inherits from hollow leaf `{bname}`')
                        return
                visit_children(node, _visit)
            case ast.Import() as node:
                del node
            case ast.ImportFrom() as node:
                del node
            case ast.AnnAssign() as node:
                _h__visit_annotation(node.annotation)
                if (value_node := node.value) is not None: _visit(value_node)
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node: _h__visit_function(node)
            case ast.Subscript() as node:
                if _s__in_annotation:
                    outer = name_id(node.value)
                    inner = name_id(node.slice)
                    if outer in ('type', 'Type'):
                        if inner == base_name and rewrite_type_base:
                            _h__record_span(node, base_name)
                            return
                        if inner is not None and inner in member_by_leaf:
                            _h__record_span(node, base_name)
                            _s_rewritten_leaves.add(inner)
                            return
                visit_children(node, _visit)
            case ast.Call() as node:
                if (callee := name_id(node.func)) is not None and callee in member_by_leaf:
                    if node.args or node.keywords:
                        _h__fail(node.lineno, f'hollow leaf `{callee}(...)` is instantiated with arguments; use `collapse-hollow-subclasses` instead')
                        return
                    _h__record_span(node, f'{base_name}.{member_by_leaf[callee]}')
                    _s_rewritten_leaves.add(callee)
                    _s_used_zero_arg_call = True
                    return
                if callee is not None and _h__try_rewrite_builtin_type_check(node, callee): return
                visit_children(node, _visit)
            case ast.Attribute() as node:
                if (owner := name_id(node.value)) is not None and owner in member_by_leaf:
                    _h__record_span(node.value, f'{base_name}.{member_by_leaf[owner]}')
                    _s_rewritten_leaves.add(owner)
                    _s_used_bare_class_ref = True
                    return
                visit_children(node, _visit)
            case ast.Name() as node:
                if node.id not in member_by_leaf: return
                if _s__in_annotation:
                    _h__record_span(node, base_name)
                    _s_rewritten_leaves.add(node.id)
                    return
                _h__record_span(node, f'{base_name}.{member_by_leaf[node.id]}')
                _s_rewritten_leaves.add(node.id)
                _s_used_bare_class_ref = True
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (_s_rewritten_leaves, _s_span_edits, _s_unsafe_reason, _s_used_bare_class_ref)
_HollowEnumLeafSpec = declare_record('_HollowEnumLeafSpec', [('cls_obj', 'OverlapClass'), ('module_name', 'str'), ('simple_name', 'str'), ('member_name', 'str'), ('attr_values', 'Mapping[str, str]'), ('attr_is_tuple', 'Mapping[str, bool]')], slots=True)

def _extract_affix_keyword(cls_node: ast.ClassDef) -> str: return '' if (affix_node := {kw.arg: kw.value for kw in cls_node.keywords if kw.arg}.get('affix')) is None else _LiteralValueProbe().string_constant(affix_node) or ''

def _class_keyword_refusal_reason(cls_node: ast.ClassDef, *, allow_standard_metaclass: bool, allow_declared_name: bool=False) -> str:
    if (reg_kws := sorted(set((kw_by_name := {kw.arg: kw.value for kw in cls_node.keywords if kw.arg})) & (_REGISTRY_CLASS_KEYWORDS - {'declared_name'} if allow_declared_name else _REGISTRY_CLASS_KEYWORDS))):
        return f'passes registration keyword `{reg_kws[0]}=...`'
    if (meta_node := kw_by_name.get('metaclass')) is not None:
        meta_name = name_id(meta_node) or ''
        if not allow_standard_metaclass or meta_name not in _STANDARD_METACLASS_NAMES: return f'uses custom metaclass `{meta_name}`'
    return ''

def _derive_member_names(leaf_names: Sequence[str], base_name: str, affix: str) -> dict[str, str]:
    if not (suffix := affix) and len(base_name) >= 4 and all((name.endswith(base_name) and len(name) > len(base_name) for name in leaf_names)): suffix = base_name
    result: dict[str, str] = {}
    used: set[str] = set()
    for leaf_name in leaf_names:
        if not (candidate := _upper_snake(leaf_name[:-len(suffix)] if suffix and leaf_name.endswith(suffix) and (len(leaf_name) > len(suffix)) else leaf_name)).isidentifier() or candidate in used:
            candidate = _upper_snake(leaf_name)
        if not candidate.isidentifier() or candidate in used: return {}
        used.add(candidate)
        result[leaf_name] = candidate
    return result

def _render_enum_class_lines(*, base: OverlapClass, base_source: str, specs: Sequence[_HollowEnumLeafSpec], schema_order: Sequence[str], schema_annotations: Mapping[str, str], base_body: _ClassBodyAttrExtractor) -> tuple[str, ...]:
    lines: list[str] = [f'class {base.facts.simple_name}(Enum):']
    if base_body.docstring:
        lines.extend((f'{_INDENT}{doc_line.lstrip()}' if doc_line.strip() else '' for doc_line in base_body.docstring.splitlines()))
        lines.append('')
    if not schema_order: lines.extend((f'{_INDENT}{spec.member_name} = {spec.member_name.lower()!r}' for spec in specs))
    else:
        val_tuples = [tuple((spec.attr_values[attr] for attr in schema_order)) for spec in specs]
        all_distinct = len(set(val_tuples)) == len(val_tuples)
        single_non_tuple = len(schema_order) == 1 and all_distinct and (not any((spec.attr_is_tuple.get(schema_order[0], False) for spec in specs)))
        needs_key_prefix = not all_distinct
        for spec in specs:
            if single_non_tuple: rhs = spec.attr_values[schema_order[0]]
            elif needs_key_prefix:
                vals = ', '.join((spec.attr_values[attr] for attr in schema_order))
                rhs = f'({spec.member_name.lower()!r}, {vals})'
            elif len(schema_order) == 1: rhs = f'({spec.attr_values[schema_order[0]]},)'
            else:
                vals = ', '.join((spec.attr_values[attr] for attr in schema_order))
                rhs = f'({vals})'
            lines.append(f'{_INDENT}{spec.member_name} = {rhs}')
        lines.append('')
        init_params: list[str] = ['self']
        if needs_key_prefix: init_params.append('_key: str')
        for attr in schema_order:
            ann = schema_annotations.get(attr, '')
            init_params.append(f'{attr}: {ann}' if ann else attr)
        lines.append(f"{_INDENT}def __init__({', '.join(init_params)}) -> None:")
        if needs_key_prefix: lines.append(f'{_INDENT}{_INDENT}del _key')
        for attr in schema_order:
            if (ann := schema_annotations.get(attr, '')): lines.append(f'{_INDENT}{_INDENT}self.{attr}: {ann} = {attr}')
            else: lines.append(f'{_INDENT}{_INDENT}self.{attr} = {attr}')
    base_src_lines = base_source.splitlines()
    for method_node in base_body.methods:
        m_start = statement_start_line(method_node)
        lines.append('')
        lines.extend(base_src_lines[m_start - 1:method_node.end_lineno or method_node.lineno])
    return tuple((f'{line}\n' for line in lines))

@dataclass(frozen=True, kw_only=True)
class CollapseHollowHierarchyToEnumOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]
        index = snapshot.overlap_class_index
        verdicts = snapshot.class_overlap_verdicts
        for reason in (_registered_family_refusal_reason(snapshot, base), _open_extension_ancestor_refusal_reason(snapshot, base)): NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
        uses_declared_family = False
        lineage: list[str] = [base.symbol]
        try: lineage.extend((sym for sym in verdicts.linearized(base.symbol) if sym != base.symbol))
        except (ValueError, NeedsInput) as error: raise NeedsInput(f'`{base.qualname}` has no proved MRO: {error}', NeededInput.PROOF) from error
        uses_declared_family = any((sym.rsplit('.', 1)[-1] == DeclaredFamily.__name__ or ((anc_f := (index.classes_by_symbol.get(sym) or verdicts.ancestor(sym))) is not None and any((raw_b.rsplit('.', 1)[-1] == DeclaredFamily.__name__ for raw_b in anc_f.declared_base_names))) for sym in lineage))
        lineage_names: set[str] = {base.facts.simple_name}
        for sym in lineage:
            if sym in _STANDARD_SKIP_PROVIDERS: continue
            NeedsInput.fail_if((leaf := sym.rsplit('.', 1)[-1]) in _ENUM_BASE_NAMES, f'`{base.qualname}` is already an `Enum` (`{leaf}`).', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(leaf in _EXCEPTION_BASE_NAMES, f'`{base.qualname}` is an exception hierarchy (`{leaf}`).', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(sym != base.symbol, f'`{base.qualname}` inherits nominal provider `{sym}`; replacing its bases with `Enum` would erase that ancestry and its inherited contract.', NeededInput.SOURCE_CHANGE)
            if leaf == DeclaredFamily.__name__:
                uses_declared_family = True
                continue
            NeedsInput.fail_if(leaf in _NON_DECLARED_FAMILY_REGISTERING_BASES, f'`{base.qualname}` inherits registering family `{leaf}`; cannot collapse to `Enum`.', NeededInput.PROOF)
            if (facts := (index.classes_by_symbol.get(sym) or verdicts.ancestor(sym))) is not None:
                lineage_names.add(facts.simple_name)
                NeedsInput.fail_if((facts.declares_autoregister_meta or facts.is_registration_authority) and (not any((b.rsplit('.', 1)[-1] == DeclaredFamily.__name__ for b in facts.declared_base_names))), f'`{facts.qualname}` uses custom registration authority; cannot collapse to `Enum`.', NeededInput.PROOF)
                for raw_base in facts.declared_base_names:
                    NeedsInput.fail_if((bleaf := raw_base.rsplit('.', 1)[-1]) in _ENUM_BASE_NAMES, f'`{base.qualname}` is already an `Enum`.', NeededInput.SOURCE_CHANGE)
                    NeedsInput.fail_if(bleaf in _EXCEPTION_BASE_NAMES, f'`{base.qualname}` is an exception hierarchy.', NeededInput.SOURCE_CHANGE)
                    if bleaf == DeclaredFamily.__name__: uses_declared_family = True
                    else: NeedsInput.fail_if(bleaf in _NON_DECLARED_FAMILY_REGISTERING_BASES, f'`{facts.qualname}` inherits registering family `{bleaf}`.', NeededInput.PROOF)
                NeedsInput.fail_if('__init_subclass__' in facts.method_names and (not uses_declared_family), f'`{facts.qualname}` defines `__init_subclass__`; cannot collapse to `Enum`.', NeededInput.PROOF)
            if sym in index.classes_by_symbol:
                if '__init_subclass__' in (anc_members := _declared_member_names((anc_obj := OverlapClass.for_symbol(snapshot, sym)).node)):
                    raise NeedsInput(f'`{anc_obj.qualname}` defines `__init_subclass__`.', NeededInput.PROOF)
                if (reg_members := sorted(anc_members & _REGISTRATION_MEMBER_NAMES)): raise NeedsInput(f'`{anc_obj.qualname}` declares `{reg_members[0]}`.', NeededInput.PROOF)
                if (kw_refusal := _class_keyword_refusal_reason(anc_obj.node, allow_standard_metaclass=True, allow_declared_name=uses_declared_family)):
                    raise NeedsInput(f'`{anc_obj.qualname}` {kw_refusal}.', NeededInput.PROOF)
                NeedsInput.fail_if(_node_accesses_subclasses_dunder(anc_obj.node), f'`{anc_obj.qualname}` uses `.__subclasses__()`.', NeededInput.PROOF)
        NeedsInput.fail_if(_has_dataclass_decorator(base.node), f'`{base.qualname}` is a dataclass with instance construction; use `collapse-hollow-subclasses` instead.', NeededInput.SOURCE_CHANGE)
        _base_body = _ClassBodyAttrExtractor(parsed_by_path[base.file_path].source)
        _base_body.inspect_class(base.node)
        if _base_body.unsupported_reason: raise NeedsInput(f'base `{base.qualname}` {_base_body.unsupported_reason}.', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((method_refusal := _ClassmethodOrInitCheck().check_methods(_base_body.methods)), f'base `{base.qualname}` cannot collapse to `Enum`: {method_refusal}.', NeededInput.SOURCE_CHANGE)
        if len((direct_children := index.children_by_symbol.get(base.symbol, ()))) < 2:
            raise NeedsInput(f'`{base.qualname}` needs at least 2 direct concrete leaf subclasses to collapse to `Enum`.', NeededInput.SOURCE_CHANGE)
        leaf_objs: list[OverlapClass] = []
        leaf_bodies: list[_ClassBodyAttrExtractor] = []
        _schema_order: list[str] = list(_base_body.attr_order)
        _schema_annotations: dict[str, str] = dict(_base_body.attr_annotations)
        for child_sym in sorted(direct_children, key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line)):
            if (child_facts := index.classes_by_symbol.get(child_sym)) is None: continue
            NeedsInput.fail_if(index.children_by_symbol.get(child_sym), f'subclass `{child_facts.qualname}` has its own subclasses; cannot flatten to `Enum`.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(child_facts.is_abstract, f'subclass `{child_facts.qualname}` is abstract.', NeededInput.SOURCE_CHANGE)
            child_obj = OverlapClass.for_symbol(snapshot, child_sym)
            for reason in (_registered_family_refusal_reason(snapshot, child_obj), _open_extension_ancestor_refusal_reason(snapshot, child_obj)): NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(len(child_obj.node.bases) != 1 or [kw for kw in child_obj.node.keywords if not (uses_declared_family and kw.arg == 'declared_name')], f'subclass `{child_obj.qualname}` has multiple bases or class keywords.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(child_obj.node.decorator_list, f'subclass `{child_obj.qualname}` carries decorators.', NeededInput.SOURCE_CHANGE)
            body = _ClassBodyAttrExtractor(parsed_by_path[child_obj.file_path].source)
            body.inspect_class(child_obj.node)
            if body.unsupported_reason: raise NeedsInput(f'subclass `{child_obj.qualname}` {body.unsupported_reason}.', NeededInput.SOURCE_CHANGE)
            if body.methods: raise NeedsInput(f'subclass `{child_obj.qualname}` overrides method `{body.methods[0].name}`; not a pure-data hollow leaf.', NeededInput.SOURCE_CHANGE)
            for attr in body.attr_order:
                NeedsInput.fail_if(not body.attr_is_pure.get(attr, False), f'subclass `{child_obj.qualname}` binds non-constant expression on `{attr}`.', NeededInput.PROOF)
                if attr not in _schema_order: _schema_order.append(attr)
                if attr not in _schema_annotations and attr in body.attr_annotations: _schema_annotations[attr] = body.attr_annotations[attr]
            leaf_objs.append(child_obj)
            leaf_bodies.append(body)
        for attr in _schema_order:
            NeedsInput.fail_if(attr in vars(Enum) or re.fullmatch('_[^_](?:.*[^_])?_', attr), f"`{base.qualname}` requires attribute `{attr}` in Enum's reserved namespace; the generated initializer cannot preserve that attribute contract.", NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(attr in _base_body.attr_values and (not _base_body.attr_is_pure.get(attr, False)), f'base `{base.qualname}` default for `{attr}` is not a pure constant.', NeededInput.PROOF)
        if not (member_names := _derive_member_names([obj.facts.simple_name for obj in leaf_objs], base.facts.simple_name, _extract_affix_keyword(base.node))):
            raise NeedsInput(f'could not derive unique `Enum` member names for subclasses of `{base.qualname}`.', NeededInput.OPERATION)
        _specs: list[_HollowEnumLeafSpec] = []
        for child_obj, body in zip(leaf_objs, leaf_bodies, strict=True):
            resolved_vals: dict[str, str] = {}
            resolved_is_tuple: dict[str, bool] = {}
            for attr in _schema_order:
                if attr in body.attr_values:
                    resolved_vals[attr] = body.attr_values[attr]
                    resolved_is_tuple[attr] = body.attr_is_tuple.get(attr, False)
                elif attr in _base_body.attr_values:
                    resolved_vals[attr] = _base_body.attr_values[attr]
                    resolved_is_tuple[attr] = _base_body.attr_is_tuple.get(attr, False)
                else: raise NeedsInput(f'subclass `{child_obj.qualname}` omits required attribute `{attr}` with no base default.', NeededInput.SOURCE_CHANGE)
            _specs.append(_HollowEnumLeafSpec(cls_obj=child_obj, module_name=parsed_by_path[child_obj.file_path].module_name, simple_name=child_obj.facts.simple_name, member_name=member_names[child_obj.facts.simple_name], attr_values=resolved_vals, attr_is_tuple=resolved_is_tuple))
        all_tracked_names = frozenset(lineage_names | {s.simple_name for s in _specs})
        for _parsed in snapshot.parsed_modules:
            if '__subclasses__' in _parsed.source and any((n in _parsed.source for n in all_tracked_names)) and (hit_line := _module_calls_subclasses_on_names(_parsed.module, all_tracked_names)):
                raise NeedsInput(f'`{_parsed.file_path}:{hit_line}` enumerates `{base.qualname}` via `.__subclasses__()`.', NeededInput.PROOF)
        if uses_declared_family and (usage_hit := _find_declared_family_usage_hit(snapshot, all_tracked_names)) is not None:
            hit_path, hit_line, hit_reason = usage_hit
            raise NeedsInput(f'`{hit_path}:{hit_line}` {hit_reason}; cannot collapse `DeclaredFamily` `{base.qualname}` to plain `Enum`.', NeededInput.PROOF)
        specs, schema_order, schema_annotations, base_body, _uses_df = (tuple(_specs), tuple(_schema_order), _schema_annotations, _base_body, uses_declared_family)
        RecordContractIndex.from_modules(ParsedModuleSet.of(snapshot.parsed_modules)).require_consumers_preserved(frozenset({base.symbol, *(spec.cls_obj.symbol for spec in specs)}))
        rationale = self.rationale_text(f'Collapses {len(specs)} stateless hollow subclass(es) of `{base.qualname}` into a single `Enum` owner and rewrites all references (Paper1 Thm 4.6; P158).')
        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        member_by_leaf: dict[str, str] = {}
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        edits: list[NominalSourceEdit] = []
        for spec in specs:
            dropped_by_module[spec.module_name].add(spec.simple_name)
            member_by_leaf[spec.simple_name] = spec.member_name
            del_start, del_end = _class_line_bounds(spec.cls_obj.node)
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
        NeedsInput.fail_if((non_direct_reason := _non_direct_import_refusal_reason(snapshot, (frozen_dropped_by_mod := {mod: frozenset(names) for mod, names in dropped_by_module.items()}), {spec.simple_name: spec.cls_obj.file_path for spec in specs})), non_direct_reason, NeededInput.PROOF)
        base_start, base_end = _class_line_bounds(base.node)
        deleted_lines_by_file[base.file_path].update(range(base_start, base_end + 1))
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_end, replacement_lines=_render_enum_class_lines(base=base, base_source=base_parsed.source, specs=specs, schema_order=schema_order, schema_annotations=schema_annotations, base_body=base_body), rationale=rationale))
        if (base_tree := as_ast(base_parsed.module, ast.Module)) is not None:
            base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
            base_bindings.collect_module(base_tree)
            if 'Enum' not in base_bindings.all_bound:
                edits.append(_append_import_lines_edit(base.file_path, base_parsed.source, base_tree, base_bindings.import_nodes, ('from enum import Enum',), frozenset(deleted_lines_by_file.get(base.file_path, ())), rationale))
        all_names = frozenset(member_by_leaf) | {base.facts.simple_name}
        used_bare_anywhere = False
        active_by_path: dict[str, tuple[ParsedModule, ast.Module, _TopLevelBindingsCollector, dict[str, str]]] = {}
        for parsed in snapshot.parsed_modules:
            if not any((name in parsed.source for name in all_names)) or (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            if not (active_members := _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=member_by_leaf, dropped_by_module=frozen_dropped_by_mod)) and (not base.facts.simple_name in parsed.source):
                continue
            active_by_path[parsed.file_path] = (parsed, tree_mod, bindings, active_members)
            excluded_ids = frozenset([*(id(spec.cls_obj.node) for spec in specs if spec.cls_obj.file_path == parsed.file_path), *([id(base.node)] if parsed.file_path == base.file_path else [])])
            _, _, _probe_rewriter_unsafe_reason, _probe_rewriter_used_bare_class_ref = _hollow_enum_ref_rewriter(tree_mod, member_by_leaf=active_members, excluded_class_ids=excluded_ids, base_name=base.facts.simple_name, rewrite_type_base=False)
            NeedsInput.fail_if(_probe_rewriter_unsafe_reason, f'`{parsed.file_path}`: {_probe_rewriter_unsafe_reason}', NeededInput.PROOF)
            if _probe_rewriter_used_bare_class_ref: used_bare_anywhere = True
        for file_path, (parsed, tree_mod, bindings, active_members) in active_by_path.items():
            excluded_ids = frozenset([*(id(spec.cls_obj.node) for spec in specs if spec.cls_obj.file_path == file_path), *([id(base.node)] if file_path == base.file_path else [])])
            _rewriter_rewritten_leaves, _rewriter_span_edits, _rewriter_unsafe_reason, _ = _hollow_enum_ref_rewriter(tree_mod, member_by_leaf=active_members, excluded_class_ids=excluded_ids, base_name=base.facts.simple_name, rewrite_type_base=used_bare_anywhere)
            NeedsInput.fail_if(_rewriter_unsafe_reason, f'`{file_path}`: {_rewriter_unsafe_reason}', NeededInput.PROOF)
            edits.extend(_coalesce_line_span_edits(file_path, parsed.source, _rewriter_span_edits, frozenset(deleted_lines_by_file.get(file_path, ())), rationale))
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=frozen_dropped_by_mod, canonical_file_path=base.file_path, canonical_module=base_parsed.module_name, canonical_name=base.facts.simple_name, needs_canonical_import=bool(_rewriter_rewritten_leaves), extra_import_lines=(), rationale=rationale))
            if file_path in deleted_lines_by_file and active_members: edits.extend(_prune_all_exports_edits(file_path, tree_mod, frozenset(active_members), rationale))
        return tuple(edits)

def is_stateless_hollow_enum_candidate_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]]) -> bool:
    if len(leaf_nodes_and_sources) < 2 or base_node.decorator_list or base_node.bases or _class_keyword_refusal_reason(base_node, allow_standard_metaclass=True): return False
    base_body = _ClassBodyAttrExtractor(base_source)
    base_body.inspect_class(base_node)
    if base_body.unsupported_reason or _ClassmethodOrInitCheck().check_methods(base_body.methods): return False
    schema_attrs: set[str] = set(base_body.attr_order)
    leaf_attr_sets: list[set[str]] = []
    for leaf_node, leaf_source in leaf_nodes_and_sources:
        if leaf_node.decorator_list or len(leaf_node.bases) != 1 or _class_keyword_refusal_reason(leaf_node, allow_standard_metaclass=False): return False
        leaf_body = _ClassBodyAttrExtractor(leaf_source)
        leaf_body.inspect_class(leaf_node)
        if leaf_body.unsupported_reason or leaf_body.methods: return False
        for attr in leaf_body.attr_order:
            if attr not in leaf_body.attr_values or not leaf_body.attr_is_pure.get(attr, False): return False
            schema_attrs.add(attr)
        leaf_attr_sets.append(set(leaf_body.attr_order))
    return all((not (not (attr in base_body.attr_values and base_body.attr_is_pure.get(attr, False)) and (not all((attr in aset for aset in leaf_attr_sets)))) for attr in schema_attrs))

def collapse_hollow_hierarchy_to_enum_operation(file_path: str, base_class: str, *, rationale: str='') -> CollapseHollowHierarchyToEnumOperation: return CollapseHollowHierarchyToEnumOperation(target=SourceRewriteTarget.for_symbol(file_path, base_class), rationale=rationale)

class HorizontalSubclassExplosionFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer):
    target_detector_names = ('horizontal_subclass_explosion',)
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        primary = finding.evidence[0]
        base_target = SourceRewriteTarget.for_symbol(primary.file_path, primary.symbol)
        enum_op = CollapseHollowHierarchyToEnumOperation(target=base_target)
        try:
            return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{enum_op.operation_key()}', reason=f'Collapses hollow subclasses of `{primary.symbol}` into a single `Enum` owner (P158).').with_proved_operation(enum_op, context))
        except (NeedsInput, ValueError): pass
        param_op = CollapseHollowSubclassesOperation(target=base_target)
        return self.prove_operation_for_finding(finding, context, param_op, f'Collapses hollow subclasses of `{primary.symbol}` into parameterized base calls (P158).', recipe_id=f'{finding.stable_id}-{param_op.operation_key()}')
__all__ = ('CollapseHollowHierarchyToEnumOperation', 'HorizontalSubclassExplosionFindingRecipeSynthesizer', 'collapse_hollow_hierarchy_to_enum_operation', 'is_stateless_hollow_enum_candidate_ast')
