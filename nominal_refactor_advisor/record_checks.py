from __future__ import annotations
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, ModuleNominalBindingAuthority, ModuleNominalBindingSnapshot
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from dataclasses import dataclass
from nominal_refactor_advisor.annotation_semantics import NOMINAL_ANNOTATION_SOURCE_AUTHORITY
from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.builtin_calls import BuiltinCall, BuiltinCallName, TypeQuery
from nominal_refactor_advisor.class_syntax_facets import CompactClassMemberDeclaration
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.source_location import SourceLocation
DeclaredAttributeCheck = declare_record('DeclaredAttributeCheck', [('location', 'SourceLocation'), ('subject_type', 'tuple[str, ...]'), ('attribute', 'str'), ('expected_type', 'CompactNominalReference'), ('expression', 'str')])

@dataclass(frozen=True)
class DeclaredTypeCheckModule:
    bindings: ModuleNominalBindingSnapshot
    checks: tuple[DeclaredAttributeCheck, ...]
    @classmethod
    def collect(cls, module: ParsedModule, *, include_checks: bool=True) -> DeclaredTypeCheckModule:
        bindings = ModuleNominalBindingAuthority(module).snapshot_before(None)
        checks: list[DeclaredAttributeCheck] = []
        if not include_checks: return cls(bindings, ())
        cls_stack: list[str] = []
        fn_stack: list[str] = []
        subjects_stack: list[dict[str, tuple[str, ...]]] = []
        locals_stack: list[frozenset[str]] = []
        def record(node: ast.AST, value: ast.AST, expected: ast.AST) -> None:
            if not subjects_stack or not isinstance(value, ast.Attribute) or not isinstance(value.value, ast.Name): return
            if (subj := subjects_stack[-1].get(value.value.id)) is None or (exp := NOMINAL_ANNOTATION_SOURCE_AUTHORITY.reference_parts_or_none(expected)) is None or any(exp[0] in sc for sc in locals_stack): return
            checks.append(DeclaredAttributeCheck(SourceLocation(module.file_path, node.lineno, '.'.join((*cls_stack, *fn_stack)) or '<module>'), subj, value.attr, bindings.reference_for(exp), ast.unparse(node)))
        def walk(node: ast.AST) -> None:
            match node:
                case ast.Lambda(): return
                case ast.ClassDef(name=nm):
                    cls_stack.append(nm)
                    try:
                        for ch in ast.iter_child_nodes(node): walk(ch)
                    finally: cls_stack.pop()
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    assigned = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
                    params = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                    subjs = {p.arg: pts for p in params if p.arg not in assigned for ann in declared_annotations(p) if (pts := NOMINAL_ANNOTATION_SOURCE_AUTHORITY.reference_parts_or_none(ann)) is not None}
                    if cls_stack and not fn_stack and params and params[0].arg == 'self' and 'self' not in assigned and not any(isinstance(d, ast.Name) and d.id in {'staticmethod', 'classmethod'} for d in node.decorator_list):
                        subjs['self'] = (*cls_stack,)
                    fn_stack.append(node.name); subjects_stack.append(subjs); locals_stack.append(assigned | LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node))
                    try:
                        for ch in ast.iter_child_nodes(node): walk(ch)
                    finally: fn_stack.pop(); subjects_stack.pop(); locals_stack.pop()
                case ast.Call():
                    if (args := BuiltinCallName.isinstance_arguments(node)) is not None and BuiltinCallName.ISINSTANCE.resolves_unshadowed(node.func, bindings.resolves_unshadowed_builtin, locals_stack): record(node, *args)
                    for ch in ast.iter_child_nodes(node): walk(ch)
                case ast.Compare(ops=[ast.Is() | ast.IsNot() | ast.Eq() | ast.NotEq()]):
                    for call, exp in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
                        if isinstance(call, ast.Call) and isinstance((q := BuiltinCall.decoded(call)), TypeQuery) and q.builtin.resolves_unshadowed(call.func, bindings.resolves_unshadowed_builtin, locals_stack) and not call.keywords: record(node, q.queried, exp)
                    for ch in ast.iter_child_nodes(node): walk(ch)
                case _:
                    for ch in ast.iter_child_nodes(node): walk(ch)
        walk(module.module)
        return cls(bindings, tuple(checks))

@dataclass(frozen=True)
class DeclaredAttributeContractResolver:
    class_index: CompactClassFamilyIndex
    class_resolver: CompactClassReferenceResolver
    modules: dict[str, DeclaredTypeCheckModule]
    def field(self, symbol: str, name: str, seen: frozenset[str]=frozenset()) -> tuple[CompactIndexedClass, CompactClassMemberDeclaration] | None:
        if symbol in seen: return None
        owner = self.class_index.classes_by_symbol[symbol]
        for member in owner.direct_member_declarations:
            if member.name == name: return (owner, member) if member.annotation_reference_parts is not None else None
        if name in owner.method_names: return None
        candidates = [found for base in owner.resolved_base_symbols if (found := self.field(base, name, seen | {symbol})) is not None]
        return candidates[0] if len(candidates) == 1 else None
    def resolve(self, module_name: str, check: DeclaredAttributeCheck) -> tuple[SourceLocation, str] | None:
        if (field := (None if (symbol := self.class_resolver.symbol_for(module_name=module_name, reference_parts=check.subject_type, allow_unique_unqualified=False)) is None else self.field(symbol, check.attribute))) is None:
            return None
        owner, member = field
        if (parts := member.annotation_reference_parts) is None: return None
        declared = self.modules[owner.module_name].bindings.reference_for(parts)
        return None if not (declared_symbol == self.class_resolver.symbol_for(module_name=module_name, reference_parts=check.expected_type.resolved_parts, allow_unique_unqualified=False) if (declared_symbol := self.class_resolver.symbol_for(module_name=owner.module_name, reference_parts=declared.resolved_parts, allow_unique_unqualified=False)) is not None else declared.names_builtin(check.expected_type.resolved_parts)) else (SourceLocation(owner.file_path, member.line, f'{owner.qualname}.{member.name}'), member.annotation_expression)
