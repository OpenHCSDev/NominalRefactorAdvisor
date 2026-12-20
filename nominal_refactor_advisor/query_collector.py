"""Reference, field, call, roster, and CLI argv collector for `nra query`."""

from __future__ import annotations

from nominal_refactor_advisor.class_index import ModuleNominalBindingTimeline
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace

import ast
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    import_modules,
    optional_values,
)
from nominal_refactor_advisor.ast_projection import (
    AstNodeVisitor,
    ComprehensionVisitor,
    ExpressionReference,
    ForLoopVisitor,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.lexical_scopes import ScopeBindingProjection
from nominal_refactor_advisor.query_ast_probes import (
    _ARGPARSE_DECL_CALL_NAMES,
    argparse_dest,
    _PASSTHROUGH_ITER_FUNCS,
    _AttrAccessProbe,
    _bare_name_id,
    _BitOrOpProbe,
    _CallFuncUnwrapProbe,
    _collect_bound_targets,
    _compact_expr_label,
    _constant_str_values,
    _CtxModeProbe,
    _DocstringConstantIdProbe,
    _dotted_name,
    _DottedOwnerProbe,
    _is_enumerate_call,
    _is_items_call,
    _leading_positional_args,
    _is_property_decorator,
    _LambdaNodeProbe,
    _ConstructionAssignProbe,
    _answered_from,
    _FirstUseIndex,
    _name_or_attr_tail,
    _statement_blocks,
    _SequenceEltsProbe,
    _TupleDescentProbe,
)
from nominal_refactor_advisor.query_records import (
    DeclareAccess,
    ReadAccess,
    WriteAccess,
    _CLI_RUNNER_TOKENS,
    _CONTAINER_ELEMENT_WRAPPERS,
    _FAMILY_ITER_METHOD_NAMES,
    _MAPPING_VALUE_MARK,
    _MAPPING_VALUE_VIEWS,
    _MAPPING_VALUE_WRAPPERS,
    _MAX_ROSTER_LITERAL_ITEMS,
    _MEMBER_ROSTER_ATTR_NAMES,
    _NON_CLASS_TYPE_NAMES,
    _SIGNATURE_KEEPING_DECORATORS,
    SELF_TYPE_SENTINEL,
    _TYPE_WRAPPER_NAMES,
    ArgvBuilderTuple,
    CallArgTuple,
    CallShapeTuple,
    ClassCallTuple,
    ConstructionTuple,
    CallSiteTuple,
    ReceiverConstructionTuple,
    SuperCallTuple,
    FamilyRosterTuple,
    FieldAccessTuple,
    SignatureTuple,
    MemberBindingTuple,
    MemberTypeTuple,
    ParamSignatureTuple,
    ReferenceSiteTuple,
    _is_receiver_param_name,
    _looks_like_class_identifier,
    extract_cli_flags,
    iterated_type,
    mapping_value_type,
    extract_cli_scripts,
    has_cli_runner_token,
)



@dataclass(frozen=True)
class _ConstructionUse:
    """An inferred construction awaiting the complete positioned-use inventory."""

    constructed: str
    scope: str
    block: Sequence[ast.stmt]
    position: int
    target: ast.expr

    def resolve(self, first_uses: _FirstUseIndex) -> ConstructionTuple:
        member, literal, handed_on = first_uses.for_suffix(
            self.block, self.position, self.target
        )
        return (
            self.constructed,
            self.scope,
            self.block[self.position].lineno,
            first_uses.label(self.target),
            member,
            literal,
            handed_on,
        )


def first_docstring_line(
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    """The first line of a declaration's docstring, or "" when it has none."""
    doc = ast.get_docstring(node, clean=True)
    return doc.splitlines()[0].strip() if doc else ""

class _AnnotationTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        for raw in _constant_str_values(node):
            self.result = self._collector._raw_type_from_string_annotation(raw)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == SELF_TYPE_SENTINEL:
            self.result = SELF_TYPE_SENTINEL
        else:
            self.result = self._collector._resolve_type_symbol(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = _dotted_name(node)
        if dotted.rsplit(".", 1)[-1] == SELF_TYPE_SENTINEL:
            self.result = SELF_TYPE_SENTINEL
        else:
            self.result = self._collector._resolve_type_symbol(dotted)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if not op_probe.is_bitor:
            return
        self.result = self._collector._raw_union_type((node.left, node.right))

    def visit_Subscript(self, node: ast.Subscript) -> None:
        base_tail = _dotted_name(node.value).rsplit(".", 1)[-1]
        if base_tail in _TYPE_WRAPPER_NAMES:
            if base_tail == "Annotated":
                seq = _SequenceEltsProbe()
                seq.visit(node.slice)
                if seq.elts:
                    self.result = self._collector._raw_type_from_annotation(seq.elts[0])
                    return
            self.result = self._collector._raw_type_from_annotation(node.slice)
            return
        if base_tail == "Union":
            seq = _SequenceEltsProbe()
            seq.visit(node.slice)
            self.result = self._collector._raw_union_type(seq.elts)
            return
        if base_tail in _CONTAINER_ELEMENT_WRAPPERS:
            return
        self.result = self._collector._raw_type_from_annotation(node.value)


class _AnnotationElemTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        for raw in _constant_str_values(node):
            self.result = self._collector._elem_type_from_string_annotation(raw)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if op_probe.is_bitor:
            self.result = self._collector._elem_type_from_annotation(
                node.left
            ) or self._collector._elem_type_from_annotation(node.right)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        base_tail = _dotted_name(node.value).rsplit(".", 1)[-1]
        if base_tail in _TYPE_WRAPPER_NAMES:
            self.result = self._collector._elem_type_from_annotation(node.slice)
            return
        if base_tail in _CONTAINER_ELEMENT_WRAPPERS:
            seq = _SequenceEltsProbe()
            seq.visit(node.slice)
            if _positional_tuple(seq.elts):
                return
            inner = seq.elts[0] if seq.elts else node.slice
            self.result = self._collector._type_from_annotation(inner)
            return
        if base_tail in _MAPPING_VALUE_WRAPPERS:
            seq = _SequenceEltsProbe()
            seq.visit(node.slice)
            value_type = (
                self._collector._type_from_annotation(seq.elts[1]) if len(seq.elts) == 2 else ""
            )
            if value_type:
                self.result = f"{_MAPPING_VALUE_MARK}{value_type}"


def _positional_tuple(elts: Sequence[ast.expr]) -> bool:
    """`tuple[A, B]`: each position has its own type, so no one type is the element type
    (`tuple[A, ...]` is homogeneous)."""
    return len(elts) > 1 and ast.unparse(elts[1]) != "..."


def _decorator_tails(node: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    """A function's decorator names, last dotted part (`functools.cache` is `cache`)."""
    return frozenset(_name_or_attr_tail(dec) for dec in node.decorator_list)


class _SliceProbe(ShallowAstNodeProbe):
    """Whether a subscript's index is a slice (`[a:b]`), which selects a container, not an element."""

    def __init__(self) -> None:
        self.found = False

    def visit_Slice(self, node: ast.Slice) -> None:
        self.found = True


class _ExprTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Name(self, node: ast.Name) -> None:
        bound = self._collector._lookup_var_type(node.id)
        if bound:
            self.result = bound
            return
        if self._collector._is_receiver(node.id):
            self.result = self._collector._current_class_fqn()
            return
        resolved = self._collector._resolve_head(node.id)
        if resolved and (
            node.id in self._collector._local_class_names
            or _looks_like_class_identifier(node.id)
        ):
            self.result = resolved

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _bare_name_id(node.value) == "self":
            cur_cls = self._collector._current_class_fqn()
            if cur_cls:
                self.result = self._collector._lookup_local_class_member_val(
                    cur_cls, node.attr
                )
            return
        dotted = _dotted_name(node)
        if dotted and _looks_like_class_identifier(node.attr):
            resolved = self._collector._resolve_type_symbol(dotted)
            if resolved:
                self.result = resolved
                return
        inner_type = self._collector._infer_expr_type(node.value)
        if inner_type:
            self.result = self._collector._lookup_local_class_member_val(
                inner_type, node.attr
            )

    def visit_Call(self, node: ast.Call) -> None:
        fn_probe = _CallCalleeTypeProbe(self._collector, node)
        fn_probe.visit(node.func)
        self.result = fn_probe.result

    def visit_Subscript(self, node: ast.Subscript) -> None:
        slicing = _SliceProbe()
        slicing.visit(node.slice)
        if slicing.found:
            # `items[-n:]` is the container again, not one of its elements.
            return
        ident = _bare_name_id(node.value)
        container_elem = (
            self._collector._lookup_var_elem_type(ident)
            if ident
            else self._collector._raw_elem_type(node.value)
        )
        self.result = mapping_value_type(container_elem)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        body_t = self._collector._infer_expr_type(node.body)
        else_t = self._collector._infer_expr_type(node.orelse)
        if body_t and not else_t:
            self.result = body_t
        elif else_t and not body_t:
            self.result = else_t
        elif body_t == else_t:
            self.result = body_t


class _SpecialCalleeTypeResolver(ABC, metaclass=AutoRegisterMeta):
    """Nominal family resolving return types of special built-in/receiver callees."""

    __registry__: ClassVar[dict[str, type[_SpecialCalleeTypeResolver]]]
    __registry_key__: ClassVar[str] = "callee_name"
    callee_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def resolve(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> str: ...


class _CurrentClassCalleeTypeResolver(_SpecialCalleeTypeResolver):
    @classmethod
    def resolve(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> str:
        del call_node
        return collector._current_class_fqn()


class _ClsCalleeTypeResolver(_CurrentClassCalleeTypeResolver):
    callee_name = "cls"


class _SuperCalleeTypeResolver(_CurrentClassCalleeTypeResolver):
    callee_name = "super"


class _TypeCalleeTypeResolver(_SpecialCalleeTypeResolver):
    callee_name = "type"

    @classmethod
    def resolve(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> str:
        if len(call_node.args) == 1:
            return collector._infer_expr_type(call_node.args[0])
        return ""


class _CallCalleeTypeProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> None:
        self._collector = collector
        self._call_node = call_node
        self.result = ""

    def visit_Name(self, node: ast.Name) -> None:
        special = _SpecialCalleeTypeResolver.__registry__.get(node.id)
        if special is not None:
            self.result = special.resolve(self._collector, self._call_node)
        elif (
            node.id in self._collector._local_class_names
            or _looks_like_class_identifier(node.id)
        ):
            self.result = self._collector._resolve_type_symbol(node.id)
        else:
            self.result = self._collector._local_return_types.get(node.id, ("", ""))[0]

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "__new__" and self._call_node.args:
            allocated = self._collector._infer_expr_type(self._call_node.args[0])
            if allocated:
                self.result = allocated
                return
        owner_type = self._collector._infer_expr_type(node.value)
        if owner_type:
            member_val = self._collector._lookup_local_class_member_call_val(
                owner_type, node.attr
            )
            if member_val:
                self.result = member_val
                return
            return
        if _looks_like_class_identifier(node.attr):
            dotted = _dotted_name(self._call_node.func)
            if dotted:
                self.result = self._collector._resolve_type_symbol(dotted)

    def visit_Call(self, node: ast.Call) -> None:
        self.result = self._collector._infer_expr_type(node)


class _IterElemTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.result = self._collector._lookup_var_elem_type(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_type = self._collector._infer_expr_type(node.value)
        if owner_type:
            self.result = self._collector._lookup_local_class_member_elem(
                owner_type, node.attr
            )

    def visit_Call(self, node: ast.Call) -> None:
        callee_name = _bare_name_id(node.func)
        if callee_name in _PASSTHROUGH_ITER_FUNCS and node.args:
            self.result = self._collector._infer_iter_elem_type(node.args[0])
            return
        if callee_name in self._collector._local_return_types:
            self.result = self._collector._local_return_types[callee_name][1]
            return
        attr_probe = _AttrAccessProbe()
        attr_probe.visit(node.func)
        for owner, attr in attr_probe.matches:
            owner_type = self._collector._infer_expr_type(owner)
            if owner_type:
                elem = self._collector._lookup_local_class_member_call_elem(owner_type, attr)
                if elem:
                    self.result = elem
                    return
            if attr in _FAMILY_ITER_METHOD_NAMES:
                self.result = self._collector._family_element_type(owner_type, node)
            elif attr in _MAPPING_VALUE_VIEWS:
                self.result = mapping_value_type(self._collector._raw_elem_type(owner))

    def _infer_sequence_elts(self, elts: Sequence[ast.expr]) -> None:
        if not elts:
            return
        inferred = [
            t for elt in elts if (t := self._collector._infer_expr_type(elt))
        ]
        if inferred and len(set(inferred)) == 1:
            self.result = inferred[0]

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._infer_sequence_elts(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self._infer_sequence_elts(node.elts)

    def visit_Set(self, node: ast.Set) -> None:
        self._infer_sequence_elts(node.elts)

    def _infer_comp_elt(
        self,
        generators: Sequence[ast.comprehension],
        elt: ast.expr,
    ) -> None:
        pushed = 0
        for gen in generators:
            self._collector._push_type_frame()
            pushed += 1
            self._collector._bind_loop_target(gen.target, gen.iter)
        self.result = self._collector._infer_expr_type(elt)
        for _ in range(pushed):
            self._collector._pop_type_frame()

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._infer_comp_elt(node.generators, node.elt)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._infer_comp_elt(node.generators, node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._infer_comp_elt(node.generators, node.elt)


class _ExprChainProbe(ShallowAstNodeProbe):
    """Build a compact cross-module resolution chain when local receiver typing is empty."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.chain = ""

    def visit_Name(self, node: ast.Name) -> None:
        bound_chain = self._collector._lookup_var_chain(node.id)
        if bound_chain:
            self.chain = bound_chain
            return
        if node.id in self._collector._local_return_types:
            # This module's function, named and not called: the function object, whose
            # members (`told_from.register` on a `singledispatch`) are not its return type's.
            return
        resolved = self._collector._resolve_head(node.id)
        if resolved and not _looks_like_class_identifier(node.id):
            self.chain = f"@F:{resolved}"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_type = self._collector._infer_expr_type(node.value)
        if owner_type:
            self.chain = f"@T:{owner_type}|.{node.attr}"
            return
        owner_chain = self._collector._infer_expr_chain(node.value)
        if owner_chain:
            self.chain = f"{owner_chain}|.{node.attr}"

    def visit_Call(self, node: ast.Call) -> None:
        callee_name = _bare_name_id(node.func)
        if callee_name == "type" and len(node.args) == 1:
            self.chain = self._collector._infer_expr_chain(node.args[0])
            return
        if callee_name in _PASSTHROUGH_ITER_FUNCS and node.args:
            self.chain = self._collector._infer_expr_chain(node.args[0])
            return
        if callee_name:
            resolved = self._collector._resolve_head(callee_name)
            if resolved:
                self.chain = f"@F:{resolved}"
            return
        attr_probe = _AttrAccessProbe()
        attr_probe.visit(node.func)
        for owner, attr in attr_probe.matches:
            owner_type = self._collector._infer_expr_type(owner)
            if owner_type:
                if attr in _FAMILY_ITER_METHOD_NAMES:
                    self.chain = f"@E:{self._collector._family_element_type(owner_type, node)}"
                else:
                    self.chain = f"@T:{owner_type}|.{attr}()"
                return
            owner_chain = self._collector._infer_expr_chain(owner)
            if owner_chain:
                if attr in _MAPPING_VALUE_VIEWS:
                    self.chain = f"{owner_chain}|values"
                else:
                    self.chain = f"{owner_chain}|.{attr}()"
                return
            dotted = _dotted_name(node.func)
            if dotted:
                head, sep, rest = dotted.partition(".")
                resolved = self._collector._resolve_head(head)
                if resolved:
                    target = f"{resolved}.{rest}" if sep else resolved
                    self.chain = f"@F:{target}"
            return
        # Call(func=Call(...))
        unwrap = _CallFuncUnwrapProbe()
        unwrap.visit(node.func)
        if unwrap.funcs:
            self.chain = self._collector._infer_expr_chain(node.func)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        owner_chain = self._collector._infer_expr_chain(node.value)
        if owner_chain:
            self.chain = f"{owner_chain}|[]"

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.chain = self._collector._infer_expr_chain(
            node.body
        ) or self._collector._infer_expr_chain(node.orelse)


class _CalleeKeyProbe(ShallowAstNodeProbe):
    """How the index finds a called function: a class named directly (`@C:`), a module-level
    callable (`@F:`), or a member of a typed or chained receiver."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.owner_key = ""
        self.member = ""
        self.is_class_receiver = False

    def visit_Name(self, node: ast.Name) -> None:
        if self._collector._class_receiver_stack[-1:] == [node.id]:
            enclosing = self._collector._current_class_fqn()
            if enclosing:
                self.owner_key = f"@F:{enclosing}"
                self.is_class_receiver = True
                return
        resolved = self._collector._resolve_head(node.id)
        self.owner_key = f"@F:{resolved}" if resolved else ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.member = node.attr
        class_fqn = self._collector._class_named(_bare_name_id(node.value) or "")
        if class_fqn:
            self.owner_key = f"@C:{class_fqn}"
            return
        owner_type, owner_chain = self._collector._receiver_type_and_chain(node.value)
        self.owner_key = f"@T:{owner_type}" if owner_type else owner_chain


class _SuperMemberProbe(ShallowAstNodeProbe):
    """The member a `super().member` callee names; any other callee names none."""

    def __init__(self) -> None:
        self.member = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if ExpressionReference.decoded(node.value).called_name == super.__name__:
            self.member = node.attr

    @classmethod
    def of(cls, func: ast.expr) -> str:
        probe = cls()
        probe.visit(func)
        return probe.member


class _RosterKeyProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.keys: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        self.keys.extend(_constant_str_values(node))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _MEMBER_ROSTER_ATTR_NAMES:
            dotted = _dotted_name(node.value)
            if dotted:
                resolved = self._collector._resolve_type_symbol(dotted) or dotted
                self.keys.append(f"@member:{resolved}")


class _IsinstanceNarrowProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.var_name = ""
        self.narrow_type = ""

    def visit_Call(self, node: ast.Call) -> None:
        if _bare_name_id(node.func) != "isinstance" or len(node.args) != 2:
            return
        var_name = _bare_name_id(node.args[0])
        if not var_name:
            return
        narrow_type = self._collector._type_from_annotation(node.args[1])
        if narrow_type:
            self.var_name = var_name
            self.narrow_type = narrow_type


class _PrecollectModuleProbe(ShallowAstNodeProbe):
    """Pre-collect top-level function return annotations and module global types."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector

    def _record_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for ann in declared_annotations(node):
            val_t = self._collector._type_from_annotation(ann)
            elem_t = self._collector._elem_type_from_annotation(ann)
            if val_t or elem_t:
                self._collector._local_return_types[node.name] = (val_t, elem_t)
                self._collector.module_func_types[node.name] = (val_t, elem_t)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_fn(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ident = _bare_name_id(node.target)
        if not ident:
            return
        val_t = self._collector._type_from_annotation(node.annotation)
        elem_t = self._collector._elem_type_from_annotation(node.annotation)
        if val_t or elem_t:
            self._collector.module_func_types[ident] = (val_t, elem_t)


class _ClassBodyPrecollectProbe(ShallowAstNodeProbe):
    """Pre-collect a class's annotated fields, properties, and method return types."""

    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        member_types: dict[str, tuple[str, str]],
    ) -> None:
        self._collector = collector
        self._member_types = member_types

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _bare_name_id(node.target)
        if not field_name:
            return
        val_t = self._collector._type_from_annotation(node.annotation)
        elem_t = self._collector._elem_type_from_annotation(node.annotation)
        if val_t or elem_t:
            self._member_types[field_name] = (val_t, elem_t)

    def _record_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._collector._class_method_declarations.setdefault(
            self._collector._current_class_fqn(), {}
        )[node.name] = node
        for ret_ann in declared_annotations(node):
            val_t = self._collector._raw_type_from_annotation(ret_ann)
            elem_t = self._collector._elem_type_from_annotation(ret_ann)
            if val_t or elem_t:
                self._member_types[node.name] = (val_t, elem_t)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_method(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_method(node)


class _ClassBodyVisitProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        class_name: str,
        class_fqn: str,
    ) -> None:
        self._collector = collector
        self._class_name = class_name
        self._class_fqn = class_fqn

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _bare_name_id(node.target)
        if field_name:
            self._collector._add_field(
                field_name,
                line=node.lineno,
                mode=DeclareAccess.label,
                owner_hint=self._class_name,
                receiver_type=self._class_fqn,
            )
            self._collector.visit(node.annotation)
            for val in optional_values(node):
                self._collector.visit(val)
        else:
            self._collector.visit(node)

    def _visit_maybe_property(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if any(_is_property_decorator(d) for d in node.decorator_list):
            self._collector._add_field(
                node.name,
                line=node.lineno,
                mode=DeclareAccess.label,
                owner_hint=self._class_name,
                receiver_type=self._class_fqn,
            )
        self._collector.visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_maybe_property(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_maybe_property(node)

    def generic_visit(self, node: ast.AST) -> None:
        self._collector.visit(node)


class _SpecialBuiltinCallHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal family handling special bare-name Python calls during AST collection."""

    __registry__: ClassVar[dict[str, type[_SpecialBuiltinCallHandler]]]
    __registry_key__: ClassVar[str] = "call_name"
    call_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        """Return True if the call is fully handled and needs no generic symbol ref."""


class _TypeTestBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) >= 2:
            collector._record_type_test(call_node.args[1], call_node.lineno)
            return True
        return False


class _IsInstanceCallHandler(_TypeTestBuiltinCallHandler):
    call_name = "isinstance"


class _IsSubclassCallHandler(_TypeTestBuiltinCallHandler):
    call_name = "issubclass"


class _AttrAccessBuiltinCallHandler(_SpecialBuiltinCallHandler):
    access_mode: ClassVar[str]

    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) < 2:
            return False
        for attr_name in _constant_str_values(call_node.args[1]):
            if attr_name:
                recv_type, recv_chain = collector._receiver_type_and_chain(
                    call_node.args[0]
                )
                collector._add_field(
                    attr_name,
                    line=call_node.lineno,
                    mode=cls.access_mode,
                    owner_hint=_compact_expr_label(call_node.args[0]),
                    receiver_type=recv_type,
                    receiver_chain=recv_chain,
                )
        return True


class _GetAttrCallHandler(_AttrAccessBuiltinCallHandler):
    call_name = "getattr"
    access_mode = ReadAccess.label


class _HasAttrCallHandler(_AttrAccessBuiltinCallHandler):
    call_name = "hasattr"
    access_mode = ReadAccess.label


class _SetAttrCallHandler(_AttrAccessBuiltinCallHandler):
    call_name = "setattr"
    access_mode = WriteAccess.label


class _ObjectSetAttrCallHandler(_AttrAccessBuiltinCallHandler):
    """`object.__setattr__(self, "name", value)`, how frozen classes assign their fields."""

    call_name = "object.__setattr__"
    access_mode = WriteAccess.label


class _SetRosterBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) != 1:
            return False
        seq = _SequenceEltsProbe()
        seq.visit(call_node.args[0])
        if not seq.is_sequence:
            return False
        collector._record_roster(
            call_node,
            lineno=call_node.lineno,
            container_kind=cls.call_name,
            key_nodes=seq.elts,
        )
        collector._covered_roster_ids.add(id(call_node.args[0]))
        return True


class _FrozenSetCallHandler(_SetRosterBuiltinCallHandler):
    call_name = "frozenset"


class _SetCallHandler(_SetRosterBuiltinCallHandler):
    call_name = "set"


class _KeyLambdaBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if call_node.args:
            collector._hint_key_lambda(call_node.args[0], call_node.keywords)
        return False


class _SortedCallHandler(_KeyLambdaBuiltinCallHandler):
    call_name = "sorted"


class _MinCallHandler(_KeyLambdaBuiltinCallHandler):
    call_name = "min"


class _MaxCallHandler(_KeyLambdaBuiltinCallHandler):
    call_name = "max"


class _FirstLambdaBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) >= 2:
            collector._hint_lambda_arg(call_node.args[0], call_node.args[1])
        return False


class _MapCallHandler(_FirstLambdaBuiltinCallHandler):
    call_name = "map"


class _FilterCallHandler(_FirstLambdaBuiltinCallHandler):
    call_name = "filter"


class _CallFuncDispatchProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> None:
        self._collector = collector
        self._call = call_node

    def visit_Name(self, node: ast.Name) -> None:
        fn_name = node.id
        line = self._call.lineno
        self._collector._add_call(fn_name, fn_name, line=line, expr=f"{fn_name}(...)")
        handler = _SpecialBuiltinCallHandler.__registry__.get(fn_name)
        if handler is not None and handler.handle(self._collector, self._call):
            return
        resolved = self._collector._resolve_head(fn_name)
        if resolved:
            self._collector._add_ref(
                resolved, line=line, role="call", expr=f"{fn_name}(...)"
            )
            self._collector._mark_covered_dotted(self._call.func)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_label = _compact_expr_label(node.value)
        callee_dotted = f"{owner_label}.{node.attr}"
        line = self._call.lineno
        self._collector._add_call(
            node.attr,
            callee_dotted,
            line=line,
            expr=f"{callee_dotted}(...)",
        )
        dotted = _dotted_name(self._call.func)
        handler = _SpecialBuiltinCallHandler.__registry__.get(dotted)
        if handler is not None:
            handler.handle(self._collector, self._call)
        if dotted:
            head, sep, rest = dotted.partition(".")
            resolved = self._collector._resolve_head(head)
            if resolved:
                target = f"{resolved}.{rest}" if sep else resolved
                self._collector._add_ref(
                    target,
                    line=line,
                    role="call",
                    expr=f"{dotted}(...)",
                )
                self._collector._mark_covered_dotted(self._call.func)


class _TypeTestArgProbe(_TupleDescentProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector, line: int) -> None:
        self._collector = collector
        self._line = line

    def visit_Name(self, node: ast.Name) -> None:
        resolved = self._collector._resolve_head(node.id)
        if resolved:
            self._collector._add_ref(
                resolved, line=self._line, role="type_test", expr=node.id
            )
            self._collector._mark_covered_dotted(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = _dotted_name(node)
        if dotted:
            head, sep, rest = dotted.partition(".")
            resolved = self._collector._resolve_head(head)
            if resolved:
                target = f"{resolved}.{rest}" if sep else resolved
                self._collector._add_ref(
                    target, line=self._line, role="type_test", expr=dotted
                )
                self._collector._mark_covered_dotted(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if op_probe.is_bitor:
            self.visit(node.left)
            self.visit(node.right)


def _bind_target_var_or_self_field(
    collector: _ReferenceAndFieldCollector,
    target: ast.expr,
    inferred_type: str,
    elem_type: str = "",
    expr_chain: str = "",
) -> None:
    ident = _bare_name_id(target)
    if ident:
        collector._bind_var_type(ident, inferred_type, elem_type, expr_chain)
        return
    if not any((inferred_type, elem_type, expr_chain)):
        return
    attr_probe = _AttrAccessProbe()
    attr_probe.visit(target)
    value_key = f"@T:{inferred_type}" if inferred_type else expr_chain
    for owner, attr in attr_probe.matches:
        if _bare_name_id(owner) == "self":
            cur_cls = collector._current_class_fqn()
            if not cur_cls:
                continue
            if inferred_type or elem_type:
                member_map = collector._class_member_types.setdefault(cur_cls, {})
                existing = member_map.get(attr, ("", ""))
                member_map[attr] = (
                    existing[0] or inferred_type,
                    existing[1] or elem_type,
                )
            elif value_key:
                collector.member_bindings.append((f"@T:{cur_cls}", attr, value_key))
        elif value_key:
            owner_type, owner_chain = collector._receiver_type_and_chain(owner)
            target_key = f"@T:{owner_type}" if owner_type else owner_chain
            if target_key:
                collector.member_bindings.append((target_key, attr, value_key))


class _FormattedPartProbe(ShallowAstNodeProbe):
    """Inspect one element of an `ast.JoinedStr` (literal text vs formatted value)."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.literal_parts: list[str] = []
        self.preview_parts: list[str] = []
        self.refs: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        for raw in _constant_str_values(node):
            self.literal_parts.append(raw)
            self.preview_parts.append(raw)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        self.preview_parts.append("{" + _compact_expr_label(node.value, max_len=36) + "}")
        for key in self._collector._extract_roster_key(node.value):
            if key.startswith("@member:"):
                self.refs.append(key)


@dataclass(frozen=True)
class _NestedFunctionDeclaration:
    """An original function node and its enclosing lexical scope."""

    scope: tuple[str, ...]
    node: ast.FunctionDef | ast.AsyncFunctionDef


class _ReferenceAndFieldCollector(ForLoopVisitor, ComprehensionVisitor, AstNodeVisitor):
    """Single-pass AST collector for cross-module refs, typed field accesses, calls, rosters, and argv builders."""

    @classmethod
    def for_external(
        cls,
        namespace: PythonImportNamespace,
        top_bindings: Mapping[str, str],
        local_names: frozenset[str],
        tree: ast.Module,
    ) -> _ReferenceAndFieldCollector:
        return cls(
            module_name=namespace.import_name,
            module_bindings=ModuleNominalBindingTimeline.from_syntax(tree, namespace),
            top_bindings=top_bindings,
            local_top_level=local_names,
            local_class_names=local_names,
            first_uses=_FirstUseIndex.of(tree),
        )

    def __init__(
        self,
        *,
        module_name: str,
        module_bindings: ModuleNominalBindingTimeline,
        top_bindings: Mapping[str, str],
        local_top_level: frozenset[str],
        local_class_names: frozenset[str] = frozenset(),
        first_uses: _FirstUseIndex,
    ) -> None:
        self._first_uses = first_uses
        self._module_name = module_name
        self._module_bindings = module_bindings
        self._module_snapshot = module_bindings.final_snapshot
        self._top_bindings = top_bindings
        self._local_top_level = local_top_level
        self._local_class_names = local_class_names
        self._scope_stack: list[str] = []
        self._class_stack: list[str] = []
        self._receiver_stack: list[str] = []
        self._class_receiver_stack: list[str] = []
        """For each function being visited, its receiver: the first parameter when the function is
        defined directly in a class body, else "". A second parameter named `cls`, or a lambda's
        `cls`, is a plain parameter."""
        self._local_imports: dict[str, str] = {}
        self._local_bound_stack: list[frozenset[str]] = []
        self._class_scope_bindings: dict[str, ScopeBindingProjection] = {}
        self._var_type_stack: list[dict[str, str]] = [{}]
        self._var_elem_type_stack: list[dict[str, str]] = [{}]
        self._var_chain_stack: list[dict[str, str]] = [{}]
        self._class_member_types: dict[str, dict[str, tuple[str, str]]] = {}
        self._class_method_declarations: dict[
            str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
        ] = {}
        self._local_return_types: dict[str, tuple[str, str]] = {}
        self._lambda_arg_hints: dict[int, tuple[str, str]] = {}
        self._covered_ref_node_ids: set[int] = set()
        self._covered_roster_ids: set[int] = set()
        self._covered_argv_ids: set[int] = set()
        self._docstring_const_ids: set[int] = set()
        self._argparse_decl_depth: int = 0
        self._joined_str_depth: int = 0
        self._loop_depth: int = 0
        self.references: list[ReferenceSiteTuple] = []
        self.field_accesses: list[FieldAccessTuple] = []
        self.call_sites: list[CallSiteTuple] = []
        self.rosters: list[FamilyRosterTuple] = []
        self.argv_builders: list[ArgvBuilderTuple] = []
        self.namespace_dests: list[str] = []
        self.module_func_types: dict[str, tuple[str, str]] = {}
        self.param_signatures: list[ParamSignatureTuple] = []
        self.call_args: list[CallArgTuple] = []
        self._next_call_id: int = 0
        self.member_bindings: list[MemberBindingTuple] = []
        self.signatures: list[SignatureTuple] = []
        self.call_shapes: list[CallShapeTuple] = []
        self.class_calls: list[ClassCallTuple] = []
        self.constructions: list[ConstructionTuple] = []
        self._construction_uses: list[_ConstructionUse] = []
        self.receiver_constructions: list[ReceiverConstructionTuple] = []
        self.super_calls: list[SuperCallTuple] = []
        self.docstrings: list[tuple[str, str]] = []
        self.nested_functions: list[_NestedFunctionDeclaration] = []

    def visit_Module(self, node: ast.Module) -> None:
        for position, statement in enumerate(node.body):
            self._module_snapshot = self._module_bindings.snapshots[position]
            self.visit(statement)
        self.constructions.extend(
            use.resolve(self._first_uses) for use in self._construction_uses
        )
        self._construction_uses.clear()

    def _mark_leading_docstring(self, body: Sequence[ast.stmt]) -> None:
        if body:
            _DocstringConstantIdProbe(self._docstring_const_ids).visit(body[0])

    def precollect_module(self, tree: ast.Module) -> None:
        self._mark_leading_docstring(tree.body)
        probe = _PrecollectModuleProbe(self)
        for stmt in tree.body:
            probe.visit(stmt)

    def class_member_type_rows(self, cls_fqn: str) -> tuple[MemberTypeTuple, ...]:
        member_map = self._class_member_types.get(cls_fqn)
        if not member_map:
            return ()
        return tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(member_map.items())
            if val_t or elem_t
        )

    def module_func_type_rows(self) -> tuple[MemberTypeTuple, ...]:
        return tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(self.module_func_types.items())
            if val_t or elem_t
        )

    def _scope(self) -> str:
        if not self._scope_stack:
            return self._module_name
        return f"{self._module_name}.{'.'.join(self._scope_stack)}"

    def _current_class_fqn(self) -> str:
        if not self._class_stack:
            return ""
        return f"{self._module_name}.{'.'.join(self._class_stack)}"

    def _union_type(self, members: Sequence[ast.expr]) -> str:
        """The one class a union names besides `None`. `str | ArtifactSpec` has none: a
        builtin member resolves to no class, and the value may well be the `str`."""

        types = {
            self._type_from_annotation(member)
            for member in members
            if ast.unparse(member) != "None"
        }
        return next(iter(types)) if len(types) == 1 else ""

    def _raw_union_type(self, members: Sequence[ast.expr]) -> str:
        types = {
            self._raw_type_from_annotation(member)
            for member in members
            if ast.unparse(member) != "None"
        }
        return next(iter(types)) if len(types) == 1 else ""

    def _local_method_value_types(
        self, cls_fqn: str, attr: str
    ) -> tuple[str, str]:
        """Apply the declaration's decorators inside out, without calling the method.

        An undecorated method is a callable, not its annotated return. Binding
        descriptors retain the inner value; properties read the getter result.
        A locally annotated decorator can name its wrapper class. Unknown
        decorator results keep the expression's deferred callable chain instead
        of inventing a receiver from the function's return annotation.
        """
        node = self._class_method_declarations[cls_fqn][attr]
        value_types = ("", "")
        invocation_types = self._class_member_types.get(cls_fqn, {}).get(
            attr, ("", "")
        )
        for decorator in reversed(node.decorator_list):
            if _is_property_decorator(decorator):
                value_types = invocation_types
            elif _name_or_attr_tail(decorator) in _SIGNATURE_KEEPING_DECORATORS:
                continue
            else:
                applied = ast.Call(func=decorator, args=[], keywords=[])
                value_types = (
                    self._infer_expr_type(applied),
                    self._raw_elem_type(applied),
                )
                invocation_types = self._class_member_types.get(
                    value_types[0], {}
                ).get("__call__", ("", ""))
        return value_types

    @staticmethod
    def _bind_self_type(type_name: str, cls_fqn: str) -> str:
        return cls_fqn if type_name == SELF_TYPE_SENTINEL else type_name

    def _lookup_local_class_member_val(self, cls_fqn: str, attr: str) -> str:
        """The value read from a field, descriptor, property or decorated callable."""
        if attr in self._class_method_declarations.get(cls_fqn, {}):
            value = self._local_method_value_types(cls_fqn, attr)[0]
        else:
            value = self._class_member_types.get(cls_fqn, {}).get(attr, ("", ""))[0]
        value = self._bind_self_type(value, cls_fqn)
        bound = self._lookup_local_class_member_call_val(value, "__get__")
        return bound or value

    def _lookup_local_class_member_elem(self, cls_fqn: str, attr: str) -> str:
        if attr in self._class_method_declarations.get(cls_fqn, {}):
            value = self._local_method_value_types(cls_fqn, attr)[1]
        else:
            value = self._class_member_types.get(cls_fqn, {}).get(attr, ("", ""))[1]
        return self._bind_self_type(value, cls_fqn)

    def _lookup_local_class_member_call_val(self, cls_fqn: str, attr: str) -> str:
        """Only an invocation consumes the method's return annotation."""
        value = self._class_member_types.get(cls_fqn, {}).get(attr, ("", ""))[0]
        return self._bind_self_type(value, cls_fqn)

    def _lookup_local_class_member_call_elem(self, cls_fqn: str, attr: str) -> str:
        value = self._class_member_types.get(cls_fqn, {}).get(attr, ("", ""))[1]
        return self._bind_self_type(value, cls_fqn)

    def _resolve_head(self, name: str) -> str:
        if name in self._local_imports:
            return self._local_imports[name]
        if any(name in frame for frame in self._local_bound_stack):
            return ""
        snapshot = (
            self._module_bindings.final_snapshot
            if self._local_bound_stack else self._module_snapshot
        )
        binding = snapshot.binding_for(name)
        if binding is not None:
            return binding.qualified_name
        if name in self._local_top_level:
            return f"{self._module_name}.{name}"
        return ""

    def _resolve_type_symbol(self, dotted: str) -> str:
        if not dotted:
            return ""
        tail = dotted.rsplit(".", 1)[-1]
        if tail in _NON_CLASS_TYPE_NAMES:
            return ""
        head, sep, rest = dotted.partition(".")
        if head in self._local_imports:
            bound = self._local_imports[head]
            return f"{bound}.{rest}" if sep else bound
        if head in self._top_bindings:
            bound = self._top_bindings[head]
            return f"{bound}.{rest}" if sep else bound
        if head in self._local_top_level:
            return f"{self._module_name}.{dotted}"
        return dotted if _looks_like_class_identifier(tail) else ""

    def _raw_type_from_string_annotation(self, text: str) -> str:
        stripped = text.strip()
        if not stripped or len(stripped) > 160:
            return ""
        try:
            parsed = ast.parse(stripped, mode="eval")
        except SyntaxError:
            return ""
        return self._raw_type_from_annotation(parsed.body)

    def _type_from_string_annotation(self, text: str) -> str:
        return self._bind_self_type(
            self._raw_type_from_string_annotation(text),
            self._current_class_fqn(),
        )

    def _elem_type_from_string_annotation(self, text: str) -> str:
        stripped = text.strip()
        if not stripped or len(stripped) > 160:
            return ""
        try:
            parsed = ast.parse(stripped, mode="eval")
        except SyntaxError:
            return ""
        return self._elem_type_from_annotation(parsed.body)

    def _raw_type_from_annotation(self, ann: ast.expr) -> str:
        probe = _AnnotationTypeProbe(self)
        probe.visit(ann)
        return probe.result

    def _type_from_annotation(self, ann: ast.expr) -> str:
        return self._bind_self_type(
            self._raw_type_from_annotation(ann),
            self._current_class_fqn(),
        )

    def _elem_type_from_annotation(self, ann: ast.expr) -> str:
        probe = _AnnotationElemTypeProbe(self)
        probe.visit(ann)
        return probe.result

    def _push_type_frame(
        self,
        var_types: dict[str, str] | None = None,
        elem_types: dict[str, str] | None = None,
        var_chains: dict[str, str] | None = None,
    ) -> None:
        self._var_type_stack.append(dict(var_types) if var_types else {})
        self._var_elem_type_stack.append(dict(elem_types) if elem_types else {})
        self._var_chain_stack.append(dict(var_chains) if var_chains else {})

    def _pop_type_frame(self) -> None:
        self._var_type_stack.pop()
        self._var_elem_type_stack.pop()
        self._var_chain_stack.pop()

    def _binding_frame(self, name: str) -> int:
        """The innermost frame binding `name` to a type or a chain: a local rebinding hides
        the enclosing frame's type even when the index resolves its chain only later."""

        for position in range(len(self._var_type_stack) - 1, -1, -1):
            if name in self._var_type_stack[position] or name in self._var_chain_stack[position]:
                return position
        return -1

    def _lookup_var_type(self, name: str) -> str:
        position = self._binding_frame(name)
        return self._var_type_stack[position].get(name, "") if position >= 0 else ""

    def _lookup_var_elem_type(self, name: str) -> str:
        position = self._binding_frame(name)
        if position >= 0:
            return self._var_elem_type_stack[position].get(name, "")
        for frame in reversed(self._var_elem_type_stack):
            found = frame.get(name)
            if found:
                return found
        return ""

    def _lookup_var_chain(self, name: str) -> str:
        position = self._binding_frame(name)
        return self._var_chain_stack[position].get(name, "") if position >= 0 else ""

    def _bind_var_type(
        self,
        name: str,
        resolved_type: str,
        elem_type: str = "",
        expr_chain: str = "",
    ) -> None:
        """A binding replaces what the name held: `result = subprocess.run(...)` after
        `result = BenchmarkResult(...)` leaves `result` untyped, not still a `BenchmarkResult`.
        Recording `""` in the innermost frame also shadows any enclosing frame's binding."""

        self._local_imports.pop(name, None)
        self._var_type_stack[-1][name] = resolved_type
        for frame, value in (
            (self._var_chain_stack[-1], "" if resolved_type else expr_chain),
            (self._var_elem_type_stack[-1], elem_type),
        ):
            frame.pop(name, None)
            if value:
                frame[name] = value

    def _infer_expr_type(self, expr: ast.expr) -> str:
        probe = _ExprTypeProbe(self)
        probe.visit(expr)
        return probe.result

    def _raw_elem_type(self, container: ast.expr) -> str:
        """The recorded element type, a mapping's still marked as its value type."""
        probe = _IterElemTypeProbe(self)
        probe.visit(container)
        return probe.result

    def _family_element_type(self, family: str, call: ast.Call) -> str:
        """What iterating a family listing yields. `F.members_with(Cap, ...)` yields only members
        that are also `Cap`, so the capability types them: every element is one, and reads of the
        capability's members are what such a loop is for. A family member that lacks the
        capability is never an element (pm-trainer-b-chat, #nra 31222:
        `Stage0bParamGroup.members_with(PretrainedParamGroup)` was typed `Stage0bParamGroup`, so a
        member deleted from a non-pretrained group stranded the loop's read)."""

        capabilities = (self._infer_expr_type(arg) for arg in call.args)
        return next((capability for capability in capabilities if capability), family)

    def _infer_iter_elem_type(self, iter_expr: ast.expr) -> str:
        """What iterating `iter_expr` yields: a mapping yields its keys, which carry no type."""
        return iterated_type(self._raw_elem_type(iter_expr))

    def _infer_expr_chain(self, expr: ast.expr) -> str:
        probe = _ExprChainProbe(self)
        probe.visit(expr)
        return probe.chain

    def _receiver_type_and_chain(self, expr: ast.expr) -> tuple[str, str]:
        local_type = self._infer_expr_type(expr)
        if local_type:
            return local_type, ""
        return "", self._infer_expr_chain(expr)

    def _infer_iter_elem_type_or_chain(self, iter_expr: ast.expr) -> tuple[str, str]:
        elem_type = self._infer_iter_elem_type(iter_expr)
        if elem_type:
            return elem_type, ""
        chain = self._infer_expr_chain(iter_expr)
        if not chain:
            return "", ""
        if chain.startswith("@E:"):
            return chain[3:], ""
        return "", f"{chain}|*"

    def _hint_lambda_arg(self, maybe_lambda: ast.expr, iter_expr: ast.expr) -> None:
        probe = _LambdaNodeProbe()
        probe.visit(maybe_lambda)
        if not probe.lambdas:
            return
        elem_type, elem_chain = self._infer_iter_elem_type_or_chain(iter_expr)
        if elem_type or elem_chain:
            self._lambda_arg_hints[id(probe.lambdas[0])] = (elem_type, elem_chain)

    def _hint_key_lambda(
        self,
        iter_expr: ast.expr,
        keywords: Sequence[ast.keyword],
    ) -> None:
        for kw in keywords:
            if kw.arg == "key":
                self._hint_lambda_arg(kw.value, iter_expr)

    def _extract_roster_key(self, node: ast.expr) -> tuple[str, ...]:
        probe = _RosterKeyProbe(self)
        probe.visit(node)
        return tuple(probe.keys)

    def _record_roster(
        self,
        node: ast.AST,
        *,
        lineno: int,
        container_kind: str,
        key_nodes: Sequence[ast.expr | None],
    ) -> None:
        if id(node) in self._covered_roster_ids:
            return
        if len(key_nodes) < 2 or len(key_nodes) > _MAX_ROSTER_LITERAL_ITEMS:
            return
        keys: list[str] = []
        seen: set[str] = set()
        for item in key_nodes:
            if not item:
                return
            extracted = self._extract_roster_key(item)
            if not extracted:
                if container_kind != "dict":
                    return
                continue
            key_val = extracted[0]
            if key_val not in seen:
                seen.add(key_val)
                keys.append(key_val)
        if len(keys) >= 2:
            self._covered_roster_ids.add(id(node))
            self.rosters.append((lineno, self._scope(), container_kind, tuple(keys)))

    def _mark_covered_dotted(self, node: ast.expr) -> None:
        for descendant in ast.walk(node):
            self._covered_ref_node_ids.add(id(descendant))

    def _add_ref(self, target: str, *, line: int, role: str, expr: str) -> None:
        self.references.append((target, line, self._scope(), role, expr))

    def _add_field(
        self,
        field_name: str,
        *,
        line: int,
        mode: str,
        owner_hint: str,
        receiver_type: str = "",
        receiver_chain: str = "",
    ) -> None:
        self.field_accesses.append(
            (
                field_name,
                line,
                self._scope(),
                mode,
                owner_hint,
                self._loop_depth,
                receiver_type,
                receiver_chain,
            )
        )

    def _add_call(
        self,
        callee_leaf: str,
        callee_dotted: str,
        *,
        line: int,
        expr: str,
    ) -> None:
        self.call_sites.append(
            (callee_leaf, callee_dotted, line, self._scope(), self._loop_depth, expr)
        )

    def _bind_loop_target(self, target: ast.expr, iter_expr: ast.expr) -> None:
        bound: set[str] = set()
        _collect_bound_targets(target, bound)
        for name in bound:
            self._bind_var_type(name, "")
        elem_type, elem_chain = self._infer_iter_elem_type_or_chain(iter_expr)
        if not elem_type and not elem_chain:
            return
        ident = _bare_name_id(target)
        if ident:
            self._bind_var_type(ident, elem_type, "", elem_chain)
            return
        if _is_enumerate_call(iter_expr) or _is_items_call(iter_expr):
            seq = _SequenceEltsProbe()
            seq.visit(target)
            if len(seq.elts) == 2:
                val_ident = _bare_name_id(seq.elts[1])
                if val_ident:
                    self._bind_var_type(val_ident, elem_type, "", elem_chain)

    def _visit_comprehension(
        self,
        generators: Sequence[ast.comprehension],
        value_nodes: Sequence[ast.expr],
    ) -> None:
        pushed = 0
        for gen in generators:
            self.visit(gen.iter)
            self._loop_depth += 1
            comp_bound: set[str] = set()
            _collect_bound_targets(gen.target, comp_bound)
            self._local_bound_stack.append(frozenset(comp_bound))
            self._push_type_frame()
            self._bind_loop_target(gen.target, gen.iter)
            pushed += 1
            self.visit(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        for value_node in value_nodes:
            self.visit(value_node)
        for _ in range(pushed):
            self._local_bound_stack.pop()
            self._pop_type_frame()
        self._loop_depth -= len(generators)

    def _loop_nodes(self, node: ast.For | ast.AsyncFor) -> Iterable[ast.AST]:
        yield node.iter
        self._loop_depth += 1
        self._push_type_frame()
        self._bind_loop_target(node.target, node.iter)
        yield node.target
        self._mark_leading_docstring(node.body)
        yield from node.body
        self._pop_type_frame()
        yield from node.orelse
        self._loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        self.visit(node.test)
        self._mark_leading_docstring(node.body)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self._loop_depth -= 1

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        narrow_probe = _IsinstanceNarrowProbe(self)
        narrow_probe.visit(node.test)
        if narrow_probe.var_name:
            self._push_type_frame(
                var_types={narrow_probe.var_name: narrow_probe.narrow_type}
            )
            for stmt in node.body:
                self.visit(stmt)
            self._pop_type_frame()
        else:
            for stmt in node.body:
                self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    def _visit_with(self, node: ast.With | ast.AsyncWith, enter_method: str) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is None:
                continue
            # The target receives the entry method's result, not the manager.
            # Use the same local/remote return inference as an explicit call.
            entry_call = ast.Call(
                func=ast.Attribute(
                    value=item.context_expr, attr=enter_method, ctx=ast.Load()
                ),
                args=[],
                keywords=[],
            )
            inferred_type, inferred_chain = self._receiver_type_and_chain(entry_call)
            bound: set[str] = set()
            _collect_bound_targets(item.optional_vars, bound)
            for name in bound:
                self._bind_var_type(name, "")
            _bind_target_var_or_self_field(
                self,
                item.optional_vars,
                inferred_type,
                expr_chain=inferred_chain,
            )
            self.visit(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)

    def visit_With(self, node: ast.With) -> None:
        self._visit_with(node, "__enter__")

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_with(node, "__aenter__")

    def _record_class_writes(
        self, targets: Sequence[ast.expr], *, line: int
    ) -> None:
        """Project writes owned by the active class's lexical namespace."""
        scope = self._scope()
        bindings = self._class_scope_bindings.get(scope)
        if bindings is None:
            return
        for field_name in sorted(
            LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(targets) & bindings.local_names
        ):
            self._add_field(
                field_name,
                line=line,
                mode=WriteAccess.label,
                owner_hint=self._class_stack[-1],
                receiver_type=scope,
            )

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.generic_visit(node)
        self._record_class_writes((node.target,), line=node.lineno)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        inferred_type, inferred_chain = self._receiver_type_and_chain(node.value)
        inferred_elem = self._infer_iter_elem_type(node.value)
        for target in node.targets:
            _bind_target_var_or_self_field(
                self,
                target,
                inferred_type,
                inferred_elem,
                inferred_chain,
            )
            if not self._scope_stack and (inferred_type or inferred_elem):
                ident = _bare_name_id(target)
                if ident and ident not in self.module_func_types:
                    self.module_func_types[ident] = (inferred_type, inferred_elem)
            self.visit(target)
        self._record_class_writes(node.targets, line=node.lineno)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ann_type = self._type_from_annotation(node.annotation)
        elem_type = self._elem_type_from_annotation(node.annotation)
        inferred_chain = ""
        for val_expr in optional_values(node):
            self.visit(val_expr)
            if not ann_type:
                ann_type, inferred_chain = self._receiver_type_and_chain(val_expr)
            if not elem_type:
                elem_type = self._infer_iter_elem_type(val_expr)
        _bind_target_var_or_self_field(
            self,
            node.target,
            ann_type,
            elem_type,
            inferred_chain,
        )
        self.visit(node.annotation)
        self.visit(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        inferred_type, inferred_chain = self._receiver_type_and_chain(node.value)
        if inferred_type or inferred_chain:
            self._bind_var_type(node.target.id, inferred_type, "", inferred_chain)
        self.visit(node.target)

    def visit_Dict(self, node: ast.Dict) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="dict", key_nodes=node.keys
        )
        self.generic_visit(node)

    def visit_Set(self, node: ast.Set) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="set", key_nodes=node.elts
        )
        self.generic_visit(node)

    def _compact_argv_preview(self, text: str) -> str:
        collapsed = " ".join(text.split())
        if len(collapsed) <= 116:
            return collapsed
        return f"{collapsed[:113]}..."

    @staticmethod
    def _argv_sequence_qualifies(
        *,
        elt_count: int,
        flag_count: int,
        has_refs: bool,
        has_runner: bool,
    ) -> bool:
        if flag_count >= 2:
            return True
        if has_runner and has_refs:
            return True
        if flag_count == 0:
            return False
        if elt_count >= 3:
            return True
        return has_refs or has_runner

    @staticmethod
    def _fstring_cmd_qualifies(
        *,
        flag_count: int,
        has_refs: bool,
        has_scripts: bool,
        has_runner: bool,
        has_part_refs: bool,
    ) -> bool:
        if flag_count >= 2:
            return True
        if flag_count > 0 and (has_refs or has_runner):
            return True
        return has_scripts and (has_runner or has_part_refs)

    @staticmethod
    def _is_cli_module_token(raw: str) -> bool:
        return bool(raw) and not raw.startswith("-")

    def _should_skip_str_cmd(self, node: ast.Constant) -> bool:
        if self._argparse_decl_depth > 0 or self._joined_str_depth > 0:
            return True
        return id(node) in self._docstring_const_ids

    def _record_argv_sequence(
        self,
        node: ast.Tuple | ast.List,
        *,
        kind: str,
    ) -> None:
        if self._argparse_decl_depth > 0 or id(node) in self._covered_argv_ids:
            return
        if len(node.elts) < 2 or len(node.elts) > 64:
            return
        flags: list[str] = []
        refs: list[str] = []
        preview_tokens: list[str] = []
        has_runner = False
        prev_was_dash_m = False
        for idx, elt in enumerate(node.elts):
            const_strs = _constant_str_values(elt)
            if const_strs:
                raw = const_strs[0]
                preview_tokens.append(raw)
                flags.extend(extract_cli_flags(raw))
                refs.extend(extract_cli_scripts(raw))
                if prev_was_dash_m and self._is_cli_module_token(raw):
                    refs.append(f"-m {raw}")
                prev_was_dash_m = raw == "-m"
                if idx == 0:
                    base = raw.rsplit("/", 1)[-1]
                    if base in _CLI_RUNNER_TOKENS or has_cli_runner_token(raw):
                        has_runner = True
                continue
            prev_was_dash_m = False
            label = _compact_expr_label(elt, max_len=32)
            preview_tokens.append("{" + label + "}")
            if idx == 0 and label in ("sys.executable", "executable"):
                has_runner = True
            for key in self._extract_roster_key(elt):
                if key.startswith("@member:"):
                    refs.append(key)
        unique_flags = tuple(sorted(set(flags)))
        unique_refs = tuple(dict.fromkeys(refs))
        if not self._argv_sequence_qualifies(
            elt_count=len(node.elts),
            flag_count=len(unique_flags),
            has_refs=bool(unique_refs),
            has_runner=has_runner,
        ):
            return
        self._covered_argv_ids.add(id(node))
        self.argv_builders.append(
            (
                node.lineno,
                self._scope(),
                kind,
                unique_flags,
                unique_refs,
                self._compact_argv_preview(" ".join(preview_tokens)),
            )
        )

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        if self._argparse_decl_depth == 0 and self._joined_str_depth == 0:
            part_probe = _FormattedPartProbe(self)
            for part in node.values:
                part_probe.visit(part)
            literal_text = " ".join(part_probe.literal_parts)
            flags = extract_cli_flags(literal_text)
            scripts = extract_cli_scripts(literal_text)
            refs = tuple(dict.fromkeys((*scripts, *part_probe.refs)))
            runner = has_cli_runner_token(literal_text)
            if self._fstring_cmd_qualifies(
                flag_count=len(flags),
                has_refs=bool(refs),
                has_scripts=bool(scripts),
                has_runner=runner,
                has_part_refs=bool(part_probe.refs),
            ):
                self.argv_builders.append(
                    (
                        node.lineno,
                        self._scope(),
                        "fstring_cmd",
                        flags,
                        refs,
                        self._compact_argv_preview("".join(part_probe.preview_parts)),
                    )
                )
        self._joined_str_depth += 1
        self.generic_visit(node)
        self._joined_str_depth -= 1

    def visit_Constant(self, node: ast.Constant) -> None:
        if self._should_skip_str_cmd(node):
            return
        for raw in _constant_str_values(node):
            if len(raw) < 12 or len(raw) > 2000:
                continue
            flags = extract_cli_flags(raw)
            if len(flags) < 2:
                continue
            scripts = extract_cli_scripts(raw)
            if not scripts and not has_cli_runner_token(raw):
                continue
            self.argv_builders.append(
                (
                    node.lineno,
                    self._scope(),
                    "str_cmd",
                    flags,
                    scripts,
                    self._compact_argv_preview(raw),
                )
            )

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="tuple", key_nodes=node.elts
        )
        self._record_argv_sequence(node, kind="tuple_argv")
        self.generic_visit(node)

    def visit_List(self, node: ast.List) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="list", key_nodes=node.elts
        )
        self._record_argv_sequence(node, kind="list_argv")
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        if self._scope_stack:
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                self._local_imports[local] = (
                    alias.name if alias.asname else alias.name.split(".", 1)[0]
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._scope_stack:
            for mod in import_modules(node):
                for alias in node.names:
                    if "*" in alias.name:
                        continue
                    local = alias.asname or alias.name
                    self._local_imports[local] = f"{mod}.{alias.name}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            dotted = _dotted_name(base)
            if dotted:
                head, sep, rest = dotted.partition(".")
                resolved = self._resolve_head(head)
                if resolved:
                    target = f"{resolved}.{rest}" if sep else resolved
                    self._add_ref(target, line=base.lineno, role="base", expr=dotted)
                    self._mark_covered_dotted(base)
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        saved_depth = self._loop_depth
        saved_local_imports = dict(self._local_imports)
        self._loop_depth = 0
        self._scope_stack.append(node.name)
        self._class_stack.append(node.name)
        self._receiver_stack.append("")
        self._class_receiver_stack.append("")
        cur_cls_fqn = self._current_class_fqn()
        self._class_scope_bindings[self._scope()] = ScopeBindingProjection.from_nodes(
            node.body, node=node
        )
        member_types = self._class_member_types.setdefault(cur_cls_fqn, {})
        precollect = _ClassBodyPrecollectProbe(self, member_types)
        for stmt in node.body:
            precollect.visit(stmt)
        self._mark_leading_docstring(node.body)
        body_probe = _ClassBodyVisitProbe(self, node.name, cur_cls_fqn)
        for stmt in node.body:
            body_probe.visit(stmt)
        del self._class_scope_bindings[self._scope()]
        self._class_receiver_stack.pop()
        self._receiver_stack.pop()
        self._class_stack.pop()
        self._scope_stack.pop()
        self._local_imports = saved_local_imports
        self._loop_depth = saved_depth

    def _in_class_body(self) -> bool:
        """Whether the function about to be visited is defined directly in a class body."""
        return bool(self._class_stack) and self._scope_stack[-1:] == self._class_stack[-1:]

    def _is_receiver(self, name: str) -> bool:
        """Whether `name` is the receiver of the method being visited."""
        return bool(self._receiver_stack) and self._receiver_stack[-1] == name

    def _record_class_relative_call(self, node: ast.Call) -> None:
        """A classmethod calling its own class receiver (`cls(...)`), or `super().m(...)`."""

        enclosing = self._current_class_fqn()
        if not enclosing:
            return
        callee = ExpressionReference.decoded(node.func).identifier or ""
        if callee and self._class_receiver_stack[-1:] == [callee]:
            self.receiver_constructions.append((self._scope(), node.lineno, enclosing))
        super_member = _SuperMemberProbe.of(node.func)
        if super_member:
            self.super_calls.append((self._scope(), node.lineno, enclosing, super_member))

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        if self._local_bound_stack:
            self.nested_functions.append(
                _NestedFunctionDeclaration(tuple(self._scope_stack), node)
            )
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        param_types: dict[str, str] = {}
        param_elem_types: dict[str, str] = {}
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            for annotation in declared_annotations(arg):
                self.visit(annotation)
                t_name = self._type_from_annotation(annotation)
                if t_name:
                    param_types[arg.arg] = t_name
                e_name = self._elem_type_from_annotation(annotation)
                if e_name:
                    param_elem_types[arg.arg] = e_name
        if node.args.vararg is not None:
            for annotation in declared_annotations(node.args.vararg):
                self.visit(annotation)
                t_name = self._type_from_annotation(annotation)
                if t_name:
                    param_elem_types[node.args.vararg.arg] = t_name
        if node.args.kwarg is not None:
            for annotation in declared_annotations(node.args.kwarg):
                self.visit(annotation)
                t_name = self._type_from_annotation(annotation)
                if t_name:
                    param_elem_types[node.args.kwarg.arg] = (
                        f"{_MAPPING_VALUE_MARK}{t_name}"
                    )
        for annotation in declared_annotations(node):
            self.visit(annotation)
            ret_type = self._type_from_annotation(annotation)
            ret_elem = self._elem_type_from_annotation(annotation)
            if ret_type or ret_elem:
                self._local_return_types[node.name] = (ret_type, ret_elem)
        param_chains = self._record_untyped_params(node)
        self._record_keyword_signature(node)
        saved_depth = self._loop_depth
        saved_local_imports = dict(self._local_imports)
        local_names = ScopeBindingProjection.from_nodes(
            node.body,
            LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node),
            node=node,
        ).local_names
        self._loop_depth = 0
        positional = (*node.args.posonlyargs, *node.args.args)
        bound = self._in_class_body() and (
            node.name == "__new__" or "staticmethod" not in _decorator_tails(node)
        )
        self._receiver_stack.append(positional[0].arg if bound and positional else "")
        self._class_receiver_stack.append(
            positional[0].arg
            if bound
            and positional
            and (node.name == "__new__" or "classmethod" in _decorator_tails(node))
            else ""
        )
        self._scope_stack.append(node.name)
        doc = first_docstring_line(node)
        if doc:
            self.docstrings.append((self._scope(), doc))
        self._local_bound_stack.append(local_names)
        self._push_type_frame(
            var_types=param_types, elem_types=param_elem_types, var_chains=param_chains
        )
        self._mark_leading_docstring(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._record_constructions(node.body)
        self._pop_type_frame()
        self._local_bound_stack.pop()
        self._scope_stack.pop()
        self._receiver_stack.pop()
        self._class_receiver_stack.pop()
        self._local_imports = saved_local_imports
        self._loop_depth = saved_depth

    def _record_constructions(self, body: Sequence[ast.stmt]) -> None:
        """Each `x = Cls(...)` / `self.x = Cls(...)` in this function's statement lists (not
        nested functions or classes), with the method called on `x` at its first use in the
        statements after it, or "" when its first use is anything but a method call."""

        for block in _statement_blocks(body):
            for position, stmt in enumerate(block):
                assigned = _ConstructionAssignProbe.of(stmt)
                if assigned is None:
                    continue
                target, call = assigned
                constructed = self._infer_expr_type(call)
                if not constructed or constructed.rsplit(".", 1)[-1] != _name_or_attr_tail(
                    call.func
                ):
                    continue
                self._first_uses.include_target(target)
                self._construction_uses.append(
                    _ConstructionUse(constructed, self._scope(), block, position, target)
                )

    def _record_untyped_params(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> dict[str, str]:
        """Bind each unannotated parameter to an `@P:` chain the index resolves from the
        arguments every call site passes, and record the signature those calls bind against."""

        func_fqn = f"{self._scope()}.{node.name}"
        positional = tuple(arg.arg for arg in (*node.args.posonlyargs, *node.args.args))
        chains = {
            arg.arg: f"@P:{func_fqn}#{arg.arg}"
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            if not tuple(declared_annotations(arg)) and not _is_receiver_param_name(arg.arg)
        }
        if chains:
            decorators = _decorator_tails(node)
            in_class = self._in_class_body()
            via_instance = int(in_class and "staticmethod" not in decorators)
            via_class = int(in_class and "classmethod" in decorators)
            self.param_signatures.append(
                (func_fqn, positional, via_instance, via_class, tuple(chains))
            )
        return chains

    def _record_keyword_signature(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        decorators = {_name_or_attr_tail(decorator) for decorator in node.decorator_list}
        if decorators <= _SIGNATURE_KEEPING_DECORATORS:
            in_class = bool(self._class_stack) and self._scope_stack[-1:] == self._class_stack[-1:]
            implicit = int(in_class and "staticmethod" not in decorators)
            explicit = (*node.args.posonlyargs, *node.args.args)[implicit:]
            leading = explicit[0] if explicit else None
            answered_from, fallback = (
                _answered_from(node.body, leading.arg) if leading and implicit else ("", "")
            )
            self.signatures.append(
                (
                    f"{self._scope()}.{node.name}",
                    tuple(arg.arg for arg in (*node.args.args, *node.args.kwonlyargs)),
                    bool(node.args.kwarg),
                    leading.arg if leading else "",
                    ast.unparse(leading.annotation) if leading and leading.annotation else "",
                    answered_from,
                    fallback,
                )
            )

    def _record_call_args(self, node: ast.Call) -> None:
        owner_key, member, is_class_receiver = self._callee_key_with_receiver(node.func)
        if not owner_key:
            return
        keywords = tuple(keyword.arg for keyword in node.keywords if keyword.arg)
        positional = _leading_positional_args(node)
        if owner_key.startswith("@F:") and not member:
            has_unpacking = len(positional) != len(node.args) or len(keywords) != len(
                node.keywords
            )
            self.class_calls.append(
                (
                    owner_key,
                    keywords,
                    len(positional),
                    has_unpacking,
                    is_class_receiver,
                    node.lineno,
                    self._scope(),
                )
            )
        if keywords or positional:
            self.call_shapes.append(
                (
                    owner_key,
                    member,
                    keywords,
                    node.lineno,
                    self._scope(),
                    ast.unparse(positional[0]) if positional else "",
                )
            )
        slots = [
            (str(position), arg) for position, arg in enumerate(_leading_positional_args(node))
        ] + [(f"kw={keyword.arg}", keyword.value) for keyword in node.keywords if keyword.arg]
        call_id = self._next_call_id
        self._next_call_id += 1
        for slot, arg in slots:
            arg_type, arg_chain = self._receiver_type_and_chain(arg)
            arg_key = f"@T:{arg_type}" if arg_type else arg_chain
            if arg_key:
                self.call_args.append((owner_key, member, slot, arg_key, call_id))

    def _callee_key_with_receiver(self, func: ast.expr) -> tuple[str, str, bool]:
        """`super().name(...)` keys `@S:` with the enclosing class: it reaches the next class in
        that class's MRO, never the class's own method."""

        probe = _CalleeKeyProbe(self)
        probe.visit(func)
        if probe.member and ast.unparse(func).startswith("super()."):
            enclosing = self._current_class_fqn()
            return (f"@S:{enclosing}", probe.member, False) if enclosing else ("", "", False)
        return probe.owner_key, probe.member, probe.is_class_receiver

    def _class_named(self, name: str) -> str:
        """The class a bare name refers to, or empty for anything else."""
        if name in self._local_class_names or _looks_like_class_identifier(name):
            return self._resolve_head(name)
        return ""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        hint = self._lambda_arg_hints.pop(id(node), ("", ""))
        lambda_params = LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node)
        var_types: dict[str, str] = {param: "" for param in lambda_params}
        var_chains: dict[str, str] = {}
        pos_args = (*node.args.posonlyargs, *node.args.args)
        if pos_args and (hint[0] or hint[1]):
            first_arg = pos_args[0].arg
            if hint[0]:
                var_types[first_arg] = hint[0]
            elif hint[1]:
                var_chains[first_arg] = hint[1]
        self._local_bound_stack.append(lambda_params)
        self._push_type_frame(var_types=var_types, var_chains=var_chains)
        self.visit(node.body)
        self._pop_type_frame()
        self._local_bound_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        _CallFuncDispatchProbe(self, node).visit(node.func)
        self._record_call_args(node)
        self._record_class_relative_call(node)
        callee = _name_or_attr_tail(node.func)
        is_argparse_decl = callee in _ARGPARSE_DECL_CALL_NAMES
        if callee == "add_argument":
            self.namespace_dests.append(argparse_dest(node))
        if is_argparse_decl:
            self._argparse_decl_depth += 1
        self.generic_visit(node)
        if is_argparse_decl:
            self._argparse_decl_depth -= 1

    def _record_type_test(self, arg: ast.expr, line: int) -> None:
        _TypeTestArgProbe(self, line).visit(arg)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        ctx_probe = _CtxModeProbe()
        ctx_probe.visit(node.ctx)
        mode = (WriteAccess if ctx_probe.is_write else ReadAccess).label
        owner_hint = _compact_expr_label(node.value)
        receiver_type, receiver_chain = self._receiver_type_and_chain(node.value)
        self._add_field(
            node.attr,
            line=node.lineno,
            mode=mode,
            owner_hint=owner_hint,
            receiver_type=receiver_type,
            receiver_chain=receiver_chain,
        )
        if id(node) not in self._covered_ref_node_ids:
            owner_probe = _DottedOwnerProbe()
            owner_probe.visit(node.value)
            if owner_probe.is_dotted_owner:
                dotted_owner = _dotted_name(node.value)
                if dotted_owner:
                    head, sep, rest = dotted_owner.partition(".")
                    resolved = self._resolve_head(head)
                    if resolved and not _is_receiver_param_name(head):
                        target = (
                            f"{resolved}.{rest}.{node.attr}"
                            if sep
                            else f"{resolved}.{node.attr}"
                        )
                        self._add_ref(
                            target,
                            line=node.lineno,
                            role="reference",
                            expr=f"{dotted_owner}.{node.attr}",
                        )
                        self._mark_covered_dotted(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if id(node) in self._covered_ref_node_ids:
            return
        ctx_probe = _CtxModeProbe()
        ctx_probe.visit(node.ctx)
        if ctx_probe.is_load:
            if _is_receiver_param_name(node.id):
                return
            resolved = self._resolve_head(node.id)
            if resolved:
                self._add_ref(
                    resolved,
                    line=node.lineno,
                    role="reference",
                    expr=node.id,
                )
