"""Runtime registration wiring and side-effect checks for module moves."""

from __future__ import annotations

from ..module_node_index import ModuleNodeIndex

import ast
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    CallNodeCollector,
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
    StatementValues,
)
from nominal_refactor_advisor.foreign_family import AttributeAccess, NameExpression
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_module_declarations import (
    ModuleSymbolTable,
    SourceTopLevelSymbolMoveSelection,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declaration_dependencies import DeclarationDependencyProjection
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.package_walks import _TopLevelClassCollector
from nominal_refactor_advisor.refactors.answered_method import bound_constant_string
from nominal_refactor_advisor.refactors.module_move_redirects import (
    FilesReachingModule,
    _RunOnlyImports,
)
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME

_INERT_MOVE_DECORATORS = frozenset(
    (
        "builtins.staticmethod",
        "builtins.classmethod",
        "builtins.property",
        "abc.abstractmethod",
        "dataclasses.dataclass",
        "functools.cache",
        "functools.cached_property",
        "functools.lru_cache",
        "functools.total_ordering",
        "contextlib.contextmanager",
        "contextlib.asynccontextmanager",
        "typing.final",
        "typing.overload",
        "typing.override",
        "typing.runtime_checkable",
        "typing_extensions.final",
        "typing_extensions.overload",
        "typing_extensions.override",
        "typing_extensions.runtime_checkable",
        "numba.njit",
        "numba.jit",
        "numba.vectorize",
        "numba.guvectorize",
        "numba.stencil",
        "numba.cfunc",
        "numba.core.decorators.njit",
        "numba.core.decorators.jit",
    )
)


_INERT_JIT_DECORATOR_NAMES = frozenset(
    (
        "njit",
        "jit",
        "vectorize",
        "guvectorize",
        "stencil",
        "cfunc",
    )
)


_INERT_MOVE_DECORATOR_SHORT_NAMES = frozenset(
    name.rpartition(".")[2] for name in _INERT_MOVE_DECORATORS
)


_REGISTERING_METACLASS_OR_BASE_NAMES = frozenset(("AutoRegisterMeta", DeclaredFamily.__name__))


_REGISTERING_EXTERNAL_PACKAGE_PREFIXES = ("metaclass_registry.",)


_SELF_OWNED_METACLASS_NAMES = frozenset(("AutoRegisterMeta",))


_INERT_REGISTRATION_BASE_NAMES = frozenset(
    (
        "object",
        "ABC",
        "Generic",
        "Protocol",
        "Enum",
        "IntEnum",
        "StrEnum",
        "IntFlag",
        "Flag",
    )
)


class _EmptyDictOrNoneProbe(ShallowAstNodeProbe):
    """Whether an expression is a fresh empty dict (`{}`, `dict()`) or `None`."""

    is_self_owned: bool = False

    def visit_Dict(self, node: ast.Dict) -> None:
        self.is_self_owned = not node.keys

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_self_owned = node.value is None

    def visit_Call(self, node: ast.Call) -> None:
        self.is_self_owned = (
            ExpressionReference.decoded(node.func).qualified_name == "dict"
            and not node.args
            and not node.keywords
        )

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_self_owned


class _EmptySequenceOrNoneProbe(ShallowAstNodeProbe):
    """Whether an expression is `None` or an empty sequence (`[]`, `()`, `list()`, `tuple()`)."""

    is_empty: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_empty = node.value is None

    def visit_List(self, node: ast.List) -> None:
        self.is_empty = not node.elts

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.is_empty = not node.elts

    def visit_Call(self, node: ast.Call) -> None:
        self.is_empty = (
            ExpressionReference.decoded(node.func).qualified_name in {"list", "tuple"}
            and not node.args
            and not node.keywords
        )

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_empty


class _StarredExprProbe(ShallowAstNodeProbe):
    """Whether an argument expression is starred (`*args`)."""

    is_starred: bool = False

    def visit_Starred(self, node: ast.Starred) -> None:
        self.is_starred = True

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_starred


class _SelfOwnedRegistryConfigProbe(ShallowAstNodeProbe):
    """Whether a `RegistryConfig(...)` expression allocates only a class-owned registry."""

    is_self_owned: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_self_owned = node.value is None

    def visit_Call(self, node: ast.Call) -> None:
        if ExpressionReference.decoded(node.func).terminal_name != "RegistryConfig":
            return
        if any(_StarredExprProbe.matches(arg) for arg in node.args):
            return
        keywords = CallKeywords.of(node.keywords)
        if keywords.splats:
            return
        kw_map = {entry.name: entry.value for entry in keywords.named}
        dict_expr = kw_map.get("registry_dict")
        if dict_expr is None and node.args:
            dict_expr = node.args[0]
        if dict_expr is None or not _EmptyDictOrNoneProbe.matches(dict_expr):
            return
        sec_expr = kw_map.get("secondary_registries")
        if sec_expr is None and len(node.args) >= 5:
            sec_expr = node.args[4]
        if sec_expr is not None and not _EmptySequenceOrNoneProbe.matches(sec_expr):
            return
        self.is_self_owned = True

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_self_owned


class _SelfOwnedRegistryAttrRule(Family, ABC, root=True):
    """Class-attribute validation rule for self-owned per-root registries."""

    @classmethod
    @abstractmethod
    def allows_value(cls, node: ast.expr) -> bool:
        raise NotImplementedError

    @classmethod
    def for_attr(cls, name: str) -> type[_SelfOwnedRegistryAttrRule] | None:
        try:
            return cls.decode(name)
        except LookupError:
            return None

    @classmethod
    def attr_names(cls) -> frozenset[str]:
        return frozenset(member.family_name for member in cls.members())


class _RegistryAttrRule(_SelfOwnedRegistryAttrRule, name="__registry__"):
    @classmethod
    def allows_value(cls, node: ast.expr) -> bool:
        return _EmptyDictOrNoneProbe.matches(node)


class _SecondaryRegistriesAttrRule(
    _SelfOwnedRegistryAttrRule, name="__secondary_registries__"
):
    @classmethod
    def allows_value(cls, node: ast.expr) -> bool:
        return _EmptySequenceOrNoneProbe.matches(node)


class _RegistryConfigAttrRule(_SelfOwnedRegistryAttrRule, name="__registry_config__"):
    @classmethod
    def allows_value(cls, node: ast.expr) -> bool:
        return _SelfOwnedRegistryConfigProbe.matches(node)


class _ExternalRegistryAttrProbe(ShallowAstNodeProbe):
    """Inspect a class-body statement for bindings to external registry targets."""

    handled: bool = False
    declares_external: bool = False

    def _check_attr_value(self, attr_name: str, value: ast.expr) -> None:
        rule = _SelfOwnedRegistryAttrRule.for_attr(attr_name)
        if rule is not None and not rule.allows_value(value):
            self.declares_external = True

    def visit_Assign(self, node: ast.Assign) -> None:
        self.handled = True
        for target in node.targets:
            name = ExpressionReference.decoded(target).identifier
            if name is not None:
                self._check_attr_value(name, node.value)
            elif (
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((node,))
                & _SelfOwnedRegistryAttrRule.attr_names()
            ):
                self.declares_external = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.handled = True
        name = ExpressionReference.decoded(node.target).identifier
        if name is not None:
            for value in StatementValues.of((node,)).values:
                self._check_attr_value(name, value)
        elif (
            LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((node,))
            & _SelfOwnedRegistryAttrRule.attr_names()
        ):
            self.declares_external = True

    @classmethod
    def body_declares_external(cls, body: Iterable[ast.stmt]) -> bool:
        for stmt in body:
            probe = cls()
            probe.visit(stmt)
            if probe.declares_external:
                return True
            if not probe.handled and (
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt,))
                & _SelfOwnedRegistryAttrRule.attr_names()
            ):
                return True
        return False


def _decorator_is_inert_for_move(
    context: CodemodSelectorContext,
    source_module: ParsedModule,
    decorator: ast.expr,
) -> bool:
    callee = decorator.func if isinstance(decorator, ast.Call) else decorator
    witness = context.execution_snapshot().module_binding_proof.reference_or_builtin_witness_at(
        source_module, callee, line=decorator.lineno
    )
    if witness is not None:
        if witness.qualified_name in _INERT_MOVE_DECORATORS:
            return True
        short_name = witness.qualified_name.rpartition(".")[2]
        return short_name == "njit" or (
            short_name in _INERT_JIT_DECORATOR_NAMES
            and "numba" in witness.qualified_name.lower()
        )
    if isinstance(callee, ast.Name):
        return callee.id in _INERT_MOVE_DECORATOR_SHORT_NAMES
    if isinstance(callee, ast.Attribute):
        return callee.attr in _INERT_MOVE_DECORATOR_SHORT_NAMES
    return False


def _metaclass_short_name(class_node: ast.ClassDef) -> str | None:
    for kw in class_node.keywords:
        if kw.arg == "metaclass":
            return ast.unparse(kw.value).rpartition(".")[2]
    return None


def _class_declares_external_registry_target(class_node: ast.ClassDef) -> bool:
    meta_name = _metaclass_short_name(class_node)
    if meta_name is not None and meta_name not in _SELF_OWNED_METACLASS_NAMES:
        return True
    for kw in CallKeywords.of(class_node.keywords).named:
        if kw.name == "registry_config" and not _SelfOwnedRegistryConfigProbe.matches(
            kw.value
        ):
            return True
    return _ExternalRegistryAttrProbe.body_declares_external(class_node.body)


def _name_is_registering(name: str) -> bool:
    """A registering root named by its declaration: `AutoRegisterMeta`,
    `DeclaredFamily`."""

    return name.rpartition(".")[2] in _REGISTERING_METACLASS_OR_BASE_NAMES


def _qualified_name_is_registering(qualified_name: str) -> bool:
    """For a class NRA cannot read: its name, or a registering package's prefix."""

    if _name_is_registering(qualified_name):
        return True
    return qualified_name == "metaclass_registry" or any(
        qualified_name.startswith(prefix)
        for prefix in _REGISTERING_EXTERNAL_PACKAGE_PREFIXES
    )


def _base_reference_registers(
    context: CodemodSelectorContext,
    qualified_name: str,
    visited: frozenset[str],
) -> bool:
    """Whether the class a base names registers its subclasses: read from its own
    declaration when NRA has it, by name otherwise."""

    if _name_is_registering(qualified_name):
        return True
    verdicts = context.execution_snapshot().class_overlap_verdicts
    if verdicts.ancestor(qualified_name) is None:
        return _qualified_name_is_registering(qualified_name)
    return _symbol_declares_registration(context, qualified_name, visited=visited)


def _metaclass_reference_registers(
    context: CodemodSelectorContext,
    qualified_name: str,
    visited: frozenset[str],
) -> bool:
    """Whether a metaclass registers the classes it creates: an `__init__` or
    `__new__` anywhere in its readable MRO that writes outside the new class."""

    if _base_reference_registers(context, qualified_name, visited):
        return True
    verdicts = context.execution_snapshot().class_overlap_verdicts
    order, _ = _linearized_or_direct_bases(context, qualified_name)
    for symbol in order:
        indexed = verdicts.ancestor(symbol)
        if indexed is None:
            continue
        class_node = _class_node_for(context, indexed)
        if class_node is None or _InitSubclassEscapeProbe.escapes_from(
            class_node, frozenset(("__init__", "__new__"))
        ):
            return True
    return False


def _unwrap_generic_base(expr: ast.expr) -> ast.expr:
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    return expr


def _class_def_for_indexed(
    context: CodemodSelectorContext,
    anc_file_path: str,
    anc_qualname: str,
) -> tuple[ParsedModule, ast.ClassDef] | None:
    if anc_file_path not in context.sources_by_file_path:
        return None
    try:
        resolved = ResolvedClassTarget.from_rewrite_target(
            context,
            SourceRewriteTarget.for_symbol(anc_file_path, anc_qualname),
        )
    except (ValueError, NeedsInput):
        return None
    return context.parsed_module_for_source_path(anc_file_path), resolved.node


@sheddable_lru_cache(maxsize=128)
def _installed_module_node(file_path: str) -> ast.Module | None:
    """An installed declaration's module, parsed once; None when unreadable."""

    try:
        return ast.parse(Path(file_path).read_text(encoding="utf-8"), filename=file_path)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def _class_node_for(
    context: CodemodSelectorContext,
    indexed: CompactIndexedClass,
) -> ast.ClassDef | None:
    """The class statement of a scanned or installed declaration."""

    located = _class_def_for_indexed(context, indexed.file_path, indexed.qualname)
    if located is not None:
        return located[1]
    module = _installed_module_node(indexed.file_path)
    body: list[ast.stmt] = [] if module is None else module.body
    found: ast.ClassDef | None = None
    for part in indexed.qualname.split("."):
        matches = _NamedStatementProbe.of(body, class_names=frozenset((part,))).classes
        if not matches:
            return None
        found = matches[0]
        body = found.body
    return found


def _linearized_or_direct_bases(
    context: CodemodSelectorContext,
    symbol: str,
) -> tuple[tuple[str, ...], bool]:
    verdicts = context.execution_snapshot().class_overlap_verdicts
    class_index = verdicts.class_index
    if verdicts.ancestor(symbol) is None:
        return (), False
    try:
        return verdicts.linearized(symbol), True
    except (ValueError, NeedsInput):
        ordered: list[str] = []
        seen: set[str] = set()
        queue: list[str] = [symbol]
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            ordered.append(current)
            current_class = class_index.class_for(current)
            if current_class is not None:
                queue.extend(current_class.resolved_base_symbols)
        return tuple(ordered), False


_CLASS_LOCAL_BUILTIN_CALLS = frozenset(
    (
        "setattr", "getattr", "hasattr", "delattr", "isinstance", "issubclass",
        "type", "vars", "dir", "super", "len", "any", "all", "tuple", "list", "dict",
        "set", "frozenset", "sorted", "reversed", "iter", "next", "callable",
        "repr", "str", "id", "enumerate", "zip", "map", "filter", "_abc_init",
    )
)
_FRESH_CONTAINER_CONSTRUCTORS = frozenset(("dict", "list", "set"))
_FRESH_CONTAINERS = (
    ast.Dict, ast.List, ast.Set, ast.Tuple, ast.DictComp, ast.ListComp, ast.SetComp
)
_MUTATING_METHOD_NAMES = frozenset(
    (
        "append", "extend", "add", "update", "setdefault", "insert", "register",
        "pop", "popitem", "remove", "discard", "clear", "__setitem__",
    )
)


class _AttributeReceiverProbe(ShallowAstNodeProbe):
    """The receiver of `receiver.name`; no receiver for any other expression."""

    def __init__(self) -> None:
        self.receivers: tuple[ast.expr, ...] = ()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receivers = (node.value,)

    @classmethod
    def of(cls, node: ast.expr) -> tuple[ast.expr, ...]:
        probe = cls()
        probe.visit(node)
        return probe.receivers


class _CallArgumentsProbe(ShallowAstNodeProbe):
    """A call's argument expressions; the expression itself when it is no call."""

    def __init__(self, node: ast.expr) -> None:
        self.arguments: tuple[ast.expr, ...] = (node,)

    def visit_Call(self, node: ast.Call) -> None:
        self.arguments = (*node.args, *(keyword.value for keyword in node.keywords))

    @classmethod
    def of(cls, node: ast.expr) -> tuple[ast.expr, ...]:
        probe = cls(node)
        probe.visit(node)
        return probe.arguments


class _FreshValueProbe(ShallowAstNodeProbe):
    """Whether an expression builds an object nothing else holds yet: a container
    display or comprehension, or `super().__new__(...)`'s new class."""

    def __init__(self) -> None:
        self.fresh = False

    def _mark(self, node: ast.expr) -> None:
        del node
        self.fresh = True

    visit_Dict = visit_List = visit_Set = visit_Tuple = _mark
    visit_DictComp = visit_ListComp = visit_SetComp = _mark

    def visit_Call(self, node: ast.Call) -> None:
        if ExpressionReference.decoded(node.func).identifier in _FRESH_CONTAINER_CONSTRUCTORS:
            self.fresh = True
            return
        self.fresh = any(
            _is_super_call(receiver) for receiver in _AttributeReceiverProbe.of(node.func)
        )

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.fresh


class _HookTargetWrite(ShallowAstNodeProbe):
    """One assignment target inside a class-creation hook, judged by `probe`."""

    def __init__(self, probe: _InitSubclassEscapeProbe, value_owned: bool) -> None:
        self.probe = probe
        self.value_owned = value_owned

    def visit_Name(self, node: ast.Name) -> None:
        if self.value_owned:
            self.probe.owned.add(node.id)
        else:
            self.probe.owned.discard(node.id)

    def _each(self, node: ast.Tuple | ast.List) -> None:
        element_write = _HookTargetWrite(self.probe, value_owned=False)
        for element in node.elts:
            element_write.visit(element)

    visit_Tuple = visit_List = _each

    def visit_Starred(self, node: ast.Starred) -> None:
        _HookTargetWrite(self.probe, value_owned=False).visit(node.value)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.probe.binds_on_owned(node):
            self.probe.owned.add(self.probe.path(node))
        elif not self.probe.is_owned(node.value):
            self.probe.escape_through(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not self.probe.is_owned(node.value):
            self.probe.escape_through(node.value)


class _SkipsNestedScopes(ast.NodeVisitor):
    """A visitor of one scope's own statements: a nested function or lambda runs later."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


class _InitSubclassEscapeProbe(_SkipsNestedScopes):
    """Whether a class-creation hook leaves anything behind outside the new class.

    The new class (`cls`) owns what the hook binds on it directly (`cls.x = ...`),
    the attributes it so assigned, and fresh containers held by locals. A write or
    mutating call through anything else escapes: a module global, an object the
    hook did not create, or a container `cls` merely inherits (`cls._registry[k] =
    cls` writes the base's registry). So does handing `cls` itself to a callee whose
    result the class does not keep, and `global`/`nonlocal`."""

    def __init__(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        positional = (*function.args.posonlyargs, *function.args.args)
        self.cls_name = positional[0].arg if positional else "cls"
        self.owned = {self.cls_name}
        self.escapes = False
        self.escaped_attributes: set[str] = set()
        """The class attributes (`Base.registry`, `cls._registry`) writes escape into."""
        self.escapes_opaquely = False
        """Whether a write escapes into anything but a class attribute."""

    def escape_through(self, receiver: ast.expr) -> None:
        """Record an escape into `receiver`: an `owner.attribute` names the registry
        readers read; any other receiver leaves them unnamed."""

        chain = ExpressionReference.decoded(receiver).attribute_chain or ()
        if len(chain) >= 2:
            self.escapes = True
            self.escaped_attributes.add(chain[-1])
        else:
            self.escape_opaquely()

    def escape_opaquely(self) -> None:
        """Record an escape through no class attribute (`global`, a callee handed
        the class), whose readers stay unnamed."""

        self.escapes = True
        self.escapes_opaquely = True

    @staticmethod
    def path(node: ast.expr) -> str:
        return ExpressionReference.decoded(node).qualified_name or ""

    def is_owned(self, node: ast.expr) -> bool:
        return _FreshValueProbe.matches(node) or self.path(node) in self.owned

    def hands_owned(self, node: ast.expr) -> bool:
        """Whether an argument is the class, or an object it owns, itself; data read
        off the class (`cls.__name__`, `tuple(cls.__mro__)`) is not."""

        return self.path(node) in self.owned

    def binds_on_owned(self, target: ast.expr) -> bool:
        """Whether `target` is `owner.name` for a bare name the hook owns."""

        reference = ExpressionReference.decoded(target)
        chain = reference.attribute_chain or ()
        return len(chain) == 2 and chain[0] in self.owned

    def _write(self, target: ast.expr, value: ast.expr) -> None:
        _HookTargetWrite(self, value_owned=self.is_owned(value)).visit(target)

    def _write_unowned(self, target: ast.expr) -> None:
        _HookTargetWrite(self, value_owned=False).visit(target)

    def visit_Assign(self, node: ast.Assign) -> None:
        if all(self.binds_on_owned(target) for target in node.targets):
            self._visit_kept_construction(node.value)
        else:
            self.visit(node.value)
        for target in node.targets:
            self._write(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:
            self.generic_visit(node)
            self._write_unowned(node.target)
            return
        if self.binds_on_owned(node.target):
            self._visit_kept_construction(node.value)
        else:
            self.visit(node.value)
        self._write(node.target, node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        _HookTargetWrite(self, value_owned=self.is_owned(node.target)).visit(node.target)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self._write_unowned(target)

    def visit_Global(self, node: ast.Global) -> None:
        self.escape_opaquely()

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.escape_opaquely()

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._write_unowned(node.target)
        for statement in (*node.body, *node.orelse):
            self.visit(statement)

    def _visit_kept_construction(self, value: ast.expr) -> None:
        """Visit a value the class keeps: a callee handed `cls` to build what
        `cls` then holds (`cls._resolved = ResolvedHandlers(cls)`) registers
        nothing beyond the class."""

        for child in _CallArgumentsProbe.of(value):
            self.visit(child)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        func = node.func
        reference = ExpressionReference.decoded(func)
        if reference.identifier in _CLASS_LOCAL_BUILTIN_CALLS:
            return
        for receiver in _AttributeReceiverProbe.of(func):
            if _is_super_call(receiver) or self.is_owned(receiver):
                return
            if reference.terminal_name in _MUTATING_METHOD_NAMES:
                self.escape_through(receiver)
                return
        handed = (*node.args, *(keyword.value for keyword in node.keywords))
        if any(self.hands_owned(argument) for argument in handed):
            self.escape_opaquely()

    @classmethod
    def _hook_probes(
        cls, class_node: ast.ClassDef, hook_names: frozenset[str]
    ) -> Iterator[_InitSubclassEscapeProbe]:
        """Each named hook of `class_node`, judged."""

        hooks = _NamedStatementProbe.of(class_node.body, function_names=hook_names).functions
        for hook in hooks:
            probe = cls(hook)
            if hook.name == "__new__":
                probe.owned.discard(probe.cls_name)
            for statement in hook.body:
                probe.visit(statement)
            yield probe

    @classmethod
    def escapes_from(cls, class_node: ast.ClassDef, hook_names: frozenset[str]) -> bool:
        return any(probe.escapes for probe in cls._hook_probes(class_node, hook_names))

    @classmethod
    def of(cls, class_node: ast.ClassDef) -> bool:
        return cls.escapes_from(class_node, frozenset(("__init_subclass__",)))

    @classmethod
    def registry_attributes(cls, class_node: ast.ClassDef) -> frozenset[str] | None:
        """The class attributes `class_node`'s `__init_subclass__` registers into, which
        a reader of the registry reads; None when it registers through anything else
        (a module global, a callee handed the class), whose readers stay unnamed."""

        attributes: set[str] = set()
        for probe in cls._hook_probes(class_node, frozenset(("__init_subclass__",))):
            if probe.escapes_opaquely:
                return None
            attributes.update(probe.escaped_attributes)
        return frozenset(attributes)


class _SuperCallProbe(ShallowAstNodeProbe):
    """Whether an expression is a bare `super()` call."""

    def __init__(self) -> None:
        self.is_super = False

    def visit_Call(self, node: ast.Call) -> None:
        self.is_super = ExpressionReference.decoded(node.func).identifier == "super"


def _is_super_call(node: ast.expr) -> bool:
    probe = _SuperCallProbe()
    probe.visit(node)
    return probe.is_super


class _NamedStatementProbe(ShallowAstNodeProbe):
    """The class or function statements among a body whose names are wanted."""

    def __init__(self, class_names: frozenset[str], function_names: frozenset[str]) -> None:
        self.class_names = class_names
        self.function_names = function_names
        self.classes: list[ast.ClassDef] = []
        self.functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name in self.class_names:
            self.classes.append(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.name in self.function_names:
            self.functions.append(node)

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    @classmethod
    def of(
        cls,
        body: Iterable[ast.stmt],
        *,
        class_names: frozenset[str] = frozenset(),
        function_names: frozenset[str] = frozenset(),
    ) -> _NamedStatementProbe:
        probe = cls(class_names, function_names)
        for statement in body:
            probe.visit(statement)
        return probe


def _init_subclass_escapes_class(
    context: CodemodSelectorContext,
    indexed: CompactIndexedClass,
) -> bool:
    """Whether `indexed`'s own `__init_subclass__` registers anything outside the
    new class; a hook whose source NRA cannot read counts as registering."""

    class_node = _class_node_for(context, indexed)
    return class_node is None or _InitSubclassEscapeProbe.of(class_node)


def _symbol_declares_registration(
    context: CodemodSelectorContext,
    symbol: str,
    *,
    visited: frozenset[str] = frozenset(),
) -> bool:
    if symbol in visited:
        return False
    next_visited = visited | {symbol}
    snapshot = context.execution_snapshot()
    class_index = snapshot.class_overlap_verdicts.class_index
    order, _ = _linearized_or_direct_bases(context, symbol)
    for anc_symbol in order:
        anc = snapshot.class_overlap_verdicts.ancestor(anc_symbol)
        if anc is None:
            if _qualified_name_is_registering(anc_symbol):
                return True
            continue
        if _name_is_registering(anc_symbol):
            return True
        if anc.declares_autoregister_meta or anc.is_registration_authority:
            return True
        if "__init_subclass__" in anc.method_names and _init_subclass_escapes_class(
            context, anc
        ):
            return True
        if any(_name_is_registering(meta) for meta in anc.metaclass_names) or any(
            _name_is_registering(base) for base in anc.declared_base_names
        ):
            return True
        located = _class_def_for_indexed(
            context, anc.file_path, anc.qualname
        )
        if located is None:
            continue
        anc_module, anc_node = located
        if _metaclass_declares_registration(
            context, anc_module, anc_node, visited=next_visited
        ):
            return True
        for base in anc_node.bases:
            base_expr = _unwrap_generic_base(base)
            witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
                anc_module, base_expr, line=base_expr.lineno
            )
            if (
                witness is not None
                and witness.qualified_name != anc_symbol
                and _base_reference_registers(
                    context, witness.qualified_name, next_visited
                )
            ):
                return True
    return False


def _has_unknown_external_base(
    context: CodemodSelectorContext,
    symbol: str,
    order: tuple[str, ...],
) -> bool:
    indexed = context.execution_snapshot().class_overlap_verdicts.class_index.class_for(symbol)
    if indexed is None:
        return True
    resolved_short_names = {entry.rpartition(".")[2] for entry in order}
    allowed_names = (
        resolved_short_names
        | _INERT_REGISTRATION_BASE_NAMES
        | _REGISTERING_METACLASS_OR_BASE_NAMES
    )
    return any(
        base.rpartition(".")[2] not in allowed_names
        for base in indexed.declared_base_names
    )


def _metaclass_declares_registration(
    context: CodemodSelectorContext,
    source_module: ParsedModule,
    class_node: ast.ClassDef,
    *,
    visited: frozenset[str] = frozenset(),
) -> bool:
    binding_proof = context.execution_snapshot().module_binding_proof
    for kw in class_node.keywords:
        if kw.arg != "metaclass":
            continue
        if _name_is_registering(ast.unparse(kw.value)):
            return True
        witness = binding_proof.reference_or_builtin_witness_at(
            source_module, kw.value, line=kw.value.lineno
        )
        if witness is not None and _metaclass_reference_registers(
            context, witness.qualified_name, visited
        ):
            return True
    return False


class _FalsyConstantProbe(ShallowAstNodeProbe):
    """Whether an AST expression is a literal `None` or `False` constant."""

    is_falsy_constant: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_falsy_constant = node.value in (None, False)

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_falsy_constant


class _RegistryDictAssignProbe(ast.NodeVisitor):
    """Whether a statement subtree assigns `<cls_param>.__registry__ = {}` (or `None`)."""

    def __init__(self, target_qualified_name: str) -> None:
        self.target_qualified_name = target_qualified_name
        self.allocates_registry = False

    def visit_Assign(self, node: ast.Assign) -> None:
        if _EmptyDictOrNoneProbe.matches(node.value):
            for target in node.targets:
                if (
                    ExpressionReference.decoded(target).qualified_name
                    == self.target_qualified_name
                ):
                    self.allocates_registry = True
                    return
        self.generic_visit(node)


class _InitSubclassRegistryProbe(ShallowAstNodeProbe):
    """Whether a class body defines `__init_subclass__` allocating `cls.__registry__ = {}`
    for any keyword in `root_keywords`."""

    def __init__(self, root_keywords: frozenset[str]) -> None:
        self.root_keywords = root_keywords
        self.allocates = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name != "__init_subclass__":
            return
        param_names = {
            arg.arg
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        }
        if not (param_names & self.root_keywords):
            return
        cls_param = node.args.args[0].arg if node.args.args else "cls"
        assign_probe = _RegistryDictAssignProbe(f"{cls_param}.__registry__")
        assign_probe.visit(node)
        if assign_probe.allocates_registry:
            self.allocates = True


def _init_subclass_allocates_own_registry_for_keywords(
    anc_node: ast.ClassDef,
    root_keywords: frozenset[str],
) -> bool:
    """Whether `anc_node.__init_subclass__` allocates a fresh per-root
    `cls.__registry__ = {}` when called with one of `root_keywords`."""

    if not root_keywords:
        return False
    probe = _InitSubclassRegistryProbe(root_keywords)
    for stmt in anc_node.body:
        probe.visit(stmt)
        if probe.allocates:
            return True
    return False


def _moved_class_establishes_self_owned_registry(
    moved_anc: ast.ClassDef,
    anc_node: ast.ClassDef,
) -> bool:
    """Whether `moved_anc` initializes its own isolated registry on `anc_node`
    (for example `class State(KeyedAutoRegistry, registry_key='name'):`)."""

    root_keywords = frozenset(
        kw.name
        for kw in CallKeywords.of(moved_anc.keywords).named
        if kw.name != "metaclass" and not _FalsyConstantProbe.matches(kw.value)
    )
    if not _init_subclass_allocates_own_registry_for_keywords(anc_node, root_keywords):
        return False
    return not _class_declares_external_registry_target(moved_anc)


def _class_opts_out_of_declared_family_registration(class_node: ast.ClassDef) -> bool:
    return any(
        kw.arg == "declared_name"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is None
        for kw in class_node.keywords
    )


def _symbol_discovered_via_subclasses(
    context: CodemodSelectorContext,
    ancestor_symbol: str,
) -> bool:
    """True when any module in the repository reads `.__subclasses__` on `ancestor_symbol`."""

    short_name = ancestor_symbol.rpartition(".")[2]
    if not short_name:
        return False
    snapshot = context.execution_snapshot()
    for parsed in snapshot.parsed_modules:
        if "__subclasses__" not in parsed.source:
            continue
        index = parsed.fact(ModuleNodeIndex)
        for attr in index.attributes_by_attr.get("__subclasses__", ()):
            value = attr.value
            for name in NameExpression.within((value,)):
                if name.id == short_name:
                    return True
                if name.id in {"cls", "self"} and parsed.module_name == ancestor_symbol.rpartition(".")[0]:
                    return True
            for receiver_attr in AttributeAccess.within((value,)):
                if receiver_attr.attr == short_name:
                    return True
    return False


def _class_has_import_time_registration(
    context: CodemodSelectorContext,
    source_module: ParsedModule,
    class_node: ast.ClassDef,
    *,
    moved_class_defs_by_symbol: Mapping[str, ast.ClassDef] | None = None,
) -> bool:
    if _class_opts_out_of_declared_family_registration(class_node):
        return False
    symbol = f"{source_module.module_name}.{class_node.name}"
    order, linearized_ok = _linearized_or_direct_bases(context, symbol)
    subclasses_discovered_ancestors = frozenset(
        anc_symbol
        for anc_symbol in order
        if (moved_class_defs_by_symbol is None or anc_symbol not in moved_class_defs_by_symbol)
        and _symbol_discovered_via_subclasses(context, anc_symbol)
    )
    has_registration = (
        _metaclass_declares_registration(context, source_module, class_node)
        or _symbol_declares_registration(context, symbol)
        or bool(subclasses_discovered_ancestors)
    )
    if not has_registration:
        return False
    if moved_class_defs_by_symbol is None:
        return True
    if not order:
        return True
    if subclasses_discovered_ancestors:
        return True
    class_index = context.execution_snapshot().class_overlap_verdicts.class_index
    moved_ancestors: list[ast.ClassDef] = []
    for anc_symbol in order:
        moved_anc = moved_class_defs_by_symbol.get(anc_symbol)
        if moved_anc is not None:
            if _class_declares_external_registry_target(moved_anc):
                return True
            if not linearized_ok and _has_unknown_external_base(
                context, anc_symbol, order
            ):
                return True
            moved_ancestors.append(moved_anc)
            continue
        short_name = anc_symbol.rpartition(".")[2]
        if (
            short_name in _REGISTERING_METACLASS_OR_BASE_NAMES
            or short_name in _INERT_REGISTRATION_BASE_NAMES
        ):
            continue
        anc = class_index.class_for(anc_symbol)
        if anc is None:
            return True
        if _symbol_declares_registration(context, anc_symbol):
            located = _class_def_for_indexed(context, anc.file_path, anc.qualname)
            if located is not None and any(
                _moved_class_establishes_self_owned_registry(moved_root, located[1])
                for moved_root in moved_ancestors
            ):
                continue
            return True
        if not linearized_ok and _has_unknown_external_base(
            context, anc_symbol, order
        ):
            return True
    return False


def _destination_package_init_path(destination_path: str) -> str | None:
    """Return the immediate package `__init__.py` path for a non-init submodule."""

    dest = PurePosixPath(destination_path)
    if dest.name == PACKAGE_INIT_FILE_NAME or dest.parent == dest:
        return None
    return (dest.parent / PACKAGE_INIT_FILE_NAME).as_posix()


def _table_runtime_imports_module(
    table: ModuleSymbolTable,
    target_module_name: str,
    import_graph: SourceModuleImportGraph,
) -> bool:
    """Whether `table` executes a runtime import that loads `target_module_name`."""

    for bindings in table.import_bindings_by_name.values():
        for binding in bindings:
            if binding.request.scope is not ModuleImportScope.RUNTIME:
                continue
            ident = binding.identity(import_graph, table.file_path)
            if ident is not None and ident.imports_module(target_module_name):
                return True
    return False


def _source_runtime_imports_package(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    package_name: str,
) -> bool:
    """Whether importing `source_table` executes `package_name`'s `__init__.py`."""

    import_graph = context.module_import_graph
    source_module_name = import_graph.module_name_for_file_path(source_table.file_path)
    if source_module_name is not None and (
        source_module_name == package_name
        or source_module_name.startswith(f"{package_name}.")
    ):
        return True
    return _table_runtime_imports_module(source_table, package_name, import_graph)


class _DunderPathNameProbe(ShallowAstNodeProbe):
    """Whether an expression is the identifier `__path__`."""

    is_dunder_path: bool = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_dunder_path = node.id == "__path__"


class _CalleeTerminalNameProbe(ShallowAstNodeProbe):
    """Extract the terminal identifier from a bare name or attribute call target."""

    terminal_name: str | None = None

    def visit_Name(self, node: ast.Name) -> None:
        self.terminal_name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.terminal_name = node.attr


class _PackageDynamicSubmoduleDiscoveryProbe(ast.NodeVisitor):
    """Detect whether a package `__init__.py` dynamically discovers and imports
    sibling submodules via `pkgutil.iter_modules(__path__)` or `walk_packages(__path__, ...)`."""

    _ITER_NAMES: ClassVar[frozenset[str]] = frozenset({"iter_modules", "walk_packages"})
    _IMPORT_NAMES: ClassVar[frozenset[str]] = frozenset({"import_module", "__import__"})

    def __init__(self) -> None:
        self.iterates_path = False
        self.imports_modules = False

    def visit_Call(self, node: ast.Call) -> None:
        callee_probe = _CalleeTerminalNameProbe()
        callee_probe.visit(node.func)
        callee = callee_probe.terminal_name
        if callee in self._ITER_NAMES and self._passes_dunder_path(node):
            self.iterates_path = True
        elif callee in self._IMPORT_NAMES:
            self.imports_modules = True
        self.generic_visit(node)

    @staticmethod
    def _passes_dunder_path(call: ast.Call) -> bool:
        if call.args:
            probe = _DunderPathNameProbe()
            probe.visit(call.args[0])
            if probe.is_dunder_path:
                return True
        for keyword in call.keywords:
            if keyword.arg == "path":
                probe = _DunderPathNameProbe()
                probe.visit(keyword.value)
                if probe.is_dunder_path:
                    return True
        return False


def _package_init_dynamically_discovers_submodules(module: ast.Module) -> bool:
    """Whether `module` (`pkg/__init__.py`) discovers and imports sibling modules via `__path__`."""

    probe = _PackageDynamicSubmoduleDiscoveryProbe()
    probe.visit(module)
    return probe.iterates_path and probe.imports_modules


def _package_init_runtime_imports_module(
    context: CodemodSelectorContext,
    destination_path: str,
    dest_module_name: str,
) -> bool:
    """Whether `destination_path`'s package `__init__.py` already runtime-imports it
    (either statically or via `pkgutil.iter_modules(__path__)` / `walk_packages`)."""

    pkg_init_path = _destination_package_init_path(destination_path)
    if pkg_init_path is None or pkg_init_path not in context.sources_by_file_path:
        return False
    pkg_init_table = ModuleSymbolTable.indexed(context, pkg_init_path)
    if _package_init_dynamically_discovers_submodules(pkg_init_table.module):
        return True
    return _table_runtime_imports_module(
        pkg_init_table,
        dest_module_name,
        context.module_import_graph,
    )


def _registration_import_source(
    dest_module_name: str,
    *,
    target_explicit_names: frozenset[str],
) -> str:
    """Render a lint-clean (`F401`-free) runtime import statement for `dest_module_name`."""

    if "." in dest_module_name:
        pkg_name, _, leaf_name = dest_module_name.rpartition(".")
        if leaf_name not in target_explicit_names:
            return f"from {pkg_name} import {leaf_name} as {leaf_name}\n"
        return f"import {dest_module_name}\n"
    if dest_module_name not in target_explicit_names:
        return f"import {dest_module_name} as {dest_module_name}\n"
    return f"import {dest_module_name}\n"


def _destination_is_existing_runtime_owner(
    context: CodemodSelectorContext,
    *,
    source_table: ModuleSymbolTable,
    destination_table: ModuleSymbolTable,
    dest_module_name: str,
    destination_is_new: bool,
) -> bool:
    """Whether `destination_table` is an existing module already reached at runtime:
    either it already runtime-imports `source_table` (reverse colocation back into
    an owner module), another indexed module runtime-imports it, or its package
    `__init__.py` runtime-imports it."""

    if destination_is_new or not dest_module_name:
        return False
    import_graph = context.module_import_graph
    source_module_name = import_graph.module_name_for_file_path(source_table.file_path)
    if source_module_name and _table_runtime_imports_module(
        destination_table, source_module_name, import_graph
    ):
        return True
    if any(
        importer != dest_module_name and dest_module_name in imported
        for importer, imported in import_graph.import_edges_by_module.items()
    ):
        return True
    if "." in dest_module_name and _package_init_runtime_imports_module(
        context, destination_table.file_path, dest_module_name
    ):
        return True
    return False


@dataclass(frozen=True, eq=False)
class _RegistryRead:
    """One read of a registered family's registry: `Base.registry` at a module's line."""

    file_path: str
    line: int
    module_name: str
    reference: str
    family_module_name: str
    scope: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef
    """The function (or module) the read runs in: what it runs above the read runs first."""
    scope_name: str

    def preceding_calls(self) -> tuple[ast.Call, ...]:
        """Every call in the statements of `scope` that end above the read, in order."""

        probe = _CallsProbe()
        for statement in self.scope.body:
            if (statement.end_lineno or statement.lineno) < self.line:
                probe.visit(statement)
        return tuple(probe.calls)


class _CallsProbe(_SkipsNestedScopes, CallNodeCollector):
    """Every call under the visited nodes, in source order; nested definitions run later."""


class _RegistryReadProbe(ast.NodeVisitor):
    """Each read of a family member's registry attribute in one module, outside the
    bodies of the family's own classes (whose hooks write the registry)."""

    def __init__(
        self,
        context: CodemodSelectorContext,
        file_path: str,
        family: _RegisteredFamily,
    ) -> None:
        self.binding_proof = context.execution_snapshot().module_binding_proof
        self.file_path = file_path
        self.module = context.parsed_module_for_source_path(file_path)
        self.family = family
        self.scope: list[str] = []
        self.functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.reads: list[_RegistryRead] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualname = ".".join((*self.scope, node.name))
        if f"{self.module.module_name}.{qualname}" in self.family.declaring_symbols:
            return
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.functions.append(node)
        self.generic_visit(node)
        self.functions.pop()
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self.family.registry_attributes and LoadContextProbe.is_load_context(
            node.ctx
        ):
            witness = self.binding_proof.reference_witness_at(
                self.module, node.value, line=node.lineno
            )
            if witness is not None and witness.qualified_name in self.family.module_by_symbol:
                self.reads.append(
                    _RegistryRead(
                        file_path=self.file_path,
                        line=node.lineno,
                        module_name=self.module.module_name,
                        reference=ast.unparse(node),
                        family_module_name=self.family.module_by_symbol[witness.qualified_name],
                        scope=self.functions[-1] if self.functions else self.module.module,
                        scope_name=".".join(self.scope) or self.module.module_name,
                    )
                )
        self.generic_visit(node)


@dataclass(frozen=True)
class _RegisteredFamily:
    """The unmoved classes moved declarations register into, and the attributes
    through which a module reads what registered there."""

    module_by_symbol: Mapping[str, str]
    """Each family member's symbol and the module declaring it."""
    declaring_symbols: frozenset[str]
    """The family's members and every descendant: their bodies declare, never read."""
    registry_attributes: frozenset[str]

    @classmethod
    def of(
        cls,
        context: CodemodSelectorContext,
        moved_class_symbols: Iterable[str],
    ) -> _RegisteredFamily:
        moved = frozenset(moved_class_symbols)
        family_index = context.required_class_family_index
        overlap_index = context.execution_snapshot().class_overlap_verdicts.class_index
        import_graph = context.module_import_graph
        module_by_symbol: dict[str, str] = {}
        attributes = {*_SelfOwnedRegistryAttrRule.attr_names(), "__subclasses__"}
        for symbol in sorted(moved):
            for ancestor in family_index.ancestor_symbols(symbol):
                declared = family_index.class_for(ancestor)
                if ancestor in moved or declared is None:
                    continue
                module_name = import_graph.module_name_for_file_path(declared.file_path)
                if module_name is None:
                    continue
                module_by_symbol[ancestor] = module_name
                indexed = overlap_index.class_for(ancestor)
                if indexed is None or "__init_subclass__" not in indexed.method_names:
                    continue
                class_node = _class_node_for(context, indexed)
                hook_attributes = (
                    None
                    if class_node is None
                    else _InitSubclassEscapeProbe.registry_attributes(class_node)
                )
                if hook_attributes is None:
                    raise NeedsInput(
                        f"cannot name the readers of `{ancestor}`'s registry: its "
                        f"`__init_subclass__` ({declared.file_path}) registers through "
                        "something other than a class attribute, so no registration anchor "
                        "can be proved loaded before them",
                        NeededInput.SOURCE_CHANGE,
                    )
                attributes.update(hook_attributes)
        declaring = {*module_by_symbol, *moved}
        for symbol in module_by_symbol:
            declaring.update(family_index.descendant_symbols(symbol))
        return cls(
            module_by_symbol=module_by_symbol,
            declaring_symbols=frozenset(declaring),
            registry_attributes=frozenset(attributes),
        )

    def reads(
        self,
        context: CodemodSelectorContext,
        *,
        excluded_paths: frozenset[str],
    ) -> tuple[_RegistryRead, ...]:
        """Every read of the family's registry in the snapshot, in file order."""

        import_graph = context.module_import_graph
        file_paths: set[str] = set()
        for module_name in set(self.module_by_symbol.values()):
            owner = import_graph.unique_source_file_for_module_name(module_name)
            if owner is not None:
                file_paths.add(owner.file_path)
            file_paths.update(
                source_file.file_path
                for source_file, _parsed in FilesReachingModule(context, module_name)
            )
        reads: list[_RegistryRead] = []
        for file_path in sorted(file_paths - excluded_paths):
            probe = _RegistryReadProbe(context, file_path, self)
            probe.visit(probe.module.module)
            reads.extend(probe.reads)
        return tuple(reads)


_STRING_IMPORT_CALL_NAMES = frozenset(("import_module", "__import__"))


@dataclass(frozen=True, eq=False)
class _StringImport:
    """One `import_module(<expr>)` call and the module names its first argument can spell:
    a literal, a module constant or class attribute bound once to one
    (`bound_constant_string`), or, read off an instance, every class attribute or
    field default of that name in the snapshot. Empty when none resolves."""

    file_path: str
    call: ast.Call
    module_names: frozenset[str]

    @classmethod
    def resolved(
        cls, context: CodemodSelectorContext, file_path: str, call: ast.Call
    ) -> _StringImport:
        return cls(
            file_path=file_path,
            call=call,
            module_names=frozenset(
                name
                for argument in call.args[:1]
                for name in _string_module_names(context, file_path, argument)
            ),
        )

    @property
    def site(self) -> str:
        return f"{self.file_path}:{self.call.lineno} `{ast.unparse(self.call)}`"


def _string_module_names(
    context: CodemodSelectorContext, file_path: str, argument: ast.expr
) -> frozenset[str]:
    literal = CompactValueExpression.project(argument).constant_string
    if literal is not None:
        return frozenset((literal,))
    snapshot = context.execution_snapshot()
    bound = bound_constant_string(snapshot, file_path, argument)
    if bound is not None:
        return frozenset((bound,))
    chain = ExpressionReference.decoded(argument).attribute_chain or ()
    if len(chain) < 2:
        return frozenset()
    return frozenset(
        value
        for declared in snapshot.compact_class_index.classes_by_symbol.values()
        if (value := declared.constant_string_assignment(chain[-1])) is not None
    )


def _is_string_import(call: ast.Call) -> bool:
    return ExpressionReference.decoded(call.func).terminal_name in _STRING_IMPORT_CALL_NAMES


class _StringImportLoaderProbe(ast.NodeVisitor):
    """Each function of one module that calls `import_module(...)`, by qualified name."""

    def __init__(self, module_name: str) -> None:
        self.scope = [module_name]
        self.calls_by_function: dict[str, list[ast.Call]] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Call(self, node: ast.Call) -> None:
        if _is_string_import(node) and len(self.scope) > 1:
            self.calls_by_function.setdefault(".".join(self.scope), []).append(node)
        self.generic_visit(node)


@dataclass(frozen=True)
class _StringAnchorLoaders:
    """The functions in the snapshot whose `import_module(...)` loads an anchor by its
    dotted name, read from a string rather than an import statement."""

    imports_by_function: Mapping[str, tuple[_StringImport, ...]]

    @classmethod
    def of(cls, context: CodemodSelectorContext, anchor_modules: tuple[str, ...]) -> _StringAnchorLoaders:
        imports_by_function: dict[str, tuple[_StringImport, ...]] = {}
        for source_file in context.source_index.files:
            source = context.sources_by_file_path.get(source_file.file_path, "")
            if "import_module" not in source and "__import__" not in source:
                continue
            probe = _StringImportLoaderProbe(source_file.module_name)
            probe.visit(context.parsed_module_for_source_path(source_file.file_path).module)
            for function, calls in probe.calls_by_function.items():
                loads = tuple(
                    string_import
                    for call in calls
                    if (
                        string_import := _StringImport.resolved(
                            context, source_file.file_path, call
                        )
                    ).module_names
                    & frozenset(anchor_modules)
                )
                if loads:
                    imports_by_function[function] = loads
        return cls(imports_by_function=imports_by_function)

    def sites(self) -> str:
        return "; ".join(
            f"{function} at {string_import.site}"
            for function, imports in sorted(self.imports_by_function.items())
            for string_import in imports
        )


def _callee_symbol(context: CodemodSelectorContext, file_path: str, call: ast.Call) -> str | None:
    """The qualified name a call's callee spells (`Owner.method` through its import)."""

    chain = ExpressionReference.decoded(call.func).attribute_chain
    if not chain:
        return None
    head = ast.copy_location(ast.Name(id=chain[0], ctx=ast.Load()), call.func)
    witness = context.execution_snapshot().module_binding_proof.reference_witness_at(
        context.parsed_module_for_source_path(file_path), head, line=call.lineno
    )
    return None if witness is None else ".".join((witness.qualified_name, *chain[1:]))


def _string_load_refusal(
    context: CodemodSelectorContext,
    read: _RegistryRead,
    anchor_modules: tuple[str, ...],
    loaders: _StringAnchorLoaders,
) -> str | None:
    """None when the read's scope, above the read, loads an anchor by string: an
    `import_module(...)` naming it, or a call to a function that makes one. Else why
    not: an `import_module` whose argument resolves to no anchor is named."""

    unresolved: list[_StringImport] = []
    for call in read.preceding_calls():
        if _is_string_import(call):
            string_import = _StringImport.resolved(context, read.file_path, call)
            if string_import.module_names & frozenset(anchor_modules):
                return None
            unresolved.append(string_import)
        elif _callee_symbol(context, read.file_path, call) in loaders.imports_by_function:
            return None
    if unresolved:
        return (
            f"; {', '.join(string_import.site for string_import in unresolved)} runs first, "
            "but its argument does not resolve to the anchor's dotted name"
        )
    if loaders.imports_by_function:
        return (
            f"; the anchor is loaded by string in {loaders.sites()}, but `{read.scope_name}` "
            f"calls none of them above line {read.line}"
        )
    return ""


def _require_anchor_loaded_before_registry_reads(
    context: CodemodSelectorContext,
    anchor_modules: tuple[str, ...],
    moved_class_symbols: Iterable[str],
    *,
    destination_path: str,
) -> None:
    """Prove every reader of the moved declarations' registry loads a registration
    anchor first: the reader is an anchor, loading the reader's module runtime-imports
    one, or the reader's function, above the read, loads one by string
    (`import_module(<name>)`, directly or through a function that makes that call). A
    reader that loads none would stop seeing the moved declarations."""

    import_graph = context.module_import_graph
    family = _RegisteredFamily.of(context, moved_class_symbols)
    loaders: _StringAnchorLoaders | None = None
    for read in family.reads(context, excluded_paths=frozenset((destination_path,))):
        if read.module_name in anchor_modules or any(
            import_graph.runtime_load_chain(read.module_name, anchor) is not None
            for anchor in anchor_modules
        ):
            continue
        if loaders is None:
            loaders = _StringAnchorLoaders.of(context, anchor_modules)
        string_load = _string_load_refusal(context, read, anchor_modules, loaders)
        if string_load is None:
            continue
        family_chain = import_graph.runtime_load_chain(
            read.module_name, read.family_module_name
        ) or (read.module_name,)
        anchors = ", ".join(f"`{anchor}`" for anchor in anchor_modules)
        raise NeedsInput(
            f"registration anchor {anchors} is not loaded before "
            f"{read.file_path}:{read.line} reads `{read.reference}`: loading "
            f"`{read.module_name}` reaches the registry through "
            f"{' -> '.join(family_chain)} and never imports {anchors}{string_load}, so it "
            "would stop seeing the moved declarations",
            NeededInput.SOURCE_CHANGE,
        )


class DestinationRegistrationWiring(Case):
    """How a symbol move wires runtime registration imports for its destination."""

    @classmethod
    def from_options(
        cls,
        *,
        wire_package_init: bool = False,
        import_destination_from_source: bool = False,
        existing_destination_owner: bool = False,
        extract_base_below_subclasses: bool = False,
        declares_registration_anchors: bool = False,
    ) -> type[DestinationRegistrationWiring]:
        """Decode CLI/API booleans once at the boundary into the nominal wiring case.
        Declared registration anchors with no other wiring select
        `RegistrationAnchorImportWiring`, which adds nothing unless the move would
        otherwise strand an import-time registration."""

        if existing_destination_owner:
            if any(
                (wire_package_init, import_destination_from_source, extract_base_below_subclasses)
            ):
                raise ValueError(
                    "existing_destination_owner cannot be combined with "
                    "wire_package_init, import_destination_from_source, or "
                    "extract_base_below_subclasses"
                )
            return ExistingDestinationOwnerWiring
        if extract_base_below_subclasses:
            if wire_package_init:
                raise ValueError(
                    "extract_base_below_subclasses cannot be combined with "
                    "wire_package_init"
                )
            return ExtractedBaseRegistrationWiring
        if wire_package_init and import_destination_from_source:
            return PackageInitAndSourceImportWiring
        if wire_package_init:
            return PackageInitRegistrationWiring
        if import_destination_from_source:
            return SourceImportRegistrationWiring
        if declares_registration_anchors:
            return RegistrationAnchorImportWiring
        return NoDestinationRegistrationWiring

    @classmethod
    def extra_package_inits(
        cls,
        destination_path: str,
        existing_sources: Mapping[str, str],
    ) -> tuple[str, ...]:
        del destination_path, existing_sources
        return ()

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        del context, source_table, destination_table, dest_module_name, destination_is_new
        return False

    @classmethod
    def wires_left_behind_source_subclasses(
        cls,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_module_name: str,
        dest_module_name: str,
    ) -> bool:
        del source_table, destination_table, source_module_name, dest_module_name
        return False

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        source_retained_import_sources: tuple[str, ...],
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        del (
            context,
            source_table,
            destination_table,
            source_already_imports_destination,
            source_already_imports_destination_package,
            source_is_emptied,
            destination_imports_source,
            destination_is_new,
            rationale,
            destination_runtime_import_sources,
            source_runtime_import_sources,
            needs_registration_wiring,
            self_owned_complete_registration_move,
            wire_source_for_left_behind_subclasses,
        )
        return ()

    @classmethod
    def registration_anchor_import_edits(
        cls,
        context: CodemodSelectorContext,
        anchors: tuple[str, ...],
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        moved_class_symbols: tuple[str, ...],
        needs_registration_wiring: bool,
        destination_runtime_import_sources: tuple[str, ...],
        source_retained_import_sources: tuple[str, ...],
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        """The imports by which declared registration anchors load the destination;
        only `RegistrationAnchorImportWiring` wires any."""

        del (
            context,
            anchors,
            source_table,
            destination_table,
            moved_class_symbols,
            needs_registration_wiring,
            destination_runtime_import_sources,
            source_retained_import_sources,
            rationale,
        )
        return ()


class _WiresPackageInit(DestinationRegistrationWiring):
    """Capability: wire the moved destination submodule into its package `__init__.py`."""

    @classmethod
    def extra_package_inits(
        cls,
        destination_path: str,
        existing_sources: Mapping[str, str],
    ) -> tuple[str, ...]:
        init_path = _destination_package_init_path(destination_path)
        own = (
            (init_path,)
            if init_path is not None and init_path not in existing_sources
            else ()
        )
        return tuple(
            dict.fromkeys(
                (*own, *super().extra_package_inits(destination_path, existing_sources))
            )
        )

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        return (
            "." in dest_module_name
            and _destination_package_init_path(destination_table.file_path) is not None
        ) or super().satisfies_source_runtime_import(
            context=context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=destination_is_new,
        )

    @classmethod
    def wires_left_behind_source_subclasses(
        cls,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_module_name: str,
        dest_module_name: str,
    ) -> bool:
        del source_table
        if "." not in dest_module_name:
            return False
        dest_pkg = dest_module_name.rpartition(".")[0]
        return (
            source_module_name.rpartition(".")[0] == dest_pkg
            and _destination_package_init_path(destination_table.file_path) is not None
        )

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        source_retained_import_sources: tuple[str, ...],
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        import_graph = context.module_import_graph
        dest_module_name = import_graph.module_name_for_file_path(
            destination_table.file_path
        )
        source_module_name = import_graph.module_name_for_file_path(
            source_table.file_path
        )
        added_dest_edges = (
            ((dest_module_name, destination_runtime_import_sources),)
            if dest_module_name is not None and destination_runtime_import_sources
            else ()
        )
        added_source_edges = (
            ((source_module_name, source_runtime_import_sources),)
            if source_module_name is not None and source_runtime_import_sources
            else ()
        )
        added_edges = (*added_dest_edges, *added_source_edges)
        retained_edges = (
            ((source_module_name, source_retained_import_sources),)
            if source_module_name is not None
            else ()
        )
        pkg_edits_list: list[ModuleImportMutation] = []
        skip_eager_pkg_init = (
            not needs_registration_wiring
            and not wire_source_for_left_behind_subclasses
            and self_owned_complete_registration_move
        )
        if not skip_eager_pkg_init:
            pkg_init_path = _destination_package_init_path(destination_table.file_path)
            if dest_module_name is None or "." not in dest_module_name or pkg_init_path is None:
                raise ValueError(
                    f"Package __init__.py registration wiring requires a package submodule destination; "
                    f"got {destination_table.file_path!r}"
                )
            if pkg_init_path not in context.sources_by_file_path:
                raise ValueError(
                    f"Package __init__.py {pkg_init_path!r} is missing from the source index"
                )
            pkg_init_table = ModuleSymbolTable.indexed(context, pkg_init_path)
            pkg_module_name = dest_module_name.rpartition(".")[0]
            if not _package_init_runtime_imports_module(
                context, destination_table.file_path, dest_module_name
            ):
                cycle = import_graph.runtime_cycle_for_added_edge(
                    pkg_module_name,
                    dest_module_name,
                    added_runtime_import_sources=added_edges,
                    retained_runtime_import_sources=retained_edges,
                )
                if cycle is not None:
                    raise NeedsInput(
                        f"wiring `{dest_module_name}` into `{pkg_init_path}` creates a top-level "
                        f"import cycle: {' -> '.join(cycle)} (importing any submodule of "
                        f"`{pkg_module_name}` runs `{pkg_init_path}` first)",
                        NeededInput.SOURCE_CHANGE,
                    )
                pkg_edits_list.append(
                    ModuleImportMutation.from_source(
                        file_path=pkg_init_path,
                        import_source=_registration_import_source(
                            dest_module_name,
                            target_explicit_names=pkg_init_table.explicit_names,
                        ),
                        scope=ModuleImportScope.RUNTIME,
                        rationale=rationale
                        or (
                            f"Register destination submodule {dest_module_name!r} "
                            f"in package init {pkg_init_path!r}."
                        ),
                    )
                )
            if wire_source_for_left_behind_subclasses and source_module_name is not None:
                cls._append_source_pkg_init_wiring(
                    pkg_edits_list,
                    import_graph=import_graph,
                    pkg_init_path=pkg_init_path,
                    pkg_init_table=pkg_init_table,
                    pkg_module_name=pkg_module_name,
                    source_module_name=source_module_name,
                    added_edges=added_edges,
                    retained_edges=retained_edges,
                    rationale=rationale,
                )
        pkg_edits = tuple(pkg_edits_list)
        downstream = super().wiring_edits(
            context,
            source_table=source_table,
            destination_table=destination_table,
            source_already_imports_destination=source_already_imports_destination,
            source_already_imports_destination_package=source_already_imports_destination_package,
            source_is_emptied=source_is_emptied,
            destination_imports_source=destination_imports_source,
            destination_is_new=destination_is_new,
            rationale=rationale,
            destination_runtime_import_sources=destination_runtime_import_sources,
            source_runtime_import_sources=source_runtime_import_sources,
            source_retained_import_sources=source_retained_import_sources,
            needs_registration_wiring=needs_registration_wiring,
            self_owned_complete_registration_move=self_owned_complete_registration_move,
            wire_source_for_left_behind_subclasses=wire_source_for_left_behind_subclasses,
        )
        fallback_source_edits: tuple[ModuleImportMutation, ...] = ()
        needs_source_fallback = (
            not skip_eager_pkg_init
            and not source_is_emptied
            and not source_already_imports_destination_package
        )
        if (
            needs_source_fallback
            and dest_module_name is not None
            and not any(
                edit.file_path == source_table.file_path for edit in downstream
            )
        ):
            if destination_imports_source:
                raise ValueError(
                    f"Cannot wire runtime import of {dest_module_name!r} into "
                    f"{source_table.file_path!r} while {destination_table.file_path!r} "
                    "imports source-local declarations: source and destination would import each other"
                )
            if source_module_name is not None:
                src_cycle = import_graph.runtime_cycle_for_added_edge(
                    source_module_name,
                    dest_module_name,
                    added_runtime_import_sources=added_edges,
                    retained_runtime_import_sources=retained_edges,
                )
                if src_cycle is not None:
                    raise NeedsInput(
                        f"wiring runtime import of `{dest_module_name}` into "
                        f"`{source_table.file_path}` creates a top-level import cycle: "
                        f"{' -> '.join(src_cycle)}",
                        NeededInput.SOURCE_CHANGE,
                    )
            fallback_source_edits = (
                ModuleImportMutation.from_source(
                    file_path=source_table.file_path,
                    import_source=_registration_import_source(
                        dest_module_name,
                        target_explicit_names=source_table.explicit_names,
                    ),
                    scope=ModuleImportScope.RUNTIME,
                    rationale=rationale
                    or (
                        f"Ensure importing {source_table.file_path!r} loads "
                        f"registered destination {dest_module_name!r}."
                    ),
                ),
            )
        return (*pkg_edits, *downstream, *fallback_source_edits)

    @classmethod
    def _append_source_pkg_init_wiring(
        cls,
        pkg_edits_list: list[ModuleImportMutation],
        *,
        import_graph: SourceModuleImportGraph,
        pkg_init_path: str,
        pkg_init_table: ModuleSymbolTable,
        pkg_module_name: str,
        source_module_name: str,
        added_edges: tuple[tuple[str, tuple[str, ...]], ...],
        retained_edges: tuple[tuple[str, tuple[str, ...]], ...],
        rationale: str,
    ) -> None:
        if source_module_name.rpartition(".")[0] != pkg_module_name:
            return
        if _package_init_dynamically_discovers_submodules(pkg_init_table.module) or (
            _table_runtime_imports_module(
                pkg_init_table, source_module_name, import_graph
            )
        ):
            return
        src_pkg_cycle = import_graph.runtime_cycle_for_added_edge(
            pkg_module_name,
            source_module_name,
            added_runtime_import_sources=added_edges,
                    retained_runtime_import_sources=retained_edges,
        )
        if src_pkg_cycle is not None:
            raise NeedsInput(
                f"wiring `{source_module_name}` (for retained registered subclasses) "
                f"into `{pkg_init_path}` creates a top-level import cycle: "
                f"{' -> '.join(src_pkg_cycle)} (importing any submodule of "
                f"`{pkg_module_name}` runs `{pkg_init_path}` first)",
                NeededInput.SOURCE_CHANGE,
            )
        pkg_edits_list.append(
            ModuleImportMutation.from_source(
                file_path=pkg_init_path,
                import_source=_registration_import_source(
                    source_module_name,
                    target_explicit_names=pkg_init_table.explicit_names,
                ),
                scope=ModuleImportScope.RUNTIME,
                rationale=rationale
                or (
                    f"Keep retained registered subclasses in {source_module_name!r} "
                    f"wired via package init {pkg_init_path!r}."
                ),
            )
        )


class _WiresDestinationImport(DestinationRegistrationWiring):
    """Capability: the wiring itself adds a runtime import that loads the destination,
    so the source need not import it for the moved registrations to run."""

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        del context, source_table, destination_table, dest_module_name, destination_is_new
        return True


class _WiresSourceImport(_WiresDestinationImport):
    """Capability: wire a runtime import of the moved destination into the source module."""

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        source_retained_import_sources: tuple[str, ...],
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        import_graph = context.module_import_graph
        dest_module_name = import_graph.module_name_for_file_path(
            destination_table.file_path
        )
        if dest_module_name is None:
            raise ValueError(
                f"Destination module identity is unavailable for {destination_table.file_path!r}"
            )
        source_edits: tuple[ModuleImportMutation, ...] = ()
        if not source_already_imports_destination:
            if destination_imports_source:
                raise ValueError(
                    f"Cannot wire runtime import of {dest_module_name!r} into "
                    f"{source_table.file_path!r} while {destination_table.file_path!r} "
                    "imports source-local declarations: source and destination would import each other"
                )
            source_module_name = import_graph.module_name_for_file_path(
                source_table.file_path
            )
            if source_module_name is not None:
                added_dest_edges = (
                    ((dest_module_name, destination_runtime_import_sources),)
                    if destination_runtime_import_sources
                    else ()
                )
                src_cycle = import_graph.runtime_cycle_for_added_edge(
                    source_module_name,
                    dest_module_name,
                    added_runtime_import_sources=added_dest_edges,
                    retained_runtime_import_sources=(
                        (source_module_name, source_retained_import_sources),
                    ),
                )
                if src_cycle is not None:
                    raise NeedsInput(
                        f"wiring runtime import of `{dest_module_name}` into "
                        f"`{source_table.file_path}` creates a top-level import cycle: "
                        f"{' -> '.join(src_cycle)}",
                        NeededInput.SOURCE_CHANGE,
                    )
            source_edits = (
                ModuleImportMutation.from_source(
                    file_path=source_table.file_path,
                    import_source=_registration_import_source(
                        dest_module_name,
                        target_explicit_names=source_table.explicit_names,
                    ),
                    scope=ModuleImportScope.RUNTIME,
                    rationale=rationale
                    or (
                        f"Keep destination {dest_module_name!r} runtime-imported "
                        f"from {source_table.file_path!r}."
                    ),
                ),
            )
        return (
            *source_edits,
            *super().wiring_edits(
                context,
                source_table=source_table,
                destination_table=destination_table,
                source_already_imports_destination=source_already_imports_destination,
                source_already_imports_destination_package=source_already_imports_destination_package,
                source_is_emptied=source_is_emptied,
                destination_imports_source=destination_imports_source,
                destination_is_new=destination_is_new,
                rationale=rationale,
                destination_runtime_import_sources=destination_runtime_import_sources,
                source_runtime_import_sources=source_runtime_import_sources,
            source_retained_import_sources=source_retained_import_sources,
                needs_registration_wiring=needs_registration_wiring,
                self_owned_complete_registration_move=self_owned_complete_registration_move,
                wire_source_for_left_behind_subclasses=wire_source_for_left_behind_subclasses,
            ),
        )


class NoDestinationRegistrationWiring(DestinationRegistrationWiring):
    """Default: do not add registration wiring imports."""

    value = "none"


class ExistingDestinationOwnerWiring(DestinationRegistrationWiring):
    """Move registered declarations into an existing runtime-imported destination
    module without adding a reverse import in the source."""

    value = "existing_destination_owner"

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        if destination_is_new:
            return (
                bool(dest_module_name)
                and "." in dest_module_name
                and _package_init_runtime_imports_module(
                    context, destination_table.file_path, dest_module_name
                )
            )
        return _destination_is_existing_runtime_owner(
            context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=False,
        )

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        source_retained_import_sources: tuple[str, ...],
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        del (
            source_already_imports_destination,
            source_already_imports_destination_package,
            source_is_emptied,
            destination_imports_source,
            rationale,
            destination_runtime_import_sources,
            source_runtime_import_sources,
            needs_registration_wiring,
            self_owned_complete_registration_move,
            wire_source_for_left_behind_subclasses,
        )
        dest_module_name = context.module_import_graph.module_name_for_file_path(
            destination_table.file_path
        )
        if destination_is_new:
            if (
                dest_module_name
                and "." in dest_module_name
                and _package_init_runtime_imports_module(
                    context, destination_table.file_path, dest_module_name
                )
            ):
                return ()
            raise ValueError(
                "ExistingDestinationOwnerWiring requires an existing destination module; "
                f"{destination_table.file_path!r} is being newly created"
            )
        if not dest_module_name or not _destination_is_existing_runtime_owner(
            context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=False,
        ):
            raise ValueError(
                "ExistingDestinationOwnerWiring requires destination "
                f"{dest_module_name or destination_table.file_path!r} to be "
                "runtime-imported by another module or to runtime-import "
                f"{source_table.file_path!r}"
            )
        return ()


class PackageInitRegistrationWiring(_WiresPackageInit, DestinationRegistrationWiring):
    """Register the destination submodule in its package `__init__.py`."""

    value = "package_init"


class SourceImportRegistrationWiring(_WiresSourceImport, DestinationRegistrationWiring):
    """Runtime-import the destination module from the source module."""

    value = "source_import"


class PackageInitAndSourceImportWiring(
    _WiresPackageInit,
    _WiresSourceImport,
    DestinationRegistrationWiring,
):
    """Wire both package `__init__.py` and a direct source runtime import."""

    value = "package_init_and_source_import"


class ExtractedBaseRegistrationWiring(
    _WiresSourceImport,
    DestinationRegistrationWiring,
):
    """Extract a registering base class below concrete subclasses that stay in source
    and are loaded by source's own callers or package."""

    value = "extracted_base"

    @classmethod
    def wires_left_behind_source_subclasses(
        cls,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_module_name: str,
        dest_module_name: str,
    ) -> bool:
        del source_table, destination_table, source_module_name, dest_module_name
        return True


class RegistrationAnchorImportWiring(_WiresDestinationImport):
    """Runtime-import the destination from each declared registration anchor: a third
    module (an application entry, an agent profile) that already loads registered
    modules, for when neither the destination's package `__init__.py` nor the source
    can import the destination without a cycle.

    Wires only when the move would otherwise strand an import-time registration, and
    plans only once it proves every reader of the registered family loads an anchor
    first and no anchor import closes a top-level cycle."""

    value = "registration_anchor_import"

    @classmethod
    def registration_anchor_import_edits(
        cls,
        context: CodemodSelectorContext,
        anchors: tuple[str, ...],
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        moved_class_symbols: tuple[str, ...],
        needs_registration_wiring: bool,
        destination_runtime_import_sources: tuple[str, ...],
        source_retained_import_sources: tuple[str, ...],
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        """An anchor that imports the source only to run it already runs the
        destination after it (the relocation's run-import redirect); every other
        anchor gains a runtime import of the destination with its other imports."""

        if not anchors:
            raise ValueError(
                "RegistrationAnchorImportWiring requires registration_anchors: the "
                "modules that load the destination"
            )
        if not needs_registration_wiring:
            return ()
        import_graph = context.module_import_graph
        dest_module = import_graph.required_module_name_for_file_path(
            destination_table.file_path
        )
        source_module = import_graph.required_module_name_for_file_path(source_table.file_path)
        for anchor in anchors:
            if anchor not in context.sources_by_file_path:
                raise ValueError(f"Registration anchor {anchor!r} is not in the snapshot")
        anchor_modules = tuple(
            import_graph.required_module_name_for_file_path(anchor) for anchor in anchors
        )
        _require_anchor_loaded_before_registry_reads(
            context,
            anchor_modules,
            moved_class_symbols,
            destination_path=destination_table.file_path,
        )
        edits: list[ModuleImportMutation] = []
        for anchor, anchor_module in zip(anchors, anchor_modules, strict=True):
            anchor_table = ModuleSymbolTable.indexed(context, anchor)
            if _table_runtime_imports_module(anchor_table, dest_module, import_graph):
                continue
            cycle = import_graph.runtime_cycle_for_added_edge(
                anchor_module,
                dest_module,
                added_runtime_import_sources=(
                    ((dest_module, destination_runtime_import_sources),)
                    if destination_runtime_import_sources
                    else ()
                ),
                retained_runtime_import_sources=(
                    (source_module, source_retained_import_sources),
                ),
            )
            if cycle is not None:
                raise NeedsInput(
                    f"registration anchor `{anchor_module}` importing `{dest_module}` "
                    f"creates a top-level import cycle: {' -> '.join(cycle)}",
                    NeededInput.SOURCE_CHANGE,
                )
            if _RunOnlyImports.of(
                context.parsed_module_for_source_path(anchor), anchor, source_module
            ).statements:
                continue
            edits.append(
                ModuleImportMutation.from_source(
                    file_path=anchor,
                    import_source=_registration_import_source(
                        dest_module,
                        target_explicit_names=anchor_table.explicit_names,
                    ),
                    scope=ModuleImportScope.RUNTIME,
                    rationale=rationale
                    or (
                        f"Registration anchor {anchor_module!r} loads {dest_module!r}, "
                        "whose declarations register at import."
                    ),
                )
            )
        return tuple(edits)


def _source_runtime_imports_destination(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    destination_table: ModuleSymbolTable,
    selection: SourceTopLevelSymbolMoveSelection,
    *,
    moved_names: frozenset[str],
    kept_reexports: frozenset[str],
    registration_wiring: type[DestinationRegistrationWiring] = NoDestinationRegistrationWiring,
    destination_is_new: bool = False,
) -> bool:
    if moved_names & kept_reexports:
        return True
    if source_table.referenced_names_excluding(moved_names, moved_names) & moved_names:
        return True
    dest_module_name = context.module_import_graph.module_name_for_file_path(
        destination_table.file_path
    )
    if dest_module_name:
        if registration_wiring.satisfies_source_runtime_import(
            context=context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=destination_is_new,
        ):
            return True
        if _table_runtime_imports_module(
            source_table,
            dest_module_name,
            context.module_import_graph,
        ):
            return True
        if "." in dest_module_name:
            dest_pkg = dest_module_name.rpartition(".")[0]
            if _package_init_runtime_imports_module(
                context,
                destination_table.file_path,
                dest_module_name,
            ) and _source_runtime_imports_package(context, source_table, dest_pkg):
                return True
    moved_stmt_ids = {
        id(stmt)
        for decl in selection.declarations
        for stmt in decl.statements
    }
    remaining_statements = tuple(
        stmt
        for stmt in source_table.module.body
        if id(stmt) not in moved_stmt_ids
        and not isinstance(stmt, (ast.Import, ast.ImportFrom))
    )
    if not remaining_statements:
        return False
    remaining_deps = DeclarationDependencyProjection.from_declarations(remaining_statements)
    return bool(remaining_deps.names & moved_names)


def _left_behind_registered_source_subclasses(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    source_module: ParsedModule,
    destination_table: ModuleSymbolTable,
    moved_class_defs_by_symbol: Mapping[str, ast.ClassDef],
    *,
    registration_wiring: type[DestinationRegistrationWiring] = NoDestinationRegistrationWiring,
    registration_anchors: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Unmoved subclasses in `source_table` of a moved registering class whose
    registration would stop running when callers import the moved root from `dest`.
    A declared registration anchor loads the source, so it leaves none behind."""

    dest_module_name = context.module_import_graph.module_name_for_file_path(
        destination_table.file_path
    )
    if registration_anchors or _table_runtime_imports_module(
        destination_table,
        source_module.module_name,
        context.module_import_graph,
    ):
        return ()
    if dest_module_name and registration_wiring.wires_left_behind_source_subclasses(
        source_table=source_table,
        destination_table=destination_table,
        source_module_name=source_module.module_name,
        dest_module_name=dest_module_name,
    ):
        return ()
    dest_pkg = dest_module_name.rpartition(".")[0] if dest_module_name else ""
    if (
        dest_pkg
        and source_module.module_name.rpartition(".")[0] == dest_pkg
        and _package_init_runtime_imports_module(
            context,
            source_table.file_path,
            source_module.module_name,
        )
    ):
        return ()
    class_index = context.required_class_family_index
    left_behind: list[str] = []
    for moved_symbol, class_node in moved_class_defs_by_symbol.items():
        if not (
            _metaclass_declares_registration(context, source_module, class_node)
            or _symbol_declares_registration(context, moved_symbol)
        ):
            continue
        for desc_symbol in sorted(class_index.descendant_symbols(moved_symbol)):
            if desc_symbol in moved_class_defs_by_symbol:
                continue
            desc = class_index.class_for(desc_symbol)
            if desc is None or desc.file_path != source_table.file_path:
                continue
            left_behind.append(
                f"{class_node.name} (leaves registered subclass {desc.qualname} in source)"
            )
    return tuple(left_behind)


def _moved_class_statements(
    selection: SourceTopLevelSymbolMoveSelection,
) -> tuple[ast.ClassDef, ...]:
    return tuple(
        stmt
        for declaration in selection.declarations
        for stmt in declaration.statements
        if isinstance(stmt, ast.ClassDef)
    )


def _stranded_import_side_effect_declarations(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    destination_table: ModuleSymbolTable,
    selection: SourceTopLevelSymbolMoveSelection,
    *,
    moved_names: frozenset[str],
    kept_reexports: frozenset[str],
    registration_wiring: type[DestinationRegistrationWiring] = NoDestinationRegistrationWiring,
    destination_is_new: bool = False,
) -> tuple[str, ...]:
    """Moved top-level declarations whose import-time registration side effects
    would stop running when `source_table` is imported after a partial extract."""

    if not (source_table.declared_names - moved_names):
        return ()
    if _source_runtime_imports_destination(
        context,
        source_table,
        destination_table,
        selection,
        moved_names=moved_names,
        kept_reexports=kept_reexports,
        registration_wiring=registration_wiring,
        destination_is_new=destination_is_new,
    ):
        return ()
    source_module = context.parsed_module_for_source_path(source_table.file_path)
    moved_class_stmts = _moved_class_statements(selection)
    moved_class_defs_by_symbol = {
        f"{source_module.module_name}.{stmt.name}": stmt
        for stmt in moved_class_stmts
    }
    moved_class_names = frozenset(stmt.name for stmt in moved_class_stmts)
    stranded: list[str] = []
    decorated_class_names: set[str] = set()
    for declaration in selection.declarations:
        for stmt in declaration.statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                non_inert = [
                    dec
                    for dec in stmt.decorator_list
                    if not _decorator_is_inert_for_move(context, source_module, dec)
                ]
                if non_inert:
                    stranded.append(f"{stmt.name} (@{ast.unparse(non_inert[0])})")
                    if stmt.name in moved_class_names:
                        decorated_class_names.add(stmt.name)
    for stmt in moved_class_stmts:
        if stmt.name in decorated_class_names:
            continue
        if _class_has_import_time_registration(
            context,
            source_module,
            stmt,
            moved_class_defs_by_symbol=moved_class_defs_by_symbol,
        ) and not _family_walk_registers_destination(
            context, source_table.file_path, stmt.name, destination_table.file_path
        ):
            stranded.append(f"{stmt.name} (import-time class registration)")
    return tuple(stranded)


def _family_walk_registers_destination(
    context: CodemodSelectorContext,
    source_path: str,
    class_name: str,
    destination_path: str,
) -> bool:
    """A moved member whose family (its own class or an ancestor) walks a package that
    reaches the destination registers there with no import the move would have to add."""

    index = context.required_class_family_index
    symbol = index.symbol_for(file_path=source_path, qualname=class_name)
    if symbol is None:
        return False
    return any(
        declared.registry_facts.walk_root.registers_file_without_import(destination_path)
        for family in (symbol, *index.ancestor_symbols(symbol))
        if (declared := index.class_for(family)) is not None
    )


def _moved_selection_is_self_owned_registration_family(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    selection: SourceTopLevelSymbolMoveSelection,
) -> bool:
    """Whether `selection` moves a registering class root together with its subclasses
    and none of the moved classes register into an external registry."""

    source_module = context.parsed_module_for_source_path(source_table.file_path)
    collector = _TopLevelClassCollector()
    for declaration in selection.declarations:
        for stmt in declaration.statements:
            collector.visit(stmt)
    moved_class_stmts = collector.classes
    if not moved_class_stmts:
        return False
    moved_by_symbol = {
        f"{source_module.module_name}.{stmt.name}": stmt for stmt in moved_class_stmts
    }
    saw_registering = False
    for symbol, class_node in moved_by_symbol.items():
        if _metaclass_declares_registration(
            context, source_module, class_node
        ) or _symbol_declares_registration(context, symbol):
            saw_registering = True
            if _class_has_import_time_registration(
                context,
                source_module,
                class_node,
                moved_class_defs_by_symbol=moved_by_symbol,
            ):
                return False
    return saw_registering


def registration_anchor_edits(
    context: CodemodSelectorContext,
    anchors: tuple[str, ...],
    source_table: ModuleSymbolTable,
    *,
    rationale: str,
) -> tuple[ModuleImportMutation, ...]:
    """Each declared registration anchor (a module every importer of the package
    loads, such as its top `__init__.py`) runtime-imports the source, so subclasses
    left there still register once their base moves out."""

    import_graph = context.module_import_graph
    source_module = import_graph.required_module_name_for_file_path(source_table.file_path)
    edits: list[ModuleImportMutation] = []
    for anchor in anchors:
        if anchor not in context.sources_by_file_path:
            raise ValueError(f"Registration anchor {anchor!r} is not in the snapshot")
        anchor_table = ModuleSymbolTable.indexed(context, anchor)
        if _table_runtime_imports_module(anchor_table, source_module, import_graph):
            continue
        anchor_module = import_graph.required_module_name_for_file_path(anchor)
        cycle = import_graph.runtime_cycle_for_added_edge(
            anchor_module, source_module, added_runtime_import_sources=()
        )
        if cycle is not None:
            raise NeedsInput(
                f"registration anchor `{anchor_module}` importing `{source_module}` creates "
                f"a top-level import cycle: {' -> '.join(cycle)}",
                NeededInput.SOURCE_CHANGE,
            )
        edits.append(
            ModuleImportMutation.from_source(
                file_path=anchor,
                import_source=f"import {source_module}",
                scope=ModuleImportScope.RUNTIME,
                rationale=rationale
                or f"Registration anchor {anchor_module!r} loads {source_module!r}.",
            )
        )
    return tuple(edits)
