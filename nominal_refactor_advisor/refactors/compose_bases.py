"""Name a subset of bases several classes list as one composite class.

`class A(X, Y, Z, P)` and `class B(X, Y, Z)` both spell the bundle `X, Y, Z`.
`ComposeBasesOperation` declares `class Composite(X, Y, Z)` once, moves it to the
named module when that is another one, and puts `Composite` in each class's base
list in the bundle's place, as three proved steps on the source each previous
step leaves (`in_order_edits`).

The composite declares nothing, so a class looks every name up exactly as before
when its C3 order without `Composite` is its old order. Each class takes the
first slot in its base list that keeps that order for it and every descendant;
when no slot does, the refusal names, for each slot C3 allows, the member whose
owner would change, or the order that would. Creating the composite runs its
bases' creation code once more, so a bundle whose ancestry declares
`__init_subclass__` or a metaclass other than `ABCMeta` refuses; a class whose
creation code reads its own bases refuses (`ClassCreationProof.dropping`,
`BasesReaders`), as dropping a restated base does.
"""

from __future__ import annotations

import ast
from abc import ABC, ABCMeta, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Self

from metaclass_registry.declared_family import DeclaredFamily, FamilyMeta

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.foreign_family import ImportFromStatement
from nominal_refactor_advisor.class_creation_store import (
    ABSTRACT_HOOKS_META,
    module_callees,
    unwrap_cast,
)
from nominal_refactor_advisor.class_mro import NativeMroBase
from nominal_refactor_advisor.class_symbols import referenced_bases
from nominal_refactor_advisor.codemod_authority_claims import (
    ast_target_authority_claim_from_target,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    EmptyDefaultStringPayloadValueCodec,
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.refactors.class_attribute_reads import GlobalTypeVariableSources
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.adopt_mixin import MemberResolver
from nominal_refactor_advisor.refactors.class_attribute_reads import BasesReaders
from nominal_refactor_advisor.refactors.class_creation import ClassCreationProof
from nominal_refactor_advisor.refactors.module_move import (
    RelocateSymbolsToModuleOperation,
    RelocateSymbolsToNewModuleOperation,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    MixinCreation,
    OverlapClass,
    RelocationStep,
    in_order_edits,
    in_order_states,
    obsolete_import_edits,
    owner_import,
    relocation_to,
    require_declared_before,
    require_static_c3,
)
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind

_ABC_META = f"{ABCMeta.__module__}.{ABCMeta.__name__}"
_INERT_COMPOSITE_METACLASSES: frozenset[str] = frozenset({_ABC_META, ABSTRACT_HOOKS_META})


@dataclass(frozen=True)
class ListedBases:
    """One class's written bases, each with the symbol it resolves to."""

    owner: OverlapClass
    nodes: tuple[ast.expr, ...]
    symbols: tuple[str, ...]
    implicit: tuple[str, ...]
    """Bases creation adds after the written ones."""

    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, owner: OverlapClass) -> Self:
        node = owner.node
        if len(tuple(referenced_bases(node))) != len(node.bases):
            raise NeedsInput(f"`{owner.qualname}` has a computed base", NeededInput.SOURCE_CHANGE)
        listed = snapshot.class_overlap_verdicts.bases(owner.symbol)
        written = len(node.bases)
        return cls(owner, tuple(node.bases), listed[:written], listed[written:])

    def bundle_order(self, bundle: frozenset[str]) -> tuple[str, ...]:
        missing = sorted(bundle - frozenset(self.symbols))
        if missing:
            if "typing.Generic" in missing and "typing.Generic" in self.implicit:
                raise NeedsInput(
                    f"`{self.owner.qualname}` inherits `typing.Generic` implicitly from PEP 695 "
                    "type parameters, not its direct base list; omit `typing.Generic` from `--bases`",
                    NeededInput.OPERATION,
                )
            raise NeedsInput(
                f"`{self.owner.qualname}` does not list {missing} as direct bases",
                NeededInput.SOURCE_CHANGE,
            )
        return tuple(symbol for symbol in self.symbols if symbol in bundle)

    def bundle_type_args(self, bundle: frozenset[str]) -> tuple[tuple[str, str], ...]:
        """Normalized `(symbol, subscript_ast)` pairs for each base in `bundle`."""
        pairs: list[tuple[str, str]] = []
        for node, symbol in zip(self.nodes, self.symbols, strict=True):
            if symbol not in bundle:
                continue
            match node:
                case ast.Subscript(slice=slice_node):
                    pairs.append((symbol, ast.unparse(slice_node)))
                case _:
                    pairs.append((symbol, ""))
        return tuple(pairs)

    def bundle_argument_nodes(
        self, bundle: frozenset[str]
    ) -> dict[str, tuple[ast.expr, ...]]:
        """Written argument nodes, retaining the scope where each base appears."""
        arguments: dict[str, tuple[ast.expr, ...]] = {}
        for node, symbol in zip(self.nodes, self.symbols, strict=True):
            if symbol not in bundle:
                continue
            match node:
                case ast.Subscript(slice=ast.Tuple(elts=items)):
                    arguments[symbol] = tuple(items)
                case ast.Subscript(slice=argument):
                    arguments[symbol] = (argument,)
                case _:
                    arguments[symbol] = ()
        return arguments

    def bundle_local_type_param_refs(self, bundle: frozenset[str]) -> tuple[str, ...]:
        """Class-level PEP 695 type parameters referenced inside composed base subscripts."""
        local_params: set[str] = set()
        for tp in self.owner.node.type_params:
            match tp:
                case ast.TypeVar(name=name) | ast.ParamSpec(name=name) | ast.TypeVarTuple(name=name):
                    local_params.add(name)
        if not local_params:
            return ()
        used: list[str] = []
        for node, symbol in zip(self.nodes, self.symbols, strict=True):
            if symbol not in bundle:
                continue
            match node:
                case ast.Subscript(slice=slice_node):
                    for child in ast.walk(slice_node):
                        match child:
                            case ast.Name(id=ident) if ident in local_params and ident not in used:
                                used.append(ident)
        return tuple(used)

    def kept(self, bundle: frozenset[str]) -> tuple[int, ...]:
        return tuple(index for index, symbol in enumerate(self.symbols) if symbol not in bundle)

    def slots(self, bundle: frozenset[str]) -> tuple[int, ...]:
        """Where the composite can stand among the kept bases: where the bundle's
        first base stood first, then every other slot."""

        kept = self.kept(bundle)
        first = sum(1 for index in kept if index < self.symbols.index(self.bundle_order(bundle)[0]))
        return (first, *(slot for slot in range(len(kept) + 1) if slot != first))


def _explicit_metaclass_identity(owner: OverlapClass) -> str:
    """Resolved metaclass identity when `owner` spells an explicit `metaclass=...` keyword."""
    meta_kw = next((kw for kw in owner.node.keywords if kw.arg == "metaclass"), None)
    if meta_kw is None:
        return ""
    if owner.facts.metaclass_names:
        return owner.facts.metaclass_names[0]
    return ast.unparse(meta_kw.value)


def _explicit_metaclass_keyword_text(
    snapshot: CodemodSourceSnapshot, owner: OverlapClass
) -> str:
    """Exact `metaclass=...` keyword text as `owner`'s class header spells it, or `""`."""
    meta_kw = next((kw for kw in owner.node.keywords if kw.arg == "metaclass"), None)
    if meta_kw is None:
        return ""
    source = snapshot.sources_by_file_path[owner.file_path]
    return f"metaclass={ClassHeaderSpanSourceAuthority.item_source_in(source, meta_kw.value)}"


def _dotted_name_parts(expr: ast.expr) -> tuple[str, ...]:
    parts: list[str] = []
    cur: ast.expr = expr
    while True:
        match cur:
            case ast.Name(id=ident):
                parts.append(ident)
                parts.reverse()
                return tuple(parts)
            case ast.Attribute(value=inner, attr=attr):
                parts.append(attr)
                cur = inner
            case _:
                return ()


@dataclass(frozen=True, slots=True)
class DirectBaseIntrospectionSite(ABC):
    """One `B in ...__bases__` membership test or non-recursive `B.__subclasses__()` call."""

    lineno: int
    snippet: str
    reason: str

    @abstractmethod
    def matched_bundle_symbols(
        self,
        *,
        readers: BasesReaders,
        parsed: ParsedModule,
        bundle: frozenset[str],
        lineage_by_base: Mapping[str, frozenset[str]],
    ) -> tuple[str, ...]: ...

    @abstractmethod
    def record_query_targets(
        self,
        *,
        resolve_parts: Callable[[tuple[str, ...]], str | None],
        probed: set[str],
        cls_probed_roots: set[str],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ExplicitTargetIntrospectionSite(DirectBaseIntrospectionSite):
    """Direct introspection naming a class expression (`FamilyScan in owner.__bases__`)."""

    target_expr: ast.expr
    target_parts: tuple[str, ...]

    def matched_bundle_symbols(
        self,
        *,
        readers: BasesReaders,
        parsed: ParsedModule,
        bundle: frozenset[str],
        lineage_by_base: Mapping[str, frozenset[str]],
    ) -> tuple[str, ...]:
        del lineage_by_base
        resolved = readers.named(parsed, self.target_expr)
        if resolved is not None and resolved in bundle:
            return (resolved,)
        return ()

    def record_query_targets(
        self,
        *,
        resolve_parts: Callable[[tuple[str, ...]], str | None],
        probed: set[str],
        cls_probed_roots: set[str],
    ) -> None:
        del cls_probed_roots
        fqn = resolve_parts(self.target_parts)
        if fqn is not None:
            probed.add(fqn)


@dataclass(frozen=True, slots=True)
class EnclosingClassIntrospectionSite(DirectBaseIntrospectionSite):
    """Direct introspection via a `@classmethod` receiver (`cls.__subclasses__()`)."""

    enclosing_class: str

    def matched_bundle_symbols(
        self,
        *,
        readers: BasesReaders,
        parsed: ParsedModule,
        bundle: frozenset[str],
        lineage_by_base: Mapping[str, frozenset[str]],
    ) -> tuple[str, ...]:
        del readers, parsed, bundle
        return tuple(
            sym for sym, lineage in lineage_by_base.items() if self.enclosing_class in lineage
        )

    def record_query_targets(
        self,
        *,
        resolve_parts: Callable[[tuple[str, ...]], str | None],
        probed: set[str],
        cls_probed_roots: set[str],
    ) -> None:
        del resolve_parts, probed
        cls_probed_roots.add(self.enclosing_class)


class _DirectBaseIntrospectionCollector(ast.NodeVisitor):
    """Collect direct `__bases__` membership checks and non-recursive `__subclasses__()` calls."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self._class_stack: list[str] = []
        self._classmethod_cls_param = ""
        self._current_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        self._recursive_subclasses_fn: bool | None = None
        self.sites: list[DirectBaseIntrospectionSite] = []

    def _in_recursive_subclasses_fn(self) -> bool:
        if self._recursive_subclasses_fn is None:
            fn = self._current_fn
            self._recursive_subclasses_fn = (
                False if fn is None else self._function_is_recursive_subclasses_walker(fn)
            )
        return self._recursive_subclasses_fn

    @staticmethod
    def _function_is_recursive_subclasses_walker(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> bool:
        subclasses_calls = 0
        calls_self_name = False
        while_walks_subclasses = False
        for child in ast.walk(node):
            match child:
                case ast.Call(func=ast.Attribute(attr="__subclasses__")):
                    subclasses_calls += 1
                case ast.Call(func=ast.Attribute(attr=attr_name)) if attr_name == node.name:
                    calls_self_name = True
                case ast.Call(func=ast.Name(id=fn_name)) if fn_name == node.name:
                    calls_self_name = True
                case ast.While(body=loop_body):
                    for stmt in loop_body:
                        for sub in ast.walk(stmt):
                            match sub:
                                case ast.Call(func=ast.Attribute(attr="__subclasses__")):
                                    while_walks_subclasses = True
        if subclasses_calls >= 2:
            return True
        if while_walks_subclasses:
            return True
        return subclasses_calls >= 1 and calls_self_name

    @staticmethod
    def _is_classmethod_def(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        for dec in node.decorator_list:
            match dec:
                case ast.Name(id="classmethod"):
                    return True
        return False

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        prev_cls_param = self._classmethod_cls_param
        prev_fn = self._current_fn
        prev_recursive = self._recursive_subclasses_fn
        self._classmethod_cls_param = ""
        if self._class_stack and self._is_classmethod_def(node):
            if node.args.args:
                self._classmethod_cls_param = node.args.args[0].arg
        self._current_fn = node
        self._recursive_subclasses_fn = None
        try:
            self.generic_visit(node)
        finally:
            self._classmethod_cls_param = prev_cls_param
            self._current_fn = prev_fn
            self._recursive_subclasses_fn = prev_recursive

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_fn(node)

    def _record_target(
        self,
        expr: ast.expr,
        lineno: int,
        node: ast.AST,
        reason: str,
    ) -> None:
        parts = _dotted_name_parts(expr)
        if not parts:
            return
        snippet = ast.unparse(node)
        if len(parts) == 1 and parts[0] == self._classmethod_cls_param:
            enclosing = f"{self._module_name}.{'.'.join(self._class_stack)}"
            self.sites.append(
                EnclosingClassIntrospectionSite(lineno, snippet, reason, enclosing)
            )
            return
        self.sites.append(
            ExplicitTargetIntrospectionSite(lineno, snippet, reason, expr, parts)
        )

    def visit_Compare(self, node: ast.Compare) -> None:
        match node:
            case ast.Compare(
                left=tested,
                ops=[ast.In() | ast.NotIn()],
                comparators=[ast.Attribute(attr="__bases__")],
            ):
                self._record_target(
                    tested, node.lineno, node, "checks direct `__bases__` membership"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        match node:
            case ast.Call(func=ast.Attribute(value=recv, attr="__subclasses__")):
                if not self._in_recursive_subclasses_fn():
                    self._record_target(
                        recv, node.lineno, node, "enumerates direct `__subclasses__()`"
                    )
        self.generic_visit(node)


def collect_direct_base_introspection_sites(
    tree: ast.AST,
    *,
    module_name: str,
) -> tuple[DirectBaseIntrospectionSite, ...]:
    """Return direct `__bases__` membership checks and non-recursive `__subclasses__()` calls."""
    collector = _DirectBaseIntrospectionCollector(module_name)
    collector.visit(tree)
    return tuple(collector.sites)


def _snapshot_direct_base_introspection_sites(
    snapshot: CodemodSourceSnapshot,
) -> tuple[tuple[ParsedModule, tuple[DirectBaseIntrospectionSite, ...]], ...]:
    """Cached repository-wide `__bases__`/`__subclasses__` introspection sites for one snapshot."""
    return snapshot.retained_operation_derivation(
        (_DirectBaseIntrospectionCollector, "snapshot_sites"),
        lambda: tuple(
            (
                parsed,
                collect_direct_base_introspection_sites(
                    parsed.module, module_name=parsed.module_name
                ),
            )
            for parsed in snapshot.parsed_modules
            if "__bases__" in parsed.source or "__subclasses__" in parsed.source
        ),
    )


def _direct_base_introspection_refusals(
    snapshot: CodemodSourceSnapshot,
    bundle: frozenset[str],
) -> list[NeedsInput]:
    """Refuse composing any base probed via `B in ...__bases__` or non-recursive `B.__subclasses__()`."""
    readers = BasesReaders(snapshot)
    verdicts = snapshot.class_overlap_verdicts
    lineage_by_base: dict[str, frozenset[str]] = {}
    for sym in bundle:
        try:
            lineage_by_base[sym] = frozenset(verdicts.linearized(sym))
        except (ValueError, NeedsInput):
            lineage_by_base[sym] = frozenset((sym,))

    refusals: list[NeedsInput] = []
    seen_keys: set[tuple[str, int, str]] = set()
    for parsed, sites in _snapshot_direct_base_introspection_sites(snapshot):
        for site in sites:
            for sym in site.matched_bundle_symbols(
                readers=readers,
                parsed=parsed,
                bundle=bundle,
                lineage_by_base=lineage_by_base,
            ):
                key = (parsed.file_path, site.lineno, sym)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                base_name = sym.rpartition(".")[2]
                refusals.append(
                    NeedsInput(
                        f"{parsed.file_path}:{site.lineno} `{site.snippet}` {site.reason} for "
                        f"`{base_name}`; composing `{base_name}` into a composite base would "
                        "hijack or replace its direct subclasses",
                        NeededInput.PROOF,
                    )
                )
    return refusals


@dataclass(frozen=True)
class CompositeGlobalParameter:
    """An existing module-level TypeVar, never a copied constraint declaration."""

    symbol: str
    module: ParsedModule

    @property
    def name(self) -> str:
        return self.symbol.rpartition(".")[2]


@dataclass(frozen=True)
class CompositeGenericLayout:
    """Explicit base positions and the original global parameters they can forward."""

    base_parameters: tuple[tuple[str, tuple[str, ...]], ...]
    parameters: tuple[CompositeGlobalParameter, ...]

    @classmethod
    def of(
        cls, snapshot: CodemodSourceSnapshot, listed: ListedBases, bundle: frozenset[str]
    ) -> Self:
        return snapshot.retained_operation_derivation(
            (cls._derive, listed.owner.symbol, tuple(sorted(bundle))),
            lambda: cls._derive(snapshot, listed, bundle),
        )

    @classmethod
    def _derive(
        cls, snapshot: CodemodSourceSnapshot, listed: ListedBases, bundle: frozenset[str]
    ) -> Self:
        typing = DeclaredReceiverTyping.from_modules(snapshot.module_set)
        modules = {module.module_name: module for module in snapshot.module_set}
        parameters: dict[str, CompositeGlobalParameter] = {}
        rows: list[tuple[str, tuple[str, ...]]] = []
        arguments = listed.bundle_argument_nodes(bundle)
        for symbol in listed.bundle_order(bundle):
            written = arguments[symbol]
            declared = typing.type_parameters(symbol) if written else ()
            if len(written) != len(declared):
                raise NeedsInput(
                    f"`{symbol}` needs a proved fixed argument arity for generic composition",
                    NeededInput.PROOF,
                )
            rows.append((symbol, declared))
            for parameter in declared:
                if parameter in parameters:
                    continue
                module_name, _dot, name = parameter.rpartition(".")
                module = modules.get(module_name)
                if module is None:
                    raise NeedsInput(
                        f"The defining module of parameter `{parameter}` is outside the source snapshot",
                        NeededInput.PROOF,
                    )
                definitions = module.fact(GlobalTypeVariableSources).bindings.get(name, ())
                if len(definitions) != 1:
                    raise NeedsInput(
                        f"`{parameter}` needs one proved global TypeVar declaration",
                        NeededInput.PROOF,
                    )
                match definitions[0]:
                    case ast.Assign(targets=[ast.Name(id=target)], value=ast.Call(func=callee)):
                        constructor = _dotted_name_parts(callee) if target == name else ()
                    case ast.AnnAssign(target=ast.Name(id=target), value=ast.Call(func=callee)):
                        constructor = _dotted_name_parts(callee) if target == name else ()
                    case _:
                        constructor = ()
                if not constructor or typing.qualified(module_name, constructor) != "typing.TypeVar":
                    raise NeedsInput(
                        f"`{parameter}` is not a proved global plain TypeVar; its constraints cannot be copied",
                        NeededInput.PROOF,
                    )
                parameters[parameter] = CompositeGlobalParameter(parameter, module)
        names = [parameter.name for parameter in parameters.values()]
        if not parameters or len(set(names)) != len(names):
            raise NeedsInput(
                "Generic composition needs distinct, proved global parameter bindings",
                NeededInput.PROOF,
            )
        layout = cls(tuple(rows), tuple(parameters.values()))
        layout.arguments_for(listed, bundle)
        return layout

    def arguments_for(self, listed: ListedBases, bundle: frozenset[str]) -> Mapping[str, str]:
        """Keep each source reference in its original class-header scope."""
        arguments = listed.bundle_argument_nodes(bundle)
        bindings: dict[str, str] = {}
        for symbol, parameters in self.base_parameters:
            written = arguments[symbol]
            if len(written) != len(parameters):
                raise NeedsInput(
                    f"`{listed.owner.qualname}` has a different bare/parameterized shape for `{symbol}`",
                    NeededInput.SOURCE_CHANGE,
                )
            for parameter, argument in zip(parameters, written, strict=True):
                if not isinstance(argument, ast.Name):
                    raise NeedsInput(
                        f"`{listed.owner.qualname}` needs a proved plain reference for `{parameter}`",
                        NeededInput.PROOF,
                    )
                if bindings.setdefault(parameter, argument.id) != argument.id:
                    raise NeedsInput(
                        f"`{listed.owner.qualname}` binds shared parameter `{parameter}` differently",
                        NeededInput.SOURCE_CHANGE,
                    )
        return bindings

    def base_spellings(self, listed: ListedBases, source: str) -> tuple[str, ...]:
        nodes = dict(zip(listed.symbols, listed.nodes, strict=True))
        spellings: list[str] = []
        for symbol, parameters in self.base_parameters:
            node = nodes[symbol]
            if parameters:
                if not isinstance(node, ast.Subscript):
                    raise NeedsInput("A parameterized base lost its source subscript", NeededInput.PROOF)
                base = ClassHeaderSpanSourceAuthority.item_source_in(source, node.value)
                names = (parameter.rpartition(".")[2] for parameter in parameters)
                spellings.append(f"{base}[{', '.join(names)}]")
            else:
                spellings.append(ClassHeaderSpanSourceAuthority.item_source_in(source, node))
        return tuple(spellings)

    def import_edits(
        self, snapshot: CodemodSourceSnapshot, anchor: OverlapClass, composite_name: str
    ) -> tuple[NominalSourceEdit, ...]:
        typing = DeclaredReceiverTyping.from_modules(snapshot.module_set)
        module = snapshot.parsed_module_for_source_path(anchor.file_path)
        bound = frozenset(module.fact(GlobalTypeVariableSources).bindings)
        edits: list[NominalSourceEdit] = []
        for parameter in self.parameters:
            if parameter.name == composite_name:
                raise NeedsInput("The composite would shadow its own parameter", NeededInput.SOURCE_CHANGE)
            if typing.qualified(module.module_name, (parameter.name,)) == parameter.symbol:
                continue
            if parameter.name in bound:
                raise NeedsInput(
                    f"`{parameter.name}` is already bound differently in `{module.module_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            introduced = snapshot.module_import_graph.introduced_external_roots(
                importing_file_path=anchor.file_path, imported_file_path=str(parameter.module.path)
            )
            if introduced:
                raise NeedsInput(
                    f"Importing `{parameter.symbol}` would introduce dependencies {introduced!r}",
                    NeededInput.SOURCE_CHANGE,
                )
            edits.append(
                ModuleImportMutation.from_source(
                    file_path=anchor.file_path,
                    import_source=snapshot.module_import_graph.required_import_source(
                        importing_file_path=anchor.file_path,
                        imported_file_path=str(parameter.module.path),
                        imported_name=parameter.name,
                    ),
                    rationale=f"Reuse `{parameter.symbol}` without restating its constraints.",
                )
            )
        return tuple(edits)


@dataclass(frozen=True)
class BaseBundle:
    """Bases every source class lists, in the one order they all list them."""

    sources: tuple[OverlapClass, ...]
    order: tuple[str, ...]

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        sources: tuple[SourceRewriteTarget, ...],
        bases: tuple[str, ...],
    ) -> BaseBundle:
        classes = tuple(OverlapClass.require(snapshot, source) for source in sources)
        if len({each.symbol for each in classes}) < 2 or len(set(bases)) < 2:
            raise NeedsInput(
                "compose-bases needs at least two --from classes and two --bases",
                NeededInput.OPERATION,
            )
        bundle = frozenset(bases)
        listed_by_class = tuple(ListedBases.of(snapshot, each) for each in classes)
        orders = tuple(listed.bundle_order(bundle) for listed in listed_by_class)
        NeedsInput.refuse_all(
            [
                NeedsInput(
                    f"`{each.qualname}` lists {list(order)} but `{classes[0].qualname}` lists "
                    f"{list(orders[0])}: no one composite order keeps both classes' MROs",
                    NeededInput.SOURCE_CHANGE,
                )
                for each, order in zip(classes, orders)
                if order != orders[0]
            ]
        )
        type_args_by_class = tuple(listed.bundle_type_args(bundle) for listed in listed_by_class)
        anchor_args = type_args_by_class[0]
        generic_refusals: list[NeedsInput] = []
        for each, args in zip(classes, type_args_by_class):
            if args == anchor_args and each.symbol != classes[0].symbol:
                for symbol, argument in args:
                    if not argument:
                        continue
                    typing = DeclaredReceiverTyping.from_modules(snapshot.module_set)
                    if typing.generic_arguments(each.symbol, symbol) != typing.generic_arguments(
                        classes[0].symbol, symbol
                    ):
                        generic_refusals.append(
                            NeedsInput(
                                f"`{each.qualname}` and `{classes[0].qualname}` spell the type "
                                f"arguments of `{symbol}` identically but resolve different "
                                "bindings; a non-generic composite would capture one source's scope",
                                NeededInput.SOURCE_CHANGE,
                            )
                        )
            if args != anchor_args:
                diffs = [
                    f"{sym.rpartition('.')[2]}[{arg}] vs {sym.rpartition('.')[2]}[{ref_arg}]"
                    for (sym, arg), (_ref_sym, ref_arg) in zip(args, anchor_args, strict=True)
                    if arg != ref_arg
                ]
                generic_refusals.append(
                    NeedsInput(
                        f"`{each.qualname}` parameterizes composed generic base(s) differently "
                        f"from `{classes[0].qualname}` ({', '.join(diffs)}): composing them into "
                        "one non-generic composite would clobber generic type arguments",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        for each, listed in zip(classes, listed_by_class):
            local_refs = listed.bundle_local_type_param_refs(bundle)
            if local_refs:
                generic_refusals.append(
                    NeedsInput(
                        f"`{each.qualname}` uses class type parameter(s) {', '.join(local_refs)} "
                        "inside composed generic base subscript(s); a non-generic composite cannot "
                        "capture class-local type parameters",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        NeedsInput.refuse_all(_direct_base_introspection_refusals(snapshot, bundle))
        if generic_refusals:
            layout = CompositeGenericLayout.of(snapshot, listed_by_class[0], bundle)
            for listed in listed_by_class[1:]:
                layout.arguments_for(listed, bundle)
            return GenericBaseBundle(classes, orders[0])
        return cls(classes, orders[0])

    def declaration_operation_type(self) -> type[DeclareCompositeOperation]:
        """The declaration that preserves this bundle's argument representation."""
        return DeclareCompositeOperation

    def require_inert_creation(
        self, snapshot: CodemodSourceSnapshot, *, composite_name: str = ""
    ) -> None:
        """Creating the composite runs no creation code but `type`'s and `ABCMeta`'s."""

        verdicts = snapshot.class_overlap_verdicts
        lineage = frozenset(symbol for base in self.order for symbol in verdicts.linearized(base))
        resolver = MemberResolver(snapshot)
        creation_keywords = _composite_creation_keywords(snapshot, self.order, lineage)
        composite_mro = tuple(
            dict.fromkeys(symbol for base in self.order for symbol in verdicts.linearized(base))
        )
        direct_bases = frozenset(self.order)
        hooked = sorted(
            symbol
            for symbol in lineage
            if "__init_subclass__" in resolver.own_members(symbol)
            and not _init_subclass_safe_for_empty_composite(
                snapshot,
                resolver,
                symbol,
                direct_bases=direct_bases,
                composite_mro=composite_mro,
                creation_keywords=creation_keywords,
                composite_name=composite_name,
            )
        )
        if hooked:
            raise NeedsInput(
                f"`{hooked[0]}.__init_subclass__` would run for the composite too",
                NeededInput.PROOF,
            )
        anchor = self.sources[0]
        ancestry = tuple(
            indexed
            for symbol in composite_mro
            if NativeMroBase.for_qualified_name(symbol) is None
            and (indexed := verdicts.ancestor(symbol)) is not None
        )
        metaclasses = sorted(
            meta
            for meta in frozenset(
                ClassCreationProof.constructing(snapshot, anchor.facts, ancestry).metaclasses()
            )
            - _INERT_COMPOSITE_METACLASSES
            if not _metaclass_inert_for_empty_composite(
                snapshot,
                meta,
                direct_bases=self.order,
                creation_keywords=creation_keywords,
            )
        )
        if metaclasses:
            raise NeedsInput(
                f"metaclass `{metaclasses[0]}` would create the composite too",
                NeededInput.PROOF,
            )

    @property
    def anchor(self) -> OverlapClass:
        """The earliest source in the first source's module: the composite is
        declared right above it, where every bundle base is bound as it spells it."""

        return min(
            (each for each in self.sources if each.file_path == self.sources[0].file_path),
            key=lambda each: each.header_line,
        )

    def shared_metaclass_keyword(self, snapshot: CodemodSourceSnapshot) -> str:
        """When every source class declares the same explicit `metaclass=...`, return
        the anchor's exact keyword text so the composite inherits that metaclass."""

        unique = frozenset(_explicit_metaclass_identity(each) for each in self.sources)
        if "" in unique or len(unique) != 1:
            return ""
        return _explicit_metaclass_keyword_text(snapshot, self.anchor)


@dataclass(frozen=True, kw_only=True)
class _OverlapClassFamilyOperation(RepositorySourceReprovedOperation):
    """Operation claiming `self.target`'s `OverlapClass` as `CLASS_FAMILY`."""

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return (
            ast_target_authority_claim_from_target(
                OverlapClass.require(context.execution_snapshot(), self.target),
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DeclareCompositeOperation(_OverlapClassFamilyOperation):
    """`class Composite(X, Y, Z)` declared above `target`, spelling each base as
    `target`'s header does; nothing uses it yet, so nothing changes."""

    bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    composite_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    metaclass_keyword: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(), default=""
    )

    def base_spellings(
        self, snapshot: CodemodSourceSnapshot, listed: ListedBases, source: str
    ) -> tuple[str, ...]:
        """Keep the concrete source arguments when no generic declaration is needed."""
        nodes = dict(zip(listed.symbols, listed.nodes, strict=True))
        return tuple(
            ClassHeaderSpanSourceAuthority.item_source_in(source, nodes[symbol])
            for symbol in self.bases
        )

    def parameter_import_edits(
        self, snapshot: CodemodSourceSnapshot, anchor: OverlapClass
    ) -> tuple[NominalSourceEdit, ...]:
        return ()

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        anchor = OverlapClass.require(snapshot, self.target)
        source = snapshot.sources_by_file_path[anchor.file_path]
        bound = frozenset(
            snapshot.parsed_module_for_source_path(anchor.file_path).fact(GlobalTypeVariableSources).bindings
        )
        MixinCreation.require_pickable(self.composite_name, self.docstring, bound, anchor.file_path)
        listed = ListedBases.of(snapshot, anchor)
        spelled = self.base_spellings(snapshot, listed, source)
        first_line = anchor.header_line
        indentation = anchor.header_indentation(source)
        verdicts = snapshot.class_overlap_verdicts
        lineage = frozenset(symbol for base in self.bases for symbol in verdicts.linearized(base))
        creation_keywords = _composite_creation_keywords(snapshot, self.bases, lineage)
        metaclass_items = (self.metaclass_keyword,) if self.metaclass_keyword else ()
        header_items = (
            *spelled,
            *metaclass_items,
            *(f"{keyword}=None" for keyword in creation_keywords),
        )
        return (
            *self.parameter_import_edits(snapshot, anchor),
            SourceInsertion(
                file_path=anchor.file_path,
                insertion_line=first_line,
                inserted_lines=(
                    f"{indentation}class {self.composite_name}({', '.join(header_items)}):\n",
                    f'{indentation}    """{self.docstring}"""\n',
                    "\n\n",
                ),
                rationale=self.rationale_text(
                    f"Declare `{self.composite_name}` composing {', '.join(spelled)}."
                ),
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DeclareGenericCompositeOperation(DeclareCompositeOperation):
    """Declare the bundle using the providers' original global TypeVars."""

    def base_spellings(
        self, snapshot: CodemodSourceSnapshot, listed: ListedBases, source: str
    ) -> tuple[str, ...]:
        layout = CompositeGenericLayout.of(snapshot, listed, frozenset(self.bases))
        return layout.base_spellings(listed, source)

    def parameter_import_edits(
        self, snapshot: CodemodSourceSnapshot, anchor: OverlapClass
    ) -> tuple[NominalSourceEdit, ...]:
        layout = CompositeGenericLayout.of(
            snapshot, ListedBases.of(snapshot, anchor), frozenset(self.bases)
        )
        return layout.import_edits(snapshot, anchor, self.composite_name)


class GenericBaseBundle(BaseBundle):
    """Each source supplies its own arguments to one parameter-preserving composite."""

    def declaration_operation_type(self) -> type[DeclareCompositeOperation]:
        return DeclareGenericCompositeOperation


@dataclass(frozen=True)
class CompositeSlot:
    """Where `composite` stands in one class's bases in the bundle's place, proved
    to leave the class's and each descendant's C3 order as it was."""

    listed: ListedBases
    bundle: frozenset[str]
    composite: str
    items: tuple[str, ...]
    """The class's new written bases, as its header spells them."""

    @classmethod
    def proved(
        cls, snapshot: CodemodSourceSnapshot, owner: OverlapClass, bundle: frozenset[str], composite: OverlapClass
    ) -> Self:
        listed = ListedBases.of(snapshot, owner)
        listed.bundle_order(bundle)
        NeedsInput.refuse_all(_direct_base_introspection_refusals(snapshot, bundle))
        composite_listed = ListedBases.of(snapshot, composite)
        composite_reference = cls._reference(snapshot, listed, composite_listed, bundle)
        verdicts = snapshot.class_overlap_verdicts
        family = (owner.symbol, *sorted(snapshot.required_class_family_index.descendant_symbols(owner.symbol)))
        kept = listed.kept(bundle)
        refusals: list[str] = []
        for slot in listed.slots(bundle):
            symbols = tuple(listed.symbols[index] for index in kept)
            rebased = (*symbols[:slot], composite.symbol, *symbols[slot:], *listed.implicit)
            overrides = {owner.symbol: rebased}
            try:
                changed = tuple(
                    (symbol, before, after)
                    for symbol in family
                    for before, after in (
                        (
                            verdicts.linearized(symbol),
                            tuple(
                                each
                                for each in verdicts.linearized_with(symbol, overrides)
                                if each != composite.symbol
                            ),
                        ),
                    )
                    if before != after
                )
            except NeedsInput as refused:
                refusals.append(f"slot {slot}: {refused}")
                continue
            reason = None if not changed else cls.mro_change_reason(snapshot, changed)
            if reason is None:
                owner_source = snapshot.sources_by_file_path[owner.file_path]
                spelled = tuple(
                    ClassHeaderSpanSourceAuthority.item_source_in(owner_source, listed.nodes[index])
                    for index in kept
                )
                return cls(listed, bundle, composite.symbol, (*spelled[:slot], composite_reference, *spelled[slot:]))
            refusals.append(f"slot {slot}: {reason}")
        raise NeedsInput(
            f"No slot for `{composite.name}` in `{owner.qualname}`'s bases keeps its MRO lookups: "
            + "; ".join(refusals),
            NeededInput.PROOF,
        )

    @classmethod
    def _reference(
        cls,
        snapshot: CodemodSourceSnapshot,
        listed: ListedBases,
        composite_listed: ListedBases,
        bundle: frozenset[str],
    ) -> str:
        """The composite reference, with every required argument proved in its own scope."""
        composite = composite_listed.owner
        composite_type_args = dict(composite_listed.bundle_type_args(bundle))
        if any(composite_type_args.values()):
            typing = DeclaredReceiverTyping.from_modules(snapshot.module_set)
            parameters = typing.type_parameters(composite.symbol)
            if parameters:
                return cls._generic_reference(
                    snapshot, listed, composite_listed, bundle, parameters, typing
                )
        owner_type_args = dict(listed.bundle_type_args(bundle))
        mismatched_generics = [
            f"{symbol.rpartition('.')[2]}[{argument}] vs {symbol.rpartition('.')[2]}[{forwarded}]"
            for symbol, argument in owner_type_args.items()
            if (forwarded := composite_type_args.get(symbol, "")) != argument
        ]
        if mismatched_generics:
            raise NeedsInput(
                f"`{listed.owner.qualname}` parameterizes generic base(s) differently from composite "
                f"`{composite.qualname}` ({', '.join(mismatched_generics)}): rebasing onto "
                f"`{composite.name}` would clobber generic type arguments",
                NeededInput.SOURCE_CHANGE,
            )
        return composite.name

    @staticmethod
    def _require_native_generic_subscription(
        snapshot: CodemodSourceSnapshot, composite: OverlapClass
    ) -> None:
        """A new composite subscription calls only the standard Generic implementation."""
        verdicts = snapshot.class_overlap_verdicts
        require_static_c3(snapshot, composite.facts)
        order = verdicts.linearized(composite.symbol)
        resolver = MemberResolver(snapshot)
        subscription_owner = resolver.answer(
            "__class_getitem__", order, resolver.own_members(composite.symbol)
        )
        if "typing.Generic" not in order or subscription_owner != "typing.Generic":
            raise NeedsInput(
                f"`{composite.qualname}` has no proved standard Generic subscription: "
                f"MRO {list(order)}, subscription owner {subscription_owner!r}",
                NeededInput.PROOF,
            )
        ancestry = tuple(
            indexed
            for symbol in order[1:]
            if NativeMroBase.for_qualified_name(symbol) is None
            and (indexed := verdicts.ancestor(symbol)) is not None
        )
        ClassCreationProof.constructing(
            snapshot, composite.facts, ancestry
        ).require_unmodified_metaclass_lookup(frozenset({"__getitem__", "__class_getitem__"}))

    @classmethod
    def _generic_reference(
        cls,
        snapshot: CodemodSourceSnapshot,
        listed: ListedBases,
        composite_listed: ListedBases,
        bundle: frozenset[str],
        parameters: tuple[str, ...],
        typing: DeclaredReceiverTyping,
    ) -> str:
        """Bind an empty composite that forwards the providers' original global parameters."""
        composite = composite_listed.owner
        if composite.node.type_params or any(
            not isinstance(statement, ast.Pass)
            and not (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            )
            for statement in composite.node.body
        ):
            raise NeedsInput(
                f"`{composite.qualname}` must be an empty composite forwarding existing parameters",
                NeededInput.PROOF,
            )
        if composite.name in LEXICAL_SCOPE_BINDING_AUTHORITY.type_parameter_names(listed.owner.node):
            raise NeedsInput(
                f"`{composite.name}` would be shadowed by a class-local type parameter",
                NeededInput.SOURCE_CHANGE,
            )
        original_arguments = listed.bundle_argument_nodes(bundle)
        forwarded_arguments = composite_listed.bundle_argument_nodes(bundle)
        module = snapshot.parsed_module_for_source_path(composite.file_path).module_name
        bindings: dict[str, str] = {}
        for symbol in sorted(bundle):
            original = original_arguments[symbol]
            forwarded = forwarded_arguments[symbol]
            declared = typing.type_parameters(symbol)
            if len(original) != len(forwarded) or (forwarded and len(forwarded) != len(declared)):
                raise NeedsInput(
                    f"`{symbol}` has incompatible explicit argument arity in the source and composite",
                    NeededInput.SOURCE_CHANGE,
                )
            for parameter, argument, source_argument in zip(declared, forwarded, original):
                if not isinstance(argument, ast.Name) or not isinstance(source_argument, ast.Name):
                    raise NeedsInput(
                        "Generic composite forwarding needs proved plain argument references",
                        NeededInput.PROOF,
                    )
                if (
                    parameter not in parameters
                    or typing.qualified(module, (argument.id,)) != parameter
                ):
                    raise NeedsInput(
                        f"`{composite.qualname}` does not forward `{parameter}` unchanged",
                        NeededInput.PROOF,
                    )
                if bindings.setdefault(parameter, source_argument.id) != source_argument.id:
                    raise NeedsInput(
                        f"`{listed.owner.qualname}` binds shared parameter `{parameter}` differently",
                        NeededInput.SOURCE_CHANGE,
                    )
        if set(bindings) != set(parameters):
            raise NeedsInput(
                f"Not every parameter of `{composite.qualname}` has a proved source binding",
                NeededInput.PROOF,
            )
        cls._require_native_generic_subscription(snapshot, composite)
        return f"{composite.name}[{', '.join(bindings[parameter] for parameter in parameters)}]"

    @staticmethod
    def _is_order_independent_mro_read(
        attr_node: ast.Attribute, parents: dict[ast.AST, ast.AST]
    ) -> bool:
        parent = parents.get(attr_node)
        if isinstance(parent, ast.Compare):
            return (
                len(parent.ops) == 1
                and isinstance(parent.ops[0], ast.In | ast.NotIn)
                and len(parent.comparators) == 1
                and parent.comparators[0] is attr_node
            )
        target, parent = _unwrap_mro_tail_slice(attr_node, parents)
        if isinstance(parent, ast.comprehension) and parent.iter is target:
            comp_owner = parents.get(parent)
            if isinstance(comp_owner, ast.SetComp):
                return True
            if isinstance(comp_owner, ast.GeneratorExp):
                call = parents.get(comp_owner)
                if isinstance(call, ast.Call):
                    match call.func:
                        case ast.Name(id="any" | "all" | "set" | "frozenset" | "sorted"):
                            return True
                        case ast.Attribute(value=ast.Name(id=recv), attr="update" | "union"):
                            if _local_var_initialized_as_set(call, recv, parents):
                                return True
        return False

    @classmethod
    def _is_mro_read_invariant(
        cls,
        attr_node: ast.Attribute,
        parents: dict[ast.AST, ast.AST],
        *,
        snapshot: CodemodSourceSnapshot,
        owner_module: ParsedModule,
        before: tuple[str, ...],
        after: tuple[str, ...],
        swapped: set[str],
        resolver: MemberResolver,
        inert_external: frozenset[str],
    ) -> bool:
        """Whether reading `.__mro__` at `attr_node` yields the identical result under
        `after` as under `before`."""

        if cls._is_order_independent_mro_read(attr_node, parents):
            return True
        if _is_first_own_member_mro_read_invariant(
            attr_node,
            parents,
            snapshot=snapshot,
            before=before,
            after=after,
            swapped=swapped,
            resolver=resolver,
            inert_external=inert_external,
        ):
            return True
        if _is_unique_keyed_dict_mro_read(attr_node, parents):
            return True
        if _is_annotation_matched_mro_loop_invariant(
            attr_node,
            parents,
            snapshot=snapshot,
            before=before,
            after=after,
        ):
            return True
        if _is_subclass_filtered_mro_comp_invariant(
            attr_node,
            parents,
            snapshot=snapshot,
            owner_module=owner_module,
            before=before,
            after=after,
        ):
            return True
        if _is_first_family_member_mro_read_invariant(
            attr_node,
            parents,
            snapshot=snapshot,
            owner_module=owner_module,
            before=before,
            after=after,
        ):
            return True
        return False

    @classmethod
    def _class_body_nodes(cls, class_node: ast.ClassDef) -> tuple[list[ast.AST], dict[ast.AST, ast.AST]]:
        nodes: list[ast.AST] = []
        parents: dict[ast.AST, ast.AST] = {}
        stack: list[ast.AST] = list(class_node.body)
        for stmt in class_node.body:
            parents[stmt] = class_node
        while stack:
            current = stack.pop()
            if isinstance(current, ast.ClassDef):
                continue
            nodes.append(current)
            for child in ast.iter_child_nodes(current):
                parents[child] = current
                stack.append(child)
        return nodes, parents

    @classmethod
    def mro_change_reason(
        cls,
        snapshot: CodemodSourceSnapshot,
        changed: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...],
    ) -> str | None:
        """Return why an MRO order change is observable, or None when semantically equivalent."""

        resolver = MemberResolver(snapshot)
        class_index = snapshot.class_overlap_verdicts.class_index
        inert_external = frozenset({"builtins.object", "abc.ABC", "typing.Generic"})

        def next_owner(tail: tuple[str, ...], attr: str) -> str | None:
            for candidate in tail:
                if class_index.class_for(candidate) is None:
                    if candidate in inert_external:
                        continue
                    return candidate
                if attr in resolver.own_members(candidate):
                    return candidate
            return None

        for symbol, before, after in changed:
            own = resolver.own_members(symbol)
            for member in sorted(resolver.offered_members(before)):
                old, new = resolver.answer(member, before, own), resolver.answer(member, after, own)
                if old != new:
                    return f"`{symbol}.{member}` would be answered by `{new}` instead of `{old}`"
            if set(before) != set(after):
                return f"`{symbol}`'s MRO {list(before)} would become {list(after)}"
            pos_before = {c: i for i, c in enumerate(before)}
            pos_after = {c: i for i, c in enumerate(after)}
            swapped = {
                c
                for i, a in enumerate(before)
                for b in before[i + 1 :]
                if pos_after[a] > pos_after[b]
                for c in (a, b)
            }
            if not swapped:
                continue
            max_swapped_pos = max(pos_before[c] for c in swapped)
            for cls_sym in before:
                if class_index.class_for(cls_sym) is None:
                    if cls_sym in swapped or pos_before[cls_sym] < max_swapped_pos:
                        return f"`{symbol}`'s MRO {list(before)} would become {list(after)}"
                    continue
            if class_index.class_for(symbol) is not None:
                overlap_sym = OverlapClass.for_symbol(snapshot, symbol)
                if overlap_sym.facts.dataclass_declaration is not None:
                    before_dc = tuple(
                        c
                        for c in before
                        if class_index.class_for(c) is not None
                        and OverlapClass.for_symbol(snapshot, c).facts.own_dataclass_field_names
                    )
                    after_dc = tuple(
                        c
                        for c in after
                        if class_index.class_for(c) is not None
                        and OverlapClass.for_symbol(snapshot, c).facts.own_dataclass_field_names
                    )
                    if before_dc != after_dc:
                        return f"`{symbol}`'s dataclass base field order would change"
            for cls_sym in before:
                if class_index.class_for(cls_sym) is None:
                    continue
                overlap_cls = OverlapClass.for_symbol(snapshot, cls_sym)
                owner_module = snapshot.parsed_module_for_source_path(overlap_cls.file_path)
                nodes, parents = cls._class_body_nodes(overlap_cls.node)
                old_tail = before[pos_before[cls_sym] + 1 :]
                new_tail = after[pos_after[cls_sym] + 1 :]
                for node in nodes:
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "super"
                    ):
                        parent = parents.get(node)
                        if not (isinstance(parent, ast.Attribute) and parent.value is node):
                            return f"`{cls_sym}` uses non-attribute `super()` under changed MRO"
                        old_next = next_owner(old_tail, parent.attr)
                        new_next = next_owner(new_tail, parent.attr)
                        if old_next != new_next:
                            return (
                                f"`{cls_sym}`'s `super().{parent.attr}` would resolve to "
                                f"`{new_next}` instead of `{old_next}`"
                            )
                    elif isinstance(node, ast.Attribute):
                        if node.attr == "mro":
                            return f"`{cls_sym}` reads `.mro()` under changed MRO"
                        if node.attr == "__mro__" and not cls._is_mro_read_invariant(
                            node,
                            parents,
                            snapshot=snapshot,
                            owner_module=owner_module,
                            before=before,
                            after=after,
                            swapped=swapped,
                            resolver=resolver,
                            inert_external=inert_external,
                        ):
                            return f"`{cls_sym}` reads `.__mro__` in an order-sensitive way under changed MRO"
        return None

    def require_creation_unchanged(self, snapshot: CodemodSourceSnapshot) -> None:
        """The class's creation code reads no base the composite now supplies."""

        facts = self.listed.owner.facts
        dropped = tuple(symbol for symbol in self.listed.symbols if symbol in self.bundle)
        creation = ClassCreationProof.rebasing(
            snapshot,
            facts,
            require_static_c3(snapshot, facts),
            dropped,
            OverlapClass.for_symbol(snapshot, self.composite).facts,
        )
        creation.require_unchanged()
        BasesReaders(snapshot).require_unread(facts, dropped, creation.installed_packages())


@dataclass(frozen=True, kw_only=True)
class RebaseOntoCompositeOperation(_OverlapClassFamilyOperation):
    """`target` lists `composite` in place of the bundle `bases`, at its proved slot."""

    composite: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        owner = OverlapClass.require(snapshot, self.target)
        composite = OverlapClass.require(snapshot, self.composite)
        require_declared_before(composite, owner)
        slot = CompositeSlot.proved(snapshot, owner, frozenset(self.bases), composite)
        slot.require_creation_unchanged(snapshot)
        rationale = self.rationale_text(
            f"`{owner.qualname}` composes `{composite.name}` in place of its bases "
            + ", ".join(f"`{base.rpartition('.')[2]}`" for base in self.bases)
            + "."
        )
        replaced = tuple(
            node for node, symbol in zip(slot.listed.nodes, slot.listed.symbols) if symbol in slot.bundle
        )
        header = ClassHeaderSpanSourceAuthority.require_rewritable(
            owner.node, snapshot.sources_by_file_path[owner.file_path], owner.qualname
        )
        owner_meta = _explicit_metaclass_identity(owner)
        composite_meta = _explicit_metaclass_identity(composite)
        if owner_meta and owner_meta == composite_meta:
            dropped_meta = tuple(
                kw.value for kw in owner.node.keywords if kw.arg == "metaclass"
            )
            replaced = (*replaced, *dropped_meta)
            kept_keywords = tuple(
                item
                for kw, item in zip(owner.node.keywords, header.keyword_items)
                if kw.arg != "metaclass"
            )
            header_lines = header.with_items(slot.items, kept_keywords)
        else:
            header_lines = header.with_base_items(slot.items)
        header_edits = header.source_edits(
            header_lines, file_path=owner.file_path, rationale=rationale
        )
        import_edits = (
            ()
            if composite.file_path == owner.file_path
            else owner_import(snapshot, composite, owner, rationale).edits()
        )
        return (
            *import_edits,
            *header_edits,
            *obsolete_import_edits(snapshot, owner.file_path, replaced, rationale),
        )


class _CompositePlacement(ABC):
    """Where a newly declared composite class lives before sources rebase onto it."""

    @property
    @abstractmethod
    def destination_path(self) -> str:
        """File path where the composite class resides for rebasing."""

    @property
    @abstractmethod
    def relocation(
        self,
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation | None:
        """The relocation operation when the composite moves to another module."""

    @abstractmethod
    def steps(
        self,
        declaration: DeclareCompositeOperation,
        rebases: tuple[RebaseOntoCompositeOperation, ...],
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        """Ordered codemod steps to declare, optionally relocate, and rebase."""


@dataclass(frozen=True)
class _InPlaceComposite(_CompositePlacement):
    """Composite declared directly in `home_module` without moving."""

    file_path: str

    @property
    def destination_path(self) -> str:
        return self.file_path

    @property
    def relocation(self) -> None:
        return None

    def steps(
        self,
        declaration: DeclareCompositeOperation,
        rebases: tuple[RebaseOntoCompositeOperation, ...],
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        return (declaration, *rebases)


@dataclass(frozen=True)
class _RelocatedComposite(_CompositePlacement):
    """Composite declared beside the anchor and moved into `home_module`."""

    move: RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation

    @property
    def destination_path(self) -> str:
        return self.move.destination_path

    @property
    def relocation(
        self,
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation:
        return self.move

    def steps(
        self,
        declaration: DeclareCompositeOperation,
        rebases: tuple[RebaseOntoCompositeOperation, ...],
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        return (declaration, self.move, *rebases)


@dataclass(frozen=True, kw_only=True)
class ComposeBasesOperation(RelocationStep, RepositorySourceReprovedOperation):
    """Name shared bases once and preserve each source's explicit type arguments.

    Generic bundles reuse the providers' global TypeVars, including their constraints.
    Each source specializes the composite in its original scope. Unsupported argument
    expressions or parameterization shapes need a separate proof. `target` is the first source.
    """

    sources: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    composite_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    home_module: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    partial: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=False)
    """The module the composite is declared in: the first source's own, or
    another one, existing or new, it moves to once declared."""

    def bundle(self, snapshot: CodemodSourceSnapshot) -> BaseBundle:
        return snapshot.retained_operation_derivation(
            (self, ComposeBasesOperation.bundle),
            lambda: BaseBundle.require(snapshot, self.sources, self.bases),
        )

    def declaration(self, snapshot: CodemodSourceSnapshot) -> DeclareCompositeOperation:
        bundle = self.bundle(snapshot)
        anchor = bundle.anchor
        return bundle.declaration_operation_type()(
            target=SourceRewriteTarget.for_symbol(anchor.file_path, anchor.qualname),
            bases=bundle.order,
            composite_name=self.composite_name,
            docstring=self.docstring,
            metaclass_keyword=bundle.shared_metaclass_keyword(snapshot),
        )

    def placement(self, snapshot: CodemodSourceSnapshot) -> _CompositePlacement:
        """Where the declared composite lives: beside the anchor or relocated
        to `home_module`."""

        anchor = self.bundle(snapshot).anchor
        if self.home_module == snapshot.parsed_module_for_source_path(anchor.file_path).module_name:
            return _InPlaceComposite(anchor.file_path)
        declared = SourceRewriteTarget.for_symbol(anchor.file_path, self.composite_name)
        return _RelocatedComposite(
            relocation_to(snapshot, declared, self.home_module, (self.composite_name,))
        )

    def relocation(
        self, snapshot: CodemodSourceSnapshot
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation | None:
        return self.placement(snapshot).relocation

    def relocation_state(self, snapshot: CodemodSourceSnapshot) -> CodemodSourceSnapshot:
        return in_order_states(snapshot, (self.declaration(snapshot),), f"compose-{self.composite_name}")[-1]

    def _execute_full(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        skipped_note: str = "",
    ) -> tuple[NominalSourceEdit, ...]:
        bundle = self.bundle(snapshot)
        bundle.require_inert_creation(snapshot, composite_name=self.composite_name)
        placement = self.placement(snapshot)
        composite = SourceRewriteTarget.for_symbol(
            placement.destination_path,
            self.composite_name,
        )
        rebases = tuple(
            RebaseOntoCompositeOperation(
                target=SourceRewriteTarget.for_symbol(source.file_path, source.qualname),
                composite=composite,
                bases=bundle.order,
            )
            for source in bundle.sources
        )
        base_summary = (
            f"Name the bases {', '.join(base.rpartition('.')[2] for base in bundle.order)} "
            f"once as `{self.composite_name}`."
        )
        return in_order_edits(
            snapshot,
            placement.steps(self.declaration(snapshot), rebases),
            f"compose-{self.composite_name}",
            self.rationale_text(base_summary + skipped_note),
        )

    def _with_subset(
        self, sources: tuple[SourceRewriteTarget, ...]
    ) -> ComposeBasesOperation:
        return replace(self, target=sources[0], sources=sources, partial=False)

    def _execute_partial(
        self,
        snapshot: CodemodSourceSnapshot,
        original_error: NeedsInput,
    ) -> tuple[NominalSourceEdit, ...]:
        bundle_set = frozenset(self.bases)
        if len(bundle_set) < 2:
            raise original_error
        # Bundle-wide introspection refusals fail identically for every subset.
        NeedsInput.refuse_all(_direct_base_introspection_refusals(snapshot, bundle_set))

        # Partition sources by (base_order, generic_type_args) in O(N) instead of O(N^2).
        groups: dict[
            tuple[tuple[str, ...], tuple[tuple[str, str], ...]],
            list[SourceRewriteTarget],
        ] = {}
        skipped: list[tuple[str, str]] = []
        for source in self.sources:
            try:
                overlap = OverlapClass.require(snapshot, source)
                listed = ListedBases.of(snapshot, overlap)
                order = listed.bundle_order(bundle_set)
                local_refs = listed.bundle_local_type_param_refs(bundle_set)
                if local_refs:
                    raise NeedsInput(
                        f"uses class type parameter(s) {', '.join(local_refs)} in composed generic base",
                        NeededInput.SOURCE_CHANGE,
                    )
                type_args = listed.bundle_type_args(bundle_set)
            except NeedsInput as exc:
                skipped.append((source.qualname or str(source), str(exc)))
                continue
            groups.setdefault((order, type_args), []).append(source)

        best_group = max(groups.values(), key=len, default=[])
        if len(best_group) < 2:
            raise original_error
        # Re-check each source in the largest compatible group once against a single simulated composite.
        seed_op = self._with_subset(tuple(best_group[:2]))
        seed_bundle = seed_op.bundle(snapshot)
        seed_bundle.require_inert_creation(snapshot, composite_name=self.composite_name)
        seed_placement = seed_op.placement(snapshot)
        composite = SourceRewriteTarget.for_symbol(
            seed_placement.destination_path,
            self.composite_name,
        )
        post_decl_steps = seed_placement.steps(seed_op.declaration(snapshot), ())
        post_decl_state = in_order_states(
            snapshot, post_decl_steps, f"compose-{self.composite_name}-probe"
        )[-1]
        clean: list[SourceRewriteTarget] = []
        for source in best_group:
            rebase_op = RebaseOntoCompositeOperation(
                target=source,
                composite=composite,
                bases=seed_bundle.order,
            )
            try:
                rebase_op.source_edits_from_snapshot(post_decl_state)
            except NeedsInput as exc:
                skipped.append((source.qualname or str(source), str(exc)))
            else:
                clean.append(source)
        if len(clean) < 2:
            raise original_error
        skipped_note = ""
        if skipped:
            details = "; ".join(f"`{name}` ({reason})" for name, reason in skipped)
            skipped_note = f" Skipped {len(skipped)} blocked source(s): {details}."
        subset_op = self._with_subset(tuple(clean))
        return subset_op._execute_full(snapshot, skipped_note=skipped_note)

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        try:
            return self._execute_full(snapshot)
        except NeedsInput as exc:
            if not self.partial or len(self.sources) < 3:
                raise
            return self._execute_partial(snapshot, exc)

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return tuple(
            ast_target_authority_claim_from_target(source, authority_kind=SemanticAuthorityKind.CLASS_FAMILY)
            for source in self.bundle(context.execution_snapshot()).sources
        )


_SAFE_COMPOSITE_HOOK_CALLS: frozenset[str] = frozenset(
    {
        "all",
        "any",
        "bool",
        "decoded",
        "dict",
        "dir",
        "fromkeys",
        "frozenset",
        "get",
        "getattr",
        "hasattr",
        "isalnum",
        "iscoroutinefunction",
        "isinstance",
        "issubclass",
        "isupper",
        "items",
        "keys",
        "len",
        "list",
        "lower",
        "lstrip",
        "members_with",
        "methodcaller",
        "name",
        "partialmethod",
        "replace",
        "reversed",
        "set",
        "signature",
        "split",
        "startswith",
        "strip",
        "tuple",
        "values",
        "vars",
    }
)
_SAFE_LOCAL_CONTAINER_MUTATORS: frozenset[str] = frozenset(
    {"add", "append", "clear", "extend", "setdefault", "update"}
)
_SAFE_CLASS_DUNDERS: frozenset[str] = frozenset(
    {"__name__", "__qualname__", "__module__", "__mro__", "__bases__", "__dict__", "__doc__"}
)
_CREATION_HOOK_METHOD_NAMES: frozenset[str] = frozenset(
    {"__init_subclass__", "__new__", "__init__"}
)


def _class_def_in_module(module: ParsedModule, qualname: str) -> ast.ClassDef | None:
    body: list[ast.stmt] = module.module.body
    found: ast.ClassDef | None = None
    for part in qualname.split("."):
        found = next(
            (stmt for stmt in body if isinstance(stmt, ast.ClassDef) and stmt.name == part),
            None,
        )
        if found is None:
            return None
        body = found.body
    return found


def _class_def_and_module(
    snapshot: CodemodSourceSnapshot, symbol: str
) -> tuple[ast.ClassDef, ParsedModule] | None:
    verdicts = snapshot.class_overlap_verdicts
    index = verdicts.class_index
    if index.class_for(symbol) is not None:
        owner = OverlapClass.for_symbol(snapshot, symbol)
        return owner.node, snapshot.parsed_module_for_source_path(owner.file_path)
    indexed = verdicts.ancestor(symbol)
    if indexed is not None:
        parsed = InstalledModule.parsed(indexed.module_name)
        if parsed is not None:
            node = _class_def_in_module(parsed, indexed.qualname)
            if node is not None:
                return node, parsed
    module_name, _, class_name = symbol.rpartition(".")
    if not module_name or not class_name:
        return None
    parsed = InstalledModule.parsed(module_name)
    if parsed is None:
        return None
    node = _class_def_in_module(parsed, class_name)
    return None if node is None else (node, parsed)


def _init_subclass_function_def(
    snapshot: CodemodSourceSnapshot, symbol: str
) -> tuple[ast.FunctionDef, ParsedModule] | None:
    located = _class_def_and_module(snapshot, symbol)
    if located is None:
        return None
    class_node, parsed = located
    for stmt in class_node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init_subclass__":
            return stmt, parsed
    return None


def _is_dataclass_class_def(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        match dec:
            case ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"):
                return True
            case ast.Call(func=ast.Name(id="dataclass") | ast.Attribute(attr="dataclass")):
                return True
    return False


def _dataclass_base_has_no_creation_hooks(
    module: ParsedModule,
    base: ast.expr,
    class_defs: Mapping[str, ast.ClassDef],
) -> bool:
    if not isinstance(base, ast.Name):
        return False
    base_cls = class_defs.get(base.id)
    if base_cls is None:
        for stmt in module.module.body:
            match stmt:
                case ast.ImportFrom(level=0, module=str(mod_name), names=aliases):
                    for alias in aliases:
                        if (alias.asname or alias.name) == base.id:
                            imported_mod = InstalledModule.parsed(mod_name)
                            if imported_mod is not None:
                                base_cls = _class_def_in_module(imported_mod, alias.name)
                            break
            if base_cls is not None:
                break
    if base_cls is None:
        return False
    return not any(
        isinstance(member, ast.FunctionDef)
        and member.name in ("__new__", "__post_init__")
        for member in base_cls.body
    )


def _pure_init_class_names(
    module: ParsedModule, *, extra_calls: frozenset[str] = frozenset()
) -> frozenset[str]:
    """Plain classes declared in `module` whose `__init__` (or dataclass default) only binds `self.<attr>`."""

    class_defs = {
        stmt.name: stmt
        for stmt in module.module.body
        if isinstance(stmt, ast.ClassDef)
    }
    pure: set[str] = set()
    for stmt in class_defs.values():
        methods = {
            member.name: member
            for member in stmt.body
            if isinstance(member, ast.FunctionDef)
        }
        if "__new__" in methods:
            continue
        if "__init__" in methods:
            init_fn = methods["__init__"]
            params = init_fn.args.args
            if params and _body_only_binds_receiver_attrs(
                init_fn.body, params[0].arg, extra_calls=extra_calls
            ):
                pure.add(stmt.name)
        elif "__post_init__" not in methods:
            if not stmt.bases:
                pure.add(stmt.name)
            elif _is_dataclass_class_def(stmt) and all(
                _dataclass_base_has_no_creation_hooks(module, base, class_defs)
                for base in stmt.bases
            ):
                pure.add(stmt.name)
    for name, callee in module_callees(module.module.body).items():
        if not callee.binds_receiver:
            continue
        params = callee.function.args.args
        if not params:
            continue
        if _body_only_binds_receiver_attrs(
            callee.function.body, params[0].arg, extra_calls=extra_calls
        ):
            pure.add(name)
    return frozenset(pure)


def _body_only_binds_receiver_attrs(
    body: list[ast.stmt], receiver_name: str, *, extra_calls: frozenset[str] = frozenset()
) -> bool:
    local_containers: set[str] = set()
    for stmt in body:
        match stmt:
            case ast.Pass() | ast.Expr(value=ast.Constant(value=str())):
                continue
            case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=recv), attr=attr)], value=val) if (
                recv == receiver_name and _expr_is_pure_read(val, extra_calls=extra_calls)
            ):
                if _is_fresh_local_container(val):
                    local_containers.add(f"{recv}.{attr}")
                continue
            case ast.AnnAssign(
                target=ast.Attribute(value=ast.Name(id=recv), attr=attr), value=val
            ) if recv == receiver_name and (
                val is None or _expr_is_pure_read(val, extra_calls=extra_calls)
            ):
                if val is not None and _is_fresh_local_container(val):
                    local_containers.add(f"{recv}.{attr}")
                continue
            case ast.For(target=target, iter=iter_expr, body=loop_body, orelse=[]) if (
                _target_is_local_names(target)
                and _expr_is_pure_read(iter_expr, extra_calls=extra_calls)
            ):
                if all(
                    _pure_helper_stmt(
                        s,
                        local_containers=local_containers,
                        allowed_calls=extra_calls,
                        receiver_name=receiver_name,
                    )
                    for s in loop_body
                ):
                    continue
                return False
            case _:
                return False
    return True


def _method_body_is_pure_read(
    method: ast.FunctionDef,
    *,
    allowed_calls: frozenset[str],
    allow_yield: bool = True,
) -> bool:
    """Whether `method` only computes and returns/yields values from reads and local containers."""

    local_containers: set[str] = set()
    params = [a.arg for a in (*method.args.posonlyargs, *method.args.args)]
    receiver_name = params[0] if params else None
    for stmt in method.body:
        if not _pure_helper_stmt(
            stmt,
            local_containers=local_containers,
            allowed_calls=allowed_calls,
            receiver_name=receiver_name,
            allow_yield=allow_yield,
        ):
            return False
    return True


def _dotted_local_container(expr: ast.expr) -> str | None:
    match expr:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=ast.Name(id=recv), attr=attr):
            return f"{recv}.{attr}"
        case ast.Call(
            func=ast.Attribute(value=inner, attr="setdefault"),
        ):
            return _dotted_local_container(inner)
    return None


def _is_fresh_receiver_ctor_call(val: ast.expr, receiver_name: str | None) -> bool:
    if receiver_name is None:
        return False
    match val:
        case ast.Call(func=ast.Name(id=called)) if called == receiver_name:
            return True
    return False


def _is_pure_local_assign_target(target: ast.expr, local_containers: set[str]) -> bool:
    if _target_is_local_names(target):
        return True
    match target:
        case ast.Attribute(value=ast.Name(id=owner)) if owner in local_containers:
            return True
    return False


def _pure_helper_stmt(
    stmt: ast.stmt,
    *,
    local_containers: set[str],
    allowed_calls: frozenset[str],
    receiver_name: str | None = None,
    allow_yield: bool = True,
) -> bool:
    match stmt:
        case ast.Pass() | ast.Break() | ast.Continue() | ast.Expr(value=ast.Constant(value=str())):
            return True
        case ast.Return(value=val):
            return val is None or _expr_is_pure_read(
                val, extra_calls=allowed_calls, allow_yield=allow_yield
            )
        case ast.Expr(value=ast.Yield(value=val) | ast.YieldFrom(value=val)) if allow_yield:
            return val is None or _expr_is_pure_read(
                val, extra_calls=allowed_calls, allow_yield=allow_yield
            )
        case ast.Assign(targets=targets, value=val) if all(
            _is_pure_local_assign_target(t, local_containers) for t in targets
        ) and _expr_is_pure_read(val, extra_calls=allowed_calls, allow_yield=allow_yield):
            if _is_fresh_local_container(val) or _is_fresh_receiver_ctor_call(val, receiver_name):
                for t in targets:
                    if isinstance(t, ast.Name):
                        local_containers.add(t.id)
            return True
        case ast.AnnAssign(target=ast.Name(id=var_name), value=val) if (
            val is None
            or _expr_is_pure_read(val, extra_calls=allowed_calls, allow_yield=allow_yield)
        ):
            if val is not None and _is_fresh_local_container(val):
                local_containers.add(var_name)
            return True
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(value=container_expr, attr=method_name),
                args=args,
                keywords=keywords,
            )
        ) if (
            _dotted_local_container(container_expr) in local_containers
            and method_name in _SAFE_LOCAL_CONTAINER_MUTATORS
            and all(_expr_is_pure_read(a, extra_calls=allowed_calls) for a in args)
            and all(_expr_is_pure_read(kw.value, extra_calls=allowed_calls) for kw in keywords)
        ):
            return True
        case ast.For(target=target, iter=iter_expr, body=body, orelse=[]) if (
            _target_is_local_names(target)
            and _expr_is_pure_read(iter_expr, extra_calls=allowed_calls)
        ):
            return all(
                _pure_helper_stmt(
                    s,
                    local_containers=local_containers,
                    allowed_calls=allowed_calls,
                    receiver_name=receiver_name,
                    allow_yield=allow_yield,
                )
                for s in body
            )
        case ast.If(test=test, body=body, orelse=orelse) if _expr_is_pure_read(
            test, extra_calls=allowed_calls
        ):
            if len(body) == 1 and isinstance(body[0], ast.Raise) and not orelse:
                return True
            return all(
                _pure_helper_stmt(
                    s,
                    local_containers=local_containers,
                    allowed_calls=allowed_calls,
                    receiver_name=receiver_name,
                    allow_yield=allow_yield,
                )
                for s in body
            ) and all(
                _pure_helper_stmt(
                    s,
                    local_containers=local_containers,
                    allowed_calls=allowed_calls,
                    receiver_name=receiver_name,
                    allow_yield=allow_yield,
                )
                for s in orelse
            )
        case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
            return (
                all(
                    _pure_helper_stmt(
                        s,
                        local_containers=local_containers,
                        allowed_calls=allowed_calls,
                        receiver_name=receiver_name,
                        allow_yield=allow_yield,
                    )
                    for s in (*body, *orelse, *finalbody)
                )
                and all(
                    _pure_helper_stmt(
                        s,
                        local_containers=local_containers,
                        allowed_calls=allowed_calls,
                        receiver_name=receiver_name,
                        allow_yield=allow_yield,
                    )
                    for h in handlers
                    for s in h.body
                )
            )
        case _:
            return False


def _is_fresh_local_container(expr: ast.expr) -> bool:
    match expr:
        case ast.Dict() | ast.List() | ast.Set():
            return True
        case ast.Call(func=ast.Name(id="dict" | "list" | "set")):
            return True
        case _:
            return False


def _same_package_imported_modules(
    snapshot: CodemodSourceSnapshot, owner_module: ParsedModule, *, max_depth: int = 2
) -> tuple[ParsedModule, ...]:
    top_pkg = owner_module.module_name.split(".", 1)[0]
    seen: set[str] = {owner_module.module_name}
    found: list[ParsedModule] = []
    frontier: list[ParsedModule] = [owner_module]
    for _depth in range(max_depth):
        next_frontier: list[ParsedModule] = []
        for current in frontier:
            owner_parts = current.module_name.split(".")
            is_pkg_init = current.file_path.endswith("/__init__.py")
            base_pkg_parts = owner_parts if is_pkg_init else owner_parts[:-1]
            for stmt in current.module.body:
                if not isinstance(stmt, ast.ImportFrom):
                    continue
                if stmt.level == 0:
                    if not stmt.module:
                        continue
                    target_mod = stmt.module
                else:
                    up = stmt.level - 1
                    if up > len(base_pkg_parts):
                        continue
                    prefix = base_pkg_parts[: len(base_pkg_parts) - up] if up else base_pkg_parts
                    target_mod = ".".join((*prefix, stmt.module)) if stmt.module else ".".join(prefix)
                if not target_mod or target_mod in seen:
                    continue
                if target_mod.split(".", 1)[0] != top_pkg:
                    continue
                seen.add(target_mod)
                source_file = snapshot.module_import_graph.unique_source_file_for_module_name(
                    target_mod
                )
                parsed = (
                    snapshot.parsed_module_for_source_path(source_file.file_path)
                    if source_file is not None
                    else InstalledModule.parsed(target_mod)
                )
                if parsed is not None:
                    found.append(parsed)
                    next_frontier.append(parsed)
        if not next_frontier:
            break
        frontier = next_frontier
    return tuple(found)


def _pure_class_helper_methods(
    snapshot: CodemodSourceSnapshot,
    composite_mro: tuple[str, ...],
    owner_module: ParsedModule,
) -> frozenset[str]:
    """Pure read-only helper methods on `composite_mro` plus pure constructors/helpers in
    `owner_module` and its same-package imports."""

    related_modules = (owner_module, *_same_package_imported_modules(snapshot, owner_module))
    allowed: set[str] = set()
    methods: list[tuple[str | None, ast.FunctionDef]] = []
    for mod in related_modules:
        for stmt in mod.module.body:
            if isinstance(stmt, ast.FunctionDef):
                methods.append((None, stmt))
            elif isinstance(stmt, ast.ClassDef):
                for member in stmt.body:
                    if (
                        isinstance(member, ast.FunctionDef)
                        and member.name not in _CREATION_HOOK_METHOD_NAMES
                    ):
                        methods.append((stmt.name, member))
    mro_seen: set[str] = set()
    mro_queue: deque[str] = deque(composite_mro)
    verdicts = snapshot.class_overlap_verdicts
    while mro_queue:
        mro_sym = mro_queue.popleft()
        if mro_sym in mro_seen:
            continue
        mro_seen.add(mro_sym)
        located = _class_def_and_module(snapshot, mro_sym)
        if located is None:
            continue
        cls_node, cls_mod = located
        for stmt in cls_node.body:
            if (
                isinstance(stmt, ast.FunctionDef)
                and stmt.name not in _CREATION_HOOK_METHOD_NAMES
            ):
                methods.append((cls_node.name, stmt))
        indexed = verdicts.ancestor(mro_sym)
        if indexed is not None:
            for ref in indexed.base_references:
                base_sym = ".".join(ref.resolved_parts)
                if base_sym and base_sym not in mro_seen:
                    mro_queue.append(base_sym)
        imported_symbols = {
            (alias.asname or alias.name): f"{imp.module}.{alias.name}"
            for imp in ImportFromStatement.within(cls_mod.module.body)
            if imp.module and imp.level == 0
            for alias in imp.names
        }
        for base_expr in cls_node.bases:
            match base_expr:
                case ast.Subscript(value=ast.Name(id=base_name)) | ast.Name(id=base_name):
                    resolved_sym = imported_symbols.get(base_name)
                    if resolved_sym and resolved_sym not in mro_seen:
                        mro_queue.append(resolved_sym)
    for _pass in range(6):
        changed = False
        for mod in related_modules:
            new_ctors = _pure_init_class_names(mod, extra_calls=frozenset(allowed))
            if not new_ctors <= allowed:
                allowed.update(new_ctors)
                changed = True
        snapshot_allowed = frozenset(allowed)
        for owner_cls_name, method in methods:
            if method.name in allowed:
                continue
            call_set = snapshot_allowed
            if owner_cls_name is not None and owner_cls_name in snapshot_allowed:
                params = [a.arg for a in (*method.args.posonlyargs, *method.args.args)]
                if params:
                    call_set = snapshot_allowed | {params[0]}
            if _method_body_is_pure_read(method, allowed_calls=call_set):
                allowed.add(method.name)
                changed = True
        if not changed:
            break
    return frozenset(allowed)


def _metaclass_inherits_family_meta(
    snapshot: CodemodSourceSnapshot, meta: str
) -> bool:
    """Whether `meta` is or subclasses `FamilyMeta`, walking metaclass base references."""

    verdicts = snapshot.class_overlap_verdicts
    pending = [meta]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.rsplit(".", 1)[-1] == "FamilyMeta":
            return True
        indexed = verdicts.ancestor(current)
        if indexed is None:
            continue
        for ref in indexed.base_references:
            pending.append(".".join(ref.resolved_parts))
    return False


def _metaclass_is_empty_combiner(
    snapshot: CodemodSourceSnapshot,
    meta: str,
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Whether `meta` declares no body statements (only `pass`/docstring) and inherits
    only inert metaclasses or other empty combiners (e.g. `class PyQtWidgetMeta(type(QWidget), ABCMeta): pass`)."""

    if meta in _INERT_COMPOSITE_METACLASSES:
        return True
    if meta in seen:
        return False
    located = _class_def_and_module(snapshot, meta)
    if located is None:
        return False
    meta_node, _ = located
    for stmt in meta_node.body:
        match stmt:
            case ast.Pass() | ast.Expr(value=ast.Constant(value=str())):
                continue
            case _:
                return False
    verdicts = snapshot.class_overlap_verdicts
    indexed = verdicts.ancestor(meta)
    if indexed is None:
        return False
    next_seen = seen | {meta}
    for ref in indexed.base_references:
        base_sym = ".".join(ref.resolved_parts)
        canonical = verdicts.ancestor(base_sym)
        resolved = canonical.symbol if canonical is not None else base_sym
        if resolved in _INERT_COMPOSITE_METACLASSES:
            continue
        if canonical is not None and not _metaclass_is_empty_combiner(
            snapshot, resolved, next_seen
        ):
            return False
    return True


def _metaclass_inert_for_empty_composite(
    snapshot: CodemodSourceSnapshot,
    meta: str,
    *,
    direct_bases: tuple[str, ...],
    creation_keywords: tuple[str, ...],
) -> bool:
    """Whether metaclass `meta` is proved inert on an empty composite created with `creation_keywords`."""

    if _metaclass_is_empty_combiner(snapshot, meta):
        return True
    if _metaclass_only_validates_own_namespace_prefix(snapshot, meta):
        return True
    if "declared_name" not in creation_keywords:
        return False
    if meta.rsplit(".", 1)[-1] == "FamilyMeta":
        return True
    if not _metaclass_inherits_family_meta(snapshot, meta):
        return False
    located = _class_def_and_module(snapshot, meta)
    if located is None:
        return False
    meta_node, meta_module = located
    methods = {
        stmt.name: stmt
        for stmt in meta_node.body
        if isinstance(stmt, ast.FunctionDef)
    }
    if "__init__" in methods or "__new__" not in methods:
        return False
    new_fn = methods["__new__"]
    new_params = [arg.arg for arg in (*new_fn.args.posonlyargs, *new_fn.args.args)]
    if len(new_params) < 3:
        return False
    bases_param = new_params[2]
    filter_var, filter_callee = _declaration_filter_new_pattern(new_fn.body, bases_param)
    if filter_var is None or filter_callee is None:
        return False
    if not _declaration_filter_returns_empty_for_meta_and_plain(
        meta_module, filter_callee, meta_name=meta_node.name
    ):
        return False
    for base_sym in direct_bases:
        if not _base_excluded_from_family_declaration_filter(snapshot, base_sym, meta):
            return False
    return True


def _metaclass_only_validates_own_namespace_prefix(
    snapshot: CodemodSourceSnapshot, meta: str
) -> bool:
    """Whether `meta` subclasses only inert metaclasses, has no `__init__`, and its `__new__`
    only scans `namespace.items()` behind an `attr_name.startswith(<non-dunder>)` guard (no-op
    on an empty composite) before returning `super().__new__(...)`."""

    verdicts = snapshot.class_overlap_verdicts
    indexed = verdicts.ancestor(meta)
    if indexed is None:
        return False
    for ref in indexed.base_references:
        base_sym = ".".join(ref.resolved_parts)
        canonical_base = verdicts.ancestor(base_sym)
        resolved_base = canonical_base.symbol if canonical_base is not None else base_sym
        if resolved_base not in _INERT_COMPOSITE_METACLASSES and resolved_base != "builtins.type":
            return False
    located = _class_def_and_module(snapshot, meta)
    if located is None:
        return False
    meta_node, _ = located
    methods = {
        stmt.name: stmt
        for stmt in meta_node.body
        if isinstance(stmt, ast.FunctionDef)
    }
    if "__init__" in methods or "__new__" not in methods:
        return False
    new_fn = methods["__new__"]
    params = [arg.arg for arg in (*new_fn.args.posonlyargs, *new_fn.args.args)]
    if len(params) < 4:
        return False
    ns_param = params[3]
    const_prefixes: dict[str, str] = {}
    saw_return = False
    for stmt in new_fn.body:
        match stmt:
            case ast.Pass() | ast.Expr(value=ast.Constant(value=str())):
                continue
            case ast.Assign(targets=[ast.Name(id=var)], value=ast.Constant(value=str(val))):
                const_prefixes[var] = val
            case ast.Assign(
                targets=[ast.Name()],
                value=ast.Call(func=ast.Name(id="len"), args=[ast.Name(id=len_ref)], keywords=[]),
            ) if len_ref in const_prefixes:
                continue
            case ast.For(
                target=ast.Tuple(elts=[ast.Name(id=key_var), ast.Name()]),
                iter=ast.Call(
                    func=ast.Attribute(value=ast.Name(id=ns_name), attr="items"),
                    args=[],
                    keywords=[],
                ),
                body=[ast.If(test=guard, orelse=[])],
                orelse=[],
            ) if ns_name == ns_param:
                conjuncts = (
                    guard.values
                    if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And)
                    else [guard]
                )
                matched_prefix = False
                for conj in conjuncts:
                    match conj:
                        case ast.Call(
                            func=ast.Attribute(value=ast.Name(id=tested), attr="startswith"),
                            args=[arg],
                            keywords=[],
                        ) if tested == key_var:
                            prefix_val = (
                                arg.value
                                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                                else const_prefixes.get(arg.id)
                                if isinstance(arg, ast.Name)
                                else None
                            )
                            if prefix_val and not prefix_val.startswith("__"):
                                matched_prefix = True
                                break
                if not matched_prefix:
                    return False
            case ast.Return(value=val) if val is not None and _is_super_new_call(val):
                saw_return = True
            case _:
                return False
    return saw_return


def _declaration_filter_new_pattern(
    body: list[ast.stmt], bases_param: str
) -> tuple[str | None, str | None]:
    """Match a `FamilyMeta` subclass `__new__` that computes `filtered = Helper.of(bases)` and only
    acts on non-empty `filtered` before/after `super().__new__(...)`."""

    filter_var: str | None = None
    filter_callee: str | None = None
    cls_var: str | None = None
    saw_super_new = False
    for stmt in body:
        match stmt:
            case ast.Pass() | ast.Expr(value=ast.Constant(value=str())):
                continue
            case ast.Assign(
                targets=[ast.Name(id=var)],
                value=ast.Call(
                    func=ast.Attribute(value=ast.Name(id=helper_cls), attr="of"),
                    args=[ast.Name(id=arg_name)],
                    keywords=[],
                ),
            ) if filter_var is None and arg_name == bases_param:
                filter_var = var
                filter_callee = helper_cls
            case ast.If(
                test=ast.Compare(
                    left=ast.Call(func=ast.Name(id="len"), args=[ast.Name(id=var)], keywords=[]),
                    ops=[ast.Gt()],
                    comparators=[ast.Constant(value=int(limit))],
                ),
                body=[ast.Raise()],
                orelse=[],
            ) if filter_var is not None and var == filter_var and limit >= 0:
                continue
            case ast.For(iter=ast.Name(id=var), orelse=[]) if (
                filter_var is not None and var == filter_var
            ):
                continue
            case ast.Assign(targets=[ast.Name(id=var)], value=val) if (
                not saw_super_new and _is_super_new_call(val)
            ):
                cls_var = var
                saw_super_new = True
            case ast.Return(value=ast.Name(id=var)) if saw_super_new and var == cls_var:
                return filter_var, filter_callee
            case _:
                return None, None
    return None, None


def _is_super_new_call(expr: ast.expr) -> bool:
    match unwrap_cast(expr):
        case ast.Call(
            func=ast.Attribute(
                value=ast.Call(func=ast.Name(id="super")),
                attr="__new__",
            )
        ):
            return True
    return False


def _returns_empty_tuple(body: list[ast.stmt] | None) -> bool:
    if body is None or len(body) != 1:
        return False
    match body[0]:
        case ast.Return(value=ast.Tuple(elts=[])):
            return True
    return False


def _returns_registered_only_tuple(body: list[ast.stmt] | None) -> bool:
    if body is None or len(body) != 1:
        return False
    match body[0]:
        case ast.Return(value=ast.IfExp(test=guard, orelse=ast.Tuple(elts=[]))):
            return "registry_dict" in ast.unparse(guard)
    return False


def _declaration_filter_returns_empty_for_meta_and_plain(
    module: ParsedModule, helper_name: str, *, meta_name: str
) -> bool:
    """Prove `helper_name` (an `MroDispatch` helper) returns `()` for `meta_name` and `type`
    and only selects registered members for `FamilyMeta`."""

    helper_node = _class_def_in_module(module, helper_name)
    if helper_node is None:
        return False
    bodies_by_target: dict[str, list[ast.stmt]] = {}
    for stmt in helper_node.body:
        if not isinstance(stmt, ast.FunctionDef):
            continue
        for dec in stmt.decorator_list:
            match dec:
                case ast.Call(func=ast.Name(id="handles"), args=[ast.Name(id=target)]):
                    bodies_by_target[target] = [
                        s
                        for s in stmt.body
                        if not isinstance(s, ast.Expr) or not isinstance(s.value, ast.Constant)
                    ]
    return (
        _returns_empty_tuple(bodies_by_target.get(meta_name))
        and _returns_empty_tuple(bodies_by_target.get(type.__name__))
        and _returns_registered_only_tuple(bodies_by_target.get(FamilyMeta.__name__))
    )


def _base_excluded_from_family_declaration_filter(
    snapshot: CodemodSourceSnapshot, base_symbol: str, meta_symbol: str
) -> bool:
    """Whether `base_symbol` is proved not to be a registered non-`meta_symbol` `FamilyMeta` member."""

    verdicts = snapshot.class_overlap_verdicts
    try:
        base_mro = verdicts.linearized(base_symbol)
    except NeedsInput:
        return False
    base_indexed = verdicts.ancestor(base_symbol)
    if base_indexed is None:
        return False
    ancestry = tuple(
        indexed
        for sym in base_mro
        if NativeMroBase.for_qualified_name(sym) is None
        and (indexed := verdicts.ancestor(sym)) is not None
    )
    base_metas = frozenset(
        ClassCreationProof.constructing(snapshot, base_indexed, ancestry).metaclasses()
    )
    if meta_symbol in base_metas:
        return True
    if not any(_metaclass_inherits_family_meta(snapshot, m) for m in base_metas):
        return True
    if base_symbol.rsplit(".", 1)[-1] == DeclaredFamily.__name__:
        return True
    located = _class_def_and_module(snapshot, base_symbol)
    if located is None:
        return False
    base_node, _ = located
    for kw in base_node.keywords:
        match kw:
            case ast.keyword(arg="declared_name", value=ast.Constant(value=None)):
                return True
    return False


def _composite_creation_keywords(
    snapshot: CodemodSourceSnapshot,
    order: tuple[str, ...],
    lineage: frozenset[str],
) -> tuple[str, ...]:
    """Opt-out creation keywords needed so an empty intermediate composite stays unregistered."""

    if any(base.rsplit(".", 1)[-1] == "DeclaredFamily" for base in order):
        return ()
    index = snapshot.class_overlap_verdicts.class_index
    for symbol in lineage:
        if symbol.rsplit(".", 1)[-1] == "DeclaredFamily":
            return ("declared_name",)
        indexed = index.class_for(symbol)
        if indexed is not None and any(
            base.rsplit(".", 1)[-1] == "DeclaredFamily" for base in indexed.declared_base_names
        ):
            return ("declared_name",)
    return ()


def _is_super_init_subclass_stmt(statement: ast.stmt) -> bool:
    match statement:
        case ast.Pass():
            return True
        case ast.Expr(value=ast.Constant(value=str())):
            return True
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Call(func=ast.Name(id="super")),
                    attr="__init_subclass__",
                )
            )
        ):
            return True
        case _:
            return False


def _default_falsy_hook_params(hook: ast.FunctionDef) -> tuple[frozenset[str], frozenset[str]]:
    none_defaults: set[str] = set()
    falsy_defaults: set[str] = set()
    pos_args = hook.args.args[1:]
    pos_defaults = hook.args.defaults
    offset = len(pos_args) - len(pos_defaults)
    for arg, default in zip(pos_args[offset:], pos_defaults, strict=True):
        if isinstance(default, ast.Constant):
            if default.value is None:
                none_defaults.add(arg.arg)
                falsy_defaults.add(arg.arg)
            elif not default.value:
                falsy_defaults.add(arg.arg)
    for arg, kw_default in zip(hook.args.kwonlyargs, hook.args.kw_defaults, strict=True):
        if isinstance(kw_default, ast.Constant):
            if kw_default.value is None:
                none_defaults.add(arg.arg)
                falsy_defaults.add(arg.arg)
            elif not kw_default.value:
                falsy_defaults.add(arg.arg)
    return frozenset(none_defaults), frozenset(falsy_defaults)


def _expr_names_cls_name(
    expr: ast.expr, cls_param: str, name_aliases: frozenset[str]
) -> bool:
    match expr:
        case ast.Name(id=alias) if alias in name_aliases:
            return True
        case ast.Attribute(value=ast.Name(id=param), attr="__name__") if param == cls_param:
            return True
    return False


def _condition_always_false_for_empty_composite(
    test: ast.expr,
    *,
    cls_param: str,
    ancestor_name: str,
    is_direct_base: bool,
    none_defaults: frozenset[str],
    falsy_defaults: frozenset[str],
    composite_name: str = "",
    name_aliases: frozenset[str] = frozenset(),
) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(
            _condition_always_false_for_empty_composite(
                part,
                cls_param=cls_param,
                ancestor_name=ancestor_name,
                is_direct_base=is_direct_base,
                none_defaults=none_defaults,
                falsy_defaults=falsy_defaults,
                composite_name=composite_name,
                name_aliases=name_aliases,
            )
            for part in test.values
        )
    if composite_name:
        match test:
            case ast.UnaryOp(
                op=ast.Not(),
                operand=ast.Call(
                    func=ast.Attribute(
                        value=ast.Subscript(value=name_expr, slice=ast.Constant(value=0)),
                        attr="isupper",
                    ),
                    args=[],
                    keywords=[],
                ),
            ) if _expr_names_cls_name(name_expr, cls_param, name_aliases):
                return composite_name[0].isupper()
            case ast.UnaryOp(
                op=ast.Not(),
                operand=ast.Call(
                    func=ast.Attribute(value=name_expr, attr="startswith"),
                    args=[ast.Constant(value=str(prefix))],
                    keywords=[],
                ),
            ) if _expr_names_cls_name(name_expr, cls_param, name_aliases):
                return composite_name.startswith(prefix)
    match test:
        case ast.Compare(
            left=ast.Name(id=param),
            ops=[ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ) if param in none_defaults:
            return True
        case ast.Compare(
            left=ast.Constant(value=None),
            ops=[ast.IsNot()],
            comparators=[ast.Name(id=param)],
        ) if param in none_defaults:
            return True
        case ast.Name(id=param) if param in falsy_defaults:
            return True
    match test:
        case ast.Compare(
            left=ast.Name(id=tested),
            ops=[ast.In()],
            comparators=[ast.Attribute(value=ast.Name(id=param), attr="__bases__")],
        ) if not is_direct_base and tested == ancestor_name and param == cls_param:
            return True
        case ast.Compare(
            left=ast.Constant(value=str(attr_name)),
            ops=[ast.In()],
            comparators=[
                ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=param)], keywords=[])
                | ast.Attribute(value=ast.Name(id=param), attr="__dict__")
            ],
        ) if param == cls_param and not (attr_name.startswith("__") and attr_name.endswith("__")):
            return True
        case ast.Call(
            func=ast.Name(id="any"),
            args=[
                ast.GeneratorExp(
                    elt=ast.Compare(
                        left=ast.Name(),
                        ops=[ast.In()],
                        comparators=[
                            ast.Call(
                                func=ast.Name(id="vars"), args=[ast.Name(id=param)], keywords=[]
                            )
                            | ast.Attribute(value=ast.Name(id=param), attr="__dict__")
                        ],
                    ),
                    generators=[
                        ast.comprehension(
                            iter=ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts)
                        )
                    ],
                )
            ],
            keywords=[],
        ) if param == cls_param and all(
            isinstance(elt, ast.Constant)
            and isinstance(elt.value, str)
            and not (elt.value.startswith("__") and elt.value.endswith("__"))
            for elt in elts
        ):
            return True
    return False


def _expr_is_pure_read(
    expr: ast.expr,
    *,
    extra_calls: frozenset[str] = frozenset(),
    allow_yield: bool = False,
) -> bool:
    allowed = _SAFE_COMPOSITE_HOOK_CALLS | extra_calls
    for node in ast.walk(expr):
        match node:
            case ast.Await():
                return False
            case ast.NamedExpr(target=target) if not isinstance(target, ast.Name):
                return False
            case ast.Yield() | ast.YieldFrom() if not allow_yield:
                return False
            case ast.Call(func=ast.Name(id=name)):
                if name not in allowed:
                    return False
            case ast.Call(func=ast.Attribute(attr=attr)):
                if attr not in allowed:
                    return False
            case ast.Call():
                return False
    return True


def _target_is_local_names(target: ast.expr) -> bool:
    if isinstance(target, ast.Name):
        return True
    if isinstance(target, (ast.Tuple, ast.List)):
        return all(_target_is_local_names(elt) for elt in target.elts)
    return False


def _target_is_own_cls_non_dunder_attr(target: ast.expr, cls_param: str) -> bool:
    match target:
        case ast.Attribute(value=ast.Name(id=owner), attr=attr) if owner == cls_param:
            return not (attr.startswith("__") and attr.endswith("__"))
    return False


def _expr_is_non_dunder_attr_name(
    expr: ast.expr, non_dunder_vars: frozenset[str]
) -> bool:
    match expr:
        case ast.Constant(value=str(text)):
            return bool(text) and not (text.startswith("__") and text.endswith("__"))
        case ast.Name(id=var_name):
            return var_name in non_dunder_vars
        case ast.JoinedStr(values=[ast.Constant(value=str(prefix)), *_]):
            return bool(prefix) and not prefix.startswith("__")
    return False


def _is_pure_cls_init_loop_stmt(
    stmt: ast.stmt,
    *,
    cls_param: str,
    local_containers: set[str],
    non_dunder_vars: set[str],
    allowed_calls: frozenset[str],
) -> bool:
    if _pure_helper_stmt(
        stmt, local_containers=local_containers, allowed_calls=allowed_calls
    ):
        match stmt:
            case ast.Assign(targets=[ast.Name(id=var_name)], value=val) if (
                _expr_is_non_dunder_attr_name(val, frozenset(non_dunder_vars))
            ):
                non_dunder_vars.add(var_name)
        return True
    match stmt:
        case ast.Expr(
            value=ast.Call(
                func=ast.Name(id="setattr"),
                args=[ast.Name(id=owner), attr_expr, val_expr],
                keywords=[],
            )
        ) if (
            owner == cls_param
            and _expr_is_non_dunder_attr_name(attr_expr, frozenset(non_dunder_vars))
            and _expr_is_pure_read(val_expr, extra_calls=allowed_calls)
        ):
            return True
        case ast.Expr(value=ast.Call() as call) if _expr_is_pure_read(
            call, extra_calls=allowed_calls
        ):
            return True
    return False


def _is_pure_non_mutating_cls_attr_init_stmt(
    statement: ast.stmt,
    *,
    cls_param: str,
    local_containers: set[str],
    allowed_calls: frozenset[str],
) -> bool:
    """Whether `statement` only initializes unconditional own-class attributes on `cls`
    or populates a fresh local container without mutating external state."""

    match statement:
        case ast.Assign(targets=targets, value=val) if (
            targets
            and all(
                _target_is_local_names(t) or _target_is_own_cls_non_dunder_attr(t, cls_param)
                for t in targets
            )
            and _expr_is_pure_read(val, extra_calls=allowed_calls)
        ):
            if _is_fresh_local_container(val):
                for t in targets:
                    if isinstance(t, ast.Name):
                        local_containers.add(t.id)
            return True
        case ast.AnnAssign(target=target, value=val):
            if not (_target_is_local_names(target) or _target_is_own_cls_non_dunder_attr(target, cls_param)):
                return False
            if val is None:
                return True
            if not _expr_is_pure_read(val, extra_calls=allowed_calls):
                return False
            if isinstance(target, ast.Name) and _is_fresh_local_container(val):
                local_containers.add(target.id)
            return True
        case ast.For(target=target, iter=iter_expr, body=body, orelse=[]) if (
            _target_is_local_names(target)
            and _expr_is_pure_read(iter_expr, extra_calls=allowed_calls)
        ):
            non_dunder_vars: set[str] = set()
            return all(
                _is_pure_cls_init_loop_stmt(
                    s,
                    cls_param=cls_param,
                    local_containers=local_containers,
                    non_dunder_vars=non_dunder_vars,
                    allowed_calls=allowed_calls,
                )
                for s in body
            )
    return False


def _init_subclass_safe_for_empty_composite(
    snapshot: CodemodSourceSnapshot,
    resolver: MemberResolver,
    symbol: str,
    *,
    direct_bases: frozenset[str],
    composite_mro: tuple[str, ...],
    creation_keywords: tuple[str, ...],
    composite_name: str = "",
) -> bool:
    """Whether `symbol.__init_subclass__` is proved effect-free and non-failing on an empty composite."""

    located = _init_subclass_function_def(snapshot, symbol)
    if located is None:
        return False
    hook, hook_module = located
    if not hook.args.args:
        return False
    cls_param = hook.args.args[0].arg
    ancestor_name = symbol.rsplit(".", 1)[-1]
    is_direct_base = symbol in direct_bases
    none_defaults, falsy_defaults = _default_falsy_hook_params(hook)
    none_defaults = none_defaults | frozenset(creation_keywords)
    falsy_defaults = falsy_defaults | frozenset(creation_keywords)
    verdicts = snapshot.class_overlap_verdicts
    allowed_calls = _pure_class_helper_methods(snapshot, composite_mro, hook_module)
    local_containers: set[str] = set()
    name_aliases: set[str] = set()
    checked_validation = False
    for statement in hook.body:
        if _is_super_init_subclass_stmt(statement):
            continue
        match statement:
            case ast.Assign(
                targets=[ast.Name(id=alias_name)],
                value=ast.Attribute(value=ast.Name(id=recv_name), attr="__name__"),
            ) if recv_name == cls_param:
                name_aliases.add(alias_name)
                continue
        if isinstance(statement, ast.If) and not statement.orelse:
            if _condition_always_false_for_empty_composite(
                statement.test,
                cls_param=cls_param,
                ancestor_name=ancestor_name,
                is_direct_base=is_direct_base,
                none_defaults=none_defaults,
                falsy_defaults=falsy_defaults,
                composite_name=composite_name,
                name_aliases=frozenset(name_aliases),
            ):
                continue
            if (
                len(statement.body) == 1
                and isinstance(statement.body[0], ast.Raise)
                and _expr_is_pure_read(statement.test, extra_calls=allowed_calls)
            ):
                checked_validation = True
                continue
        if _is_pure_non_mutating_cls_attr_init_stmt(
            statement,
            cls_param=cls_param,
            local_containers=local_containers,
            allowed_calls=allowed_calls,
        ):
            continue
        return False
    if checked_validation:
        assigned_cls_attrs = {
            t.attr
            for s in hook.body
            if isinstance(s, ast.Assign)
            for t in s.targets
            if _target_is_own_cls_non_dunder_attr(t, cls_param)
            and isinstance(t, ast.Attribute)
        }
        for node in ast.walk(hook):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == cls_param
                and node.attr not in _SAFE_CLASS_DUNDERS
                and node.attr not in assigned_cls_attrs
                and isinstance(node.ctx, ast.Load)
            ):
                owner = resolver.answer(node.attr, composite_mro, frozenset())
                if owner is None or symbol not in verdicts.linearized(owner):
                    return False
    return True


def _unwrap_mro_tail_slice(
    attr_node: ast.Attribute, parents: dict[ast.AST, ast.AST]
) -> tuple[ast.AST, ast.AST | None]:
    """Return `(target, parent)` unwrapping an optional `[1:]` slice over `.__mro__`."""

    parent = parents.get(attr_node)
    match parent:
        case ast.Subscript(
            value=value,
            slice=ast.Slice(lower=ast.Constant(value=1), upper=None, step=None),
        ) if value is attr_node:
            return parent, parents.get(parent)
    return attr_node, parent


def _enclosing_function(
    node: ast.AST, parents: dict[ast.AST, ast.AST]
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    current: ast.AST | None = node
    while current is not None:
        match current:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                return current
        current = parents.get(current)
    return None


def _is_set_initializer(val: ast.expr) -> bool:
    match val:
        case ast.Set() | ast.SetComp() | ast.Call(func=ast.Name(id="set")):
            return True
    return False


def _local_var_initialized_as_set(
    node: ast.AST, var_name: str, parents: dict[ast.AST, ast.AST]
) -> bool:
    fn = _enclosing_function(node, parents)
    if fn is None:
        return False
    initialized = False
    for stmt in fn.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=val) | ast.AnnAssign(
                target=ast.Name(id=name), value=ast.expr() as val
            ) if name == var_name:
                if not _is_set_initializer(val):
                    return False
                initialized = True
    return initialized


def _vars_membership_attr(test: ast.expr, loop_var: str) -> str:
    match test:
        case ast.Compare(
            left=ast.Constant(value=attr_name),
            ops=[ast.In()],
            comparators=[
                ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=owner)], keywords=[])
                | ast.Attribute(value=ast.Name(id=owner), attr="__dict__")
            ],
        ) if owner == loop_var and attr_name.__class__ is str:
            return attr_name
    return ""


def _is_first_own_member_mro_read_invariant(
    attr_node: ast.Attribute,
    parents: dict[ast.AST, ast.AST],
    *,
    snapshot: CodemodSourceSnapshot,
    before: tuple[str, ...],
    after: tuple[str, ...],
    swapped: set[str],
    resolver: MemberResolver,
    inert_external: frozenset[str],
) -> bool:
    """`next(expr for x in cls.__mro__ if "<attr>" in vars(x))` depends only on the
    first class in `cls.__mro__` that declares `<attr>` in its own namespace."""

    target, parent = _unwrap_mro_tail_slice(attr_node, parents)
    if not (isinstance(parent, ast.comprehension) and parent.iter is target):
        return False
    comp = parents.get(parent)
    match parent, comp:
        case (
            ast.comprehension(target=ast.Name(id=loop_var), ifs=[cond], is_async=0),
            ast.GeneratorExp(generators=[only]),
        ) if only is parent:
            pass
        case _:
            return False
    call = parents.get(comp)
    match call:
        case ast.Call(func=ast.Name(id="next"), args=[first_arg, *_], keywords=[]) if (
            first_arg is comp
        ):
            pass
        case _:
            return False
    member_name = _vars_membership_attr(cond, loop_var)
    if not member_name:
        return False
    class_index = snapshot.class_overlap_verdicts.class_index

    def first_declaring(order: tuple[str, ...]) -> tuple[bool, str]:
        for sym in order:
            if class_index.class_for(sym) is None:
                if sym in inert_external:
                    continue
                return False, ""
            if member_name in resolver.own_members(sym):
                return True, sym
        return True, ""

    ok_before, winner_before = first_declaring(before)
    ok_after, winner_after = first_declaring(after)
    return ok_before and ok_after and winner_before == winner_after and (
        winner_before not in swapped or winner_before == winner_after
    )


def _is_unique_keyed_dict_mro_read(
    attr_node: ast.Attribute,
    parents: dict[ast.AST, ast.AST],
) -> bool:
    """`gen = (... for c in cls.__mro__ ...); d = {}; for item in gen: if k in d: raise ...; d[k] = v`
    produces the identical key->value mapping (or raises on duplicate key) under any MRO order."""

    gen_comp = parents.get(attr_node)
    if not (isinstance(gen_comp, ast.comprehension) and gen_comp.iter is attr_node):
        return False
    gen_exp = parents.get(gen_comp)
    if not isinstance(gen_exp, ast.GeneratorExp):
        return False
    fn = _enclosing_function(gen_exp, parents)
    if fn is None:
        return False
    assign = parents.get(gen_exp)
    match assign:
        case ast.Assign(targets=[ast.Name(id=gen_var)], value=val) if val is gen_exp:
            pass
        case _:
            return False
    loop_stmt: ast.For | None = None
    dict_vars: set[str] = set()
    for stmt in fn.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Dict(keys=[])) | ast.AnnAssign(
                target=ast.Name(id=name), value=ast.Dict(keys=[])
            ):
                dict_vars.add(name)
            case ast.For(
                target=ast.Name(),
                iter=ast.Name(id=iter_name),
                body=[
                    ast.If(
                        test=ast.Compare(
                            left=check_key,
                            ops=[ast.In()],
                            comparators=[ast.Name(id=check_dict)],
                        ),
                        body=[ast.Raise()],
                        orelse=[],
                    ),
                    ast.Assign(
                        targets=[
                            ast.Subscript(
                                value=ast.Name(id=store_dict),
                                slice=store_key,
                                ctx=ast.Store(),
                            )
                        ]
                    ),
                ],
                orelse=[],
            ) if (
                iter_name == gen_var
                and check_dict == store_dict
                and check_dict in dict_vars
                and ast.dump(check_key) == ast.dump(store_key)
            ):
                loop_stmt = stmt
    if loop_stmt is None:
        return False
    gen_reads = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Name) and n.id == gen_var and isinstance(n.ctx, ast.Load)
    ]
    return len(gen_reads) == 1 and gen_reads[0] is loop_stmt.iter


def _class_body_may_bind_instance_of_guard(
    snapshot: CodemodSourceSnapshot, sym: str
) -> bool:
    """Whether `sym`'s own class body has any annotated attribute whose value could be a
    constructed descriptor/marker object (not `None`/absent, constant, empty container, or class)."""

    class_index = snapshot.class_overlap_verdicts.class_index
    if class_index.class_for(sym) is None:
        return sym not in ("builtins.object", "abc.ABC", "typing.Generic")
    owner = OverlapClass.for_symbol(snapshot, sym)
    for stmt in owner.node.body:
        match stmt:
            case ast.AnnAssign(value=ast.expr() as assigned_value):
                pass
            case _:
                continue
        match assigned_value:
            case ast.Constant():
                continue
            case ast.Tuple(elts=[]) | ast.List(elts=[]) | ast.Dict(keys=[]) | ast.Set(elts=[]):
                continue
            case ast.Name():
                module = snapshot.parsed_module_for_source_path(owner.file_path)
                witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
                    module, assigned_value, line=stmt.lineno
                )
                if witness is not None and (
                    class_index.class_for(witness.qualified_name) is not None
                    or witness.qualified_name.startswith("builtins.")
                ):
                    continue
                return True
            case _:
                return True
    return False


def _is_annotation_matched_mro_loop_invariant(
    attr_node: ast.Attribute,
    parents: dict[ast.AST, ast.AST],
    *,
    snapshot: CodemodSourceSnapshot,
    before: tuple[str, ...],
    after: tuple[str, ...],
) -> bool:
    """`for owner in cls.__mro__: declared = ...get_annotations(owner, ...)...;
    for ... in ...declared: match vars(owner).get(name): case Marker(): ...`
    depends only on the order of classes that can bind a `Marker()` on an annotated attribute."""

    loop = parents.get(attr_node)
    match loop:
        case ast.For(
            target=ast.Name(id=owner_var),
            iter=iterated,
            body=[
                ast.Assign(targets=[ast.Name(id=decl_var)], value=ann_expr),
                ast.For(
                    body=[
                        ast.Match(
                            subject=ast.Call(
                                func=ast.Attribute(
                                    value=ast.Call(
                                        func=ast.Name(id="vars"),
                                        args=[ast.Name(id=vars_owner)],
                                        keywords=[],
                                    ),
                                    attr="get",
                                ),
                                args=[ast.Name()],
                                keywords=[],
                            ),
                            cases=[ast.match_case(pattern=ast.MatchClass() | ast.MatchAs(pattern=ast.MatchClass()))],
                        )
                    ],
                    orelse=[],
                ),
            ],
            orelse=[],
        ) if iterated is attr_node and vars_owner == owner_var:
            pass
        case _:
            return False
    has_get_annotations = any(
        isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Name) and n.func.id == "get_annotations")
            or (isinstance(n.func, ast.Attribute) and n.func.attr == "get_annotations")
        )
        and n.args
        and isinstance(n.args[0], ast.Name)
        and n.args[0].id == owner_var
        for n in ast.walk(ann_expr)
    )
    if not has_get_annotations:
        return False
    del decl_var
    before_matching = tuple(c for c in before if _class_body_may_bind_instance_of_guard(snapshot, c))
    after_matching = tuple(c for c in after if _class_body_may_bind_instance_of_guard(snapshot, c))
    return before_matching == after_matching


def _is_subclass_filtered_mro_comp_invariant(
    attr_node: ast.Attribute,
    parents: dict[ast.AST, ast.AST],
    *,
    snapshot: CodemodSourceSnapshot,
    owner_module: ParsedModule,
    before: tuple[str, ...],
    after: tuple[str, ...],
) -> bool:
    """`(... for p in x.__mro__ if issubclass(p, Base) [and ...])` is invariant when the
    subsequence of classes inheriting `Base` is identical in `before` and `after`."""

    comp_gen = parents.get(attr_node)
    match comp_gen:
        case ast.comprehension(target=ast.Name(id=loop_var), iter=iterated, ifs=[cond], is_async=0) if (
            iterated is attr_node
        ):
            pass
        case _:
            return False
    checks = cond.values if isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And) else [cond]
    base_expr: ast.expr | None = None
    for part in checks:
        match part:
            case ast.Call(
                func=ast.Name(id="issubclass"),
                args=[ast.Name(id=tested), candidate],
                keywords=[],
            ) if tested == loop_var:
                base_expr = candidate
                break
    if base_expr is None:
        return False
    witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
        owner_module, base_expr, line=len(owner_module.source.splitlines()) + 1
    )
    if witness is None:
        return False
    base_sym = witness.qualified_name
    verdicts = snapshot.class_overlap_verdicts

    def inherits(sym: str) -> bool:
        if verdicts.class_index.class_for(sym) is None:
            return sym == base_sym
        return base_sym in verdicts.linearized(sym)

    return tuple(c for c in before if inherits(c)) == tuple(c for c in after if inherits(c))


def _is_first_family_member_mro_read_invariant(
    attr_node: ast.Attribute,
    parents: dict[ast.AST, ast.AST],
    *,
    snapshot: CodemodSourceSnapshot,
    owner_module: ParsedModule,
    before: tuple[str, ...],
    after: tuple[str, ...],
) -> bool:
    """`next((m for base in cls.__mro__ for m in Family.members if base is m), default)`
    depends only on the relative order of `Family` subclasses in `cls.__mro__`."""

    gen0 = parents.get(attr_node)
    comp = parents.get(gen0) if gen0 is not None else None
    match gen0, comp:
        case (
            ast.comprehension(target=ast.Name(id=base_var), iter=iterated, ifs=[], is_async=0),
            ast.GeneratorExp(
                elt=ast.Name(id=elt_var),
                generators=[
                    first_gen,
                    ast.comprehension(
                        target=ast.Name(id=member_var),
                        iter=ast.Attribute(value=family_expr, attr="members")
                        | ast.Call(func=ast.Attribute(value=family_expr, attr="members"), args=[], keywords=[]),
                        ifs=[
                            ast.Compare(
                                left=ast.Name(id=lhs),
                                ops=[ast.Is()],
                                comparators=[ast.Name(id=rhs)],
                            )
                        ],
                        is_async=0,
                    ),
                ],
            ),
        ) if (
            iterated is attr_node
            and first_gen is gen0
            and elt_var in (base_var, member_var)
            and {lhs, rhs} == {base_var, member_var}
        ):
            pass
        case _:
            return False
    call = parents.get(comp)
    match call:
        case ast.Call(func=ast.Name(id="next"), args=[first_arg, *_], keywords=[]) if (
            first_arg is comp
        ):
            pass
        case _:
            return False
    witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
        owner_module, family_expr, line=len(owner_module.source.splitlines()) + 1
    )
    if witness is None:
        return False
    family_sym = witness.qualified_name
    verdicts = snapshot.class_overlap_verdicts

    def inherits_family(sym: str) -> bool:
        if verdicts.class_index.class_for(sym) is None:
            return sym == family_sym
        return family_sym in verdicts.linearized(sym)

    return tuple(c for c in before if inherits_family(c)) == tuple(
        c for c in after if inherits_family(c)
    )
