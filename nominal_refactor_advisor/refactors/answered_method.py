"""A method of a class family and the calls it answers, each receiver typed by its binding, the declarations or the type checker."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import cached_property
from time import monotonic
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import ClassVar, Protocol, cast

from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from abc import ABC, abstractmethod

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.binding_proofs import RepositoryModuleBindingProof
from nominal_refactor_advisor.call_binding import CompactFunctionSignature
from nominal_refactor_advisor.product_flow import CompactCallArguments
from nominal_refactor_advisor.foreign_family import (
    AnnotatedAssignment,
    AssignmentStatement,
    AttributeAccess,
    CallExpression,
    ClassDefinition,
    ElementComprehension,
    ForeignFamily,
    FunctionDefinition,
    LoopIteration,
    NameExpression,
    NestedScope,
    ReturnStatement,
    StarredArgument,
    StatementBlock,
)
from nominal_refactor_advisor.refactors.field_defaults import ClassFieldDefaults
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.class_index import (
    CompactIndexedClass,
    DataclassInitBinding,
)
from nominal_refactor_advisor.declared_receivers import DeclaredInstance
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.lexical_bindings import (
    ImportBoundNameProjection,
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ScopeBindingCollector,
)
from nominal_refactor_advisor.module_node_index import (
    ModuleImportFromTargets,
    ModuleImportStatements,
    ModuleNodeIndex,
)
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.probe_owner import (
    InferredReceiverType,
    ProbeOwnerResolver,
)

_PROTOCOL_BASES: frozenset[str] = frozenset(
    {
        f"{Protocol.__module__}.{Protocol.__qualname__}",
        "typing_extensions.Protocol",
    }
)
_UNIVERSAL_SUPERTYPES: frozenset[str] = _PROTOCOL_BASES | frozenset(
    {
        f"{object.__module__}.{object.__qualname__}",
        object.__qualname__,
        f"{type.__module__}.{type.__qualname__}",
        type.__qualname__,
        "typing.Any",
        "Any",
    }
)
_ANNOTATED_QUALIFIED: frozenset[str] = frozenset(
    {
        "typing.Annotated",
        "typing_extensions.Annotated",
    }
)
_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore\b")
_FOREIGN_STRUCTURAL_PREFIXES: tuple[str, ...] = (
    "collections.abc.",
    "typing.",
    "typing_extensions.",
)
_MODULE_BUILTIN_DUNDERS: frozenset[str] = frozenset(
    {
        "__doc__",
        "__name__",
        "__file__",
        "__package__",
        "__spec__",
        "__loader__",
        "__cached__",
    }
)


@dataclass(frozen=True)
class AnsweredMethod:
    """A method of a class family, and the calls it answers: every call spelled on
    a receiver of the family, each typed by the class binding, the declarations
    or the type checker. A call on another class is that class's own method; a
    call this proof cannot type needs the receiver's type as input."""

    snapshot: CodemodSourceSnapshot
    source_class: ResolvedClassTarget
    method: ast.FunctionDef | ast.AsyncFunctionDef | ast.AnnAssign | ast.Assign
    """The member's declaration in the class body."""

    @property
    def name(self) -> str:
        match self.method:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                return name
            case ast.AnnAssign(target=ast.Name(id=name)):
                return name
            case ast.Assign(targets=[ast.Name(id=name)]):
                return name
            case _:
                raise ValueError(
                    f"Unsupported class-body declaration for AnsweredMethod: {ast.dump(self.method)}"
                )

    @cached_property
    def symbol(self) -> str:
        return self.source_class.required_symbol(self.snapshot)

    @cached_property
    def descendants(self) -> frozenset[str]:
        return frozenset(self.snapshot.compact_class_index.descendant_symbols(self.symbol))

    @cached_property
    def family(self) -> frozenset[str]:
        """Every class whose instances answer the method by inheriting it."""

        return self.descendants | {self.symbol}

    @cached_property
    def lineage(self) -> frozenset[str]:
        """Every family class and every scanned ancestor of one: the classes whose
        bindings a family receiver's lookup can reach."""

        index = self.snapshot.compact_class_index
        return self.family | frozenset(
            ancestor for symbol in self.family for ancestor in index.ancestor_symbols(symbol)
        )

    @cached_property
    def _foreign_ancestors(self) -> tuple[frozenset[str], bool]:
        """Foreign (non-scanned) base qualified names inherited by `self.lineage`,
        and whether any class in `self.lineage` has an unresolved foreign base."""

        compact_classes = self.snapshot.compact_class_index.classes_by_symbol
        foreign: set[str] = set()
        opaque = False
        for symbol in self.lineage:
            decl = compact_classes.get(symbol)
            if decl is None:
                continue
            if not decl.base_references_are_complete:
                opaque = True
            for reference in decl.base_references:
                qualified = reference.qualified_name
                if qualified is None:
                    opaque = True
                elif qualified not in compact_classes:
                    foreign.add(qualified)
        return frozenset(foreign), opaque

    def _is_scanned_protocol(self, symbol: str) -> bool:
        """Whether a scanned class or any of its scanned ancestors inherits `Protocol`."""

        compact = self.snapshot.compact_class_index
        classes = compact.classes_by_symbol
        for candidate in (symbol, *compact.ancestor_symbols(symbol)):
            decl = classes.get(candidate)
            if decl is not None and any(
                ref.qualified_name in _PROTOCOL_BASES for ref in decl.base_references
            ):
                return True
        return False

    def may_be_family(self, symbol: str) -> bool:
        """Whether a runtime value of static type `symbol` can be an instance of a
        class in `self.family` (through supertype substitution, multiple-inheritance
        common subclasses, or structural protocols)."""

        if symbol in self.family or symbol in _UNIVERSAL_SUPERTYPES:
            return True
        index = self.snapshot.compact_class_index
        if symbol in index.classes_by_symbol:
            if not self.family.isdisjoint(index.descendant_symbols(symbol)):
                return True
            return self._is_scanned_protocol(symbol)
        foreign, opaque = self._foreign_ancestors
        if opaque or symbol in foreign:
            return True
        return symbol.startswith(_FOREIGN_STRUCTURAL_PREFIXES)

    @cached_property
    def family_declarations(self) -> dict[tuple[str, str], str]:
        """Each family class by the file and qualname that declare it."""

        classes = self.snapshot.compact_class_index.classes_by_symbol
        return {
            (classes[symbol].file_path, classes[symbol].qualname): symbol
            for symbol in self.family if symbol in classes
        }

    @cached_property
    def overriding(self) -> tuple[str, ...]:
        """The qualnames of descendants that declare the method again."""

        classes = self.snapshot.compact_class_index.classes_by_symbol
        return tuple(
            classes[symbol].qualname
            for symbol in self.descendants
            if symbol in classes and self.name in _class_node(self.snapshot, symbol).bound_names_of_body
        )

    @cached_property
    def overridden(self) -> tuple[str, ...]:
        """What the method itself overrides (the class index's answer)."""

        return self.snapshot.compact_class_index.overridden_declarations(self.symbol, self.name)

    def require_sole_dispatch(self, verb: str) -> None:
        """Raise (needs input) when the method takes part in dispatch: a descendant overrides it,
        it overrides a scanned ancestor, or an opaque external base cannot be proved free of it."""

        if self.overriding:
            raise ValueError(f"{self.overriding!r} override {self.name!r}; {verb} breaks their dispatch")
        known_overridden = self.snapshot.compact_class_index.declaring_ancestors(self.symbol, self.name)
        if known_overridden:
            raise ValueError(
                f"{self.symbol}.{self.name} overrides {known_overridden!r}; {verb} sends every "
                "receiver typed as the base to the base's answer"
            )
        opaque_bases = tuple(
            dict.fromkeys(
                spelled
                for _symbol, spelled in self.snapshot.compact_class_index.unscanned_bases_that_may_declare(
                    self.symbol, self.name
                )
            )
        )
        if opaque_bases:
            raise ValueError(
                f"{self.symbol}.{self.name} inherits from opaque external base(s) {opaque_bases!r} "
                f"not proved free of {self.name!r}; {verb} cannot rule out dispatch through an opaque base"
            )

    def named_class(
        self,
        file_path: str,
        name: str,
        scopes: tuple[ast.AST, ...],
        resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]] = frozenset(),
    ) -> ClassBinding | None:
        """What a name binds where a call reads it, when that says whether it is the family: a
        family class, another class the scan declares, a module, or an import from outside the
        scan. The innermost of `scopes` (the call's enclosing functions, then its module) that
        binds the name decides; a name it binds any other way is typed as an instance.

        `resolving` holds the lookups this one is answering for: an import chain that comes
        back to one of them (`from . import x` in a package's own `__init__`, two modules
        re-exporting a name from each other) binds no class along that chain."""

        lookup = (file_path, name, scopes)
        if lookup in resolving:
            return None
        resolving = resolving | {lookup}

        scope_cache: dict[ast.AST, dict[str, NameBinding]] = self.snapshot.retained_operation_derivation(
            ("answered_method_scope_bindings",), dict
        )
        for scope in scopes:
            binding_map = scope_cache.get(scope)
            if binding_map is None:
                binding_map = _ScopeBindings(scope).bindings_map()
                scope_cache[scope] = binding_map
            binding = binding_map.get(name)
            if binding is None:
                continue
            return binding.class_binding(self, file_path, scope, resolving)
        return None

    def class_symbol(
        self, file_path: str, expression: ast.expr, parents: Mapping[ast.AST, ast.AST]
    ) -> str | None:
        """The scanned class an expression names where it stands: `Name` by its
        binding, `module.Name` by what that module binds the name to, its own class or one it
        imports; None for anything else."""

        scopes = _name_scopes(expression, parents)
        match expression:
            case ast.Name(id=name):
                binding = self.named_class(file_path, name, scopes)
                return binding.symbol if isinstance(binding, (NamedClass, OtherClass)) else None
            case ast.Attribute(value=ast.Name(id=module), attr=name):
                binding = self.named_class(file_path, module, scopes)
                if not isinstance(binding, OtherModule):
                    return None
                provider = self.snapshot.module_import_graph.unique_source_file_for_module_name(binding.symbol)
                found = None if provider is None else self.named_class(
                    provider.file_path, name, (self.snapshot.module_nodes_by_file_path[provider.file_path],),
                )
                return found.symbol if isinstance(found, (NamedClass, OtherClass)) else None
        return None

    def declared_class(self, file_path: str, qualname: str) -> ClassBinding | None:
        """A class the scan declares at this file and qualname: the family's, or another's."""

        family = self.family_declarations.get((file_path, qualname))
        if family is not None:
            return NamedClass(family)
        other = self.class_declarations.get((file_path, qualname))
        return None if other is None else OtherClass(other)

    @cached_property
    def class_declarations(self) -> dict[tuple[str, str], str]:
        classes = self.snapshot.compact_class_index.classes_by_symbol
        return {(declaration.file_path, declaration.qualname): symbol for symbol, declaration in classes.items()}

    def _ancestor_keeps_shadowed_member(self, symbol: str) -> bool:
        """Whether `symbol` is an ancestor intentionally keeping the old name (shadow-only rename)."""

        del symbol
        return False

    def _all_kept_by_ancestors(
        self,
        symbols: tuple[str, ...],
        *,
        inside: tuple[str, ...],
        non_nominal: bool,
    ) -> bool:
        if non_nominal or inside:
            return False
        return all(
            not self.may_be_family(symbol) or self._ancestor_keeps_shadowed_member(symbol)
            for symbol in symbols
        )

    def answers(
        self,
        symbols: tuple[str, ...],
        where: str,
        *,
        non_nominal: bool = False,
        member_name: str | None = None,
    ) -> bool:
        """Whether a receiver of these classes calls the method: every branch is
        in the family (`True`), no branch can hold a family instance (`False`),
        or a branch may hold a family instance without guaranteeing it
        (`NeedsInput`)."""

        attr_name = self.name if member_name is None else member_name
        inside = tuple(symbol for symbol in symbols if symbol in self.family)
        if symbols and len(inside) == len(symbols):
            return True
        if not symbols:
            raise NeedsInput(
                f"{where} reads {attr_name!r} on a receiver typed by no declaration; "
                "it needs an annotation that says which class answers",
                NeededInput.SOURCE_CHANGE,
            )
        if not non_nominal and not any(self.may_be_family(symbol) for symbol in symbols):
            return False
        if self._all_kept_by_ancestors(symbols, inside=inside, non_nominal=non_nominal):
            return False
        raise NeedsInput(
            f"{where} reads {attr_name!r} on a receiver that may be {symbols!r}, "
            f"which can hold a `{self.symbol}` instance without guaranteeing it; "
            "it needs a narrowed or family-typed receiver",
            NeededInput.SOURCE_CHANGE,
        )

    def bound_class(
        self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...],
    ) -> ClassBinding | None:
        """The class a call receiver names by its binding, when it names one. A plain
        method's calls are spelled on instances, so only a bare name can name one."""

        if not isinstance(receiver, ast.Name):
            return None
        return self.named_class(file_path, receiver.id, scopes)

    def admits(self, binding: ReceiverBinding, where: str) -> None:
        """Raise for a call whose receiver would change what the method means: it needs input."""

    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
        """The reference as a use the method answers: a method is answered by a call
        alone, since any other reference would lose it."""

        return site.answer(self, binding)

    def answering_calls(
        self,
        *,
        prevalidate_use: Callable[[AnsweredUse], object] | None = None,
    ) -> tuple[AnsweredUse, ...]:
        """The uses the member answers, each receiver typed by the class binding, the
        declarations or the checker."""

        return self.answered_uses(
            self.reaching(self.references(), prevalidate_use=prevalidate_use)
        )

    def answering_calls_by_keyword(self, keyword: str) -> tuple[AnsweredUse, ...]:
        """The uses the member answers that can pass `keyword` by name. A call passing
        neither it nor `**` is unchanged by renaming the parameter, so its receiver needs
        no typing."""

        return self.answered_uses(
            self.reaching(
                [
                    receiver
                    for receiver in self.references()
                    if receiver.may_pass_keyword(keyword)
                ]
            )
        )

    def answered_uses(
        self, reached: Sequence[tuple[TypedReceiver, ReceiverBinding]],
        *, additional: Sequence[AnsweredUse] = (),
    ) -> tuple[AnsweredUse, ...]:
        """Validate all answered uses together, including separately bound invocations."""

        answering = (
            *(self.answer(receiver.site, binding) for receiver, binding in reached if receiver.site),
            *additional,
        )
        identities_by_node: dict[ast.AST, set[int]] = {}
        for use in answering:
            identities_by_node.setdefault(use.node, set()).add(id(use))
        visited: set[ast.AST] = set()
        for site in answering:
            if site.node in visited:
                continue
            for node in ast.walk(site.node):
                identities = identities_by_node.get(node)
                if identities and (len(identities) > 1 or id(site) not in identities):
                    raise ValueError(f"{site.where} nests one answered use inside another")
            visited.add(site.node)
        return answering

    @cached_property
    def _family_reachable_file_paths(self) -> frozenset[str] | None:
        """Scanned files that can hold a runtime instance of `self.family` through
        declaration, import, producer return, or transitive callee flow.

        Returns ``None`` when no scanned module outside `self.family`'s declarations
        produces or references the family (conservative fallback for library-only
        classes and single-module tests).
        """

        snapshot = self.snapshot
        if len(snapshot.parsed_modules) <= 1:
            return None
        adjacency = _snapshot_import_adjacency(snapshot)
        graph = snapshot.module_import_graph
        classes = snapshot.compact_class_index.classes_by_symbol

        declaring_modules: set[str] = set()
        family_names: set[str] = set()
        reexport_family: dict[str, set[str]] = {}
        reexport_ancestors: dict[str, set[str]] = {}
        tracked_declaring_modules: set[str] = set()

        for symbol in self.family:
            cls = classes.get(symbol)
            if cls is None:
                continue
            mod_name = adjacency.module_by_file.get(cls.file_path)
            if mod_name is None:
                continue
            short = cls.qualname.split(".", 1)[0]
            declaring_modules.add(mod_name)
            tracked_declaring_modules.add(mod_name)
            family_names.add(short)
            reexport_family.setdefault(mod_name, set()).add(short)

        registry_ancestors: set[str] = set()
        ancestor_names: set[str] = set()
        for symbol in self.lineage - self.family:
            cls = classes.get(symbol)
            if cls is None:
                continue
            has_custom_meta = any(
                meta not in {"ABCMeta", "abc.ABCMeta", "type"}
                for meta in cls.metaclass_names
            )
            has_init_subclass = "__init_subclass__" in cls.direct_declared_member_names
            anc_parsed = adjacency.parsed_by_file.get(cls.file_path)
            uses_subclasses = anc_parsed is not None and "__subclasses__" in anc_parsed.source
            if not (has_custom_meta or has_init_subclass or uses_subclasses):
                continue
            mod_name = adjacency.module_by_file.get(cls.file_path)
            if mod_name is None:
                continue
            short = cls.qualname.split(".", 1)[0]
            registry_ancestors.add(symbol)
            tracked_declaring_modules.add(mod_name)
            ancestor_names.add(short)
            reexport_ancestors.setdefault(mod_name, set()).add(short)

        if not declaring_modules:
            return None

        producers: set[str] = set()
        for mod_name in tracked_declaring_modules:
            parsed = adjacency.parsed_by_module.get(mod_name)
            if parsed is None:
                continue
            fact = parsed.fact(_ModuleSymbolAccessFact)
            if fact.has_module_globals_call:
                producers.add(mod_name)
                continue
            mod_family_names = reexport_family.get(mod_name, frozenset())
            mod_anc_names = reexport_ancestors.get(mod_name, frozenset())
            if _declaring_module_produces_family(
                parsed,
                family_class_names=frozenset(mod_family_names),
                ancestor_class_names=frozenset(mod_anc_names),
            ):
                producers.add(mod_name)

        pending_sources = list(tracked_declaring_modules)
        while pending_sources:
            src_mod = pending_sources.pop()
            src_family = reexport_family.get(src_mod, frozenset())
            src_anc = reexport_ancestors.get(src_mod, frozenset())
            if not src_family and not src_anc:
                continue
            for importer in adjacency.importers_of.get(src_mod, ()):
                if importer in producers:
                    continue
                parsed = adjacency.parsed_by_module.get(importer)
                if parsed is None:
                    continue
                source_file = graph.source_file_for_path(parsed.file_path)
                fact = parsed.fact(_ModuleSymbolAccessFact)
                if any(
                    src_mod in graph.known_import_targets(imported)
                    for imported in fact.import_targets
                ):
                    producers.add(importer)
                    continue
                added_reexport = False
                for level, raw_mod, pairs in fact.from_imports:
                    resolved = source_file.module_path_identity.resolve_import_from_module(
                        imported_module=raw_mod,
                        level=level,
                    )
                    if resolved is None:
                        continue
                    if resolved == src_mod:
                        for orig, bound in pairs:
                            if orig == "*":
                                producers.add(importer)
                                if src_family - reexport_family.get(importer, set()):
                                    reexport_family.setdefault(importer, set()).update(src_family)
                                    added_reexport = True
                                if src_anc - reexport_ancestors.get(importer, set()):
                                    reexport_ancestors.setdefault(importer, set()).update(src_anc)
                                    added_reexport = True
                                continue
                            if orig in src_family:
                                if bound in fact.referenced_names:
                                    producers.add(importer)
                                elif bound not in reexport_family.get(importer, set()):
                                    reexport_family.setdefault(importer, set()).add(bound)
                                    added_reexport = True
                            elif orig in src_anc:
                                if bound in fact.non_base_referenced_names:
                                    producers.add(importer)
                                elif bound not in fact.referenced_names and bound not in reexport_ancestors.get(importer, set()):
                                    reexport_ancestors.setdefault(importer, set()).add(bound)
                                    added_reexport = True
                    else:
                        for orig, _bound in pairs:
                            if orig != "*" and f"{resolved}.{orig}" == src_mod:
                                producers.add(importer)
                                break
                if added_reexport:
                    pending_sources.append(importer)

        if not producers:
            return None
        if registry_ancestors or self._family_has_self_or_method_escape():
            escaping = set(producers)
        else:
            escaping = {
                mod_name
                for mod_name in producers
                if mod_name not in adjacency.parsed_by_module
                or self._module_may_escape_family(
                    adjacency.parsed_by_module[mod_name],
                    reexport_family.get(mod_name, set()) | family_names,
                )
            }
        up = _transitive_module_closure(escaping, adjacency.importers_of)
        reachable_mods = declaring_modules | producers | _transitive_module_closure(up, adjacency.imports_of)
        return frozenset(
            adjacency.parsed_by_module[mod_name].file_path
            for mod_name in reachable_mods
            if mod_name in adjacency.parsed_by_module
        )

    def _family_has_self_or_method_escape(self) -> bool:
        """Conservative check: if any class in `self.family` declares methods or a
        self-referential field annotation, instances could escape through method calls
        or field reads, so keep full transitive producer reachability."""

        class_index = self.snapshot.compact_class_index
        classes = class_index.classes_by_symbol
        short_names = frozenset(
            cls.qualname.split(".", 1)[0]
            for symbol in self.family
            if (cls := classes.get(symbol)) is not None
        )
        declaring_files: set[str] = set()
        declaring_lines: dict[str, set[int]] = {}
        for symbol in self.family:
            cls = classes.get(symbol)
            if cls is None:
                continue
            if any(anc not in self.family for anc in class_index.ancestor_symbols(symbol)):
                return True
            declaring_files.add(cls.file_path)
            declaring_lines.setdefault(cls.file_path, set()).add(cls.line)
        for parsed in self.snapshot.parsed_modules:
            if parsed.file_path not in declaring_files:
                continue
            lines = declaring_lines[parsed.file_path]
            syntax = parsed.syntax_index
            parents = parsed.fact(ModuleNodeIndex).parents
            ann_by_node: dict[ast.AST, ast.AnnAssign] = {
                ann: ann for _idx, ann in syntax.indexed_nodes_of_type(ast.AnnAssign)
            }
            funcs_by_node: dict[ast.AST, ast.FunctionDef | ast.AsyncFunctionDef] = {
                **{fn: fn for _idx, fn in syntax.indexed_nodes_of_type(ast.FunctionDef)},
                **{fn: fn for _idx, fn in syntax.indexed_nodes_of_type(ast.AsyncFunctionDef)},
            }
            attrs_by_node: dict[ast.AST, ast.Attribute] = {
                attr: attr for _idx, attr in syntax.indexed_nodes_of_type(ast.Attribute)
            }
            names_by_node: dict[ast.AST, ast.Name] = {
                name: name for _idx, name in syntax.indexed_nodes_of_type(ast.Name)
            }
            load_ctxs = {ctx for _idx, ctx in syntax.indexed_nodes_of_type(ast.Load)}
            for _idx, cls_node in syntax.indexed_nodes_of_type(ast.ClassDef):
                if cls_node.lineno not in lines:
                    continue
                for stmt in cls_node.body:
                    fn = funcs_by_node.get(stmt)
                    if fn is not None and _method_may_escape_self(
                        fn, parents, attrs_by_node, names_by_node, load_ctxs
                    ):
                        return True
                    ann = ann_by_node.get(stmt)
                    if ann is None:
                        continue
                    if any(
                        ExpressionReference.decoded(n).terminal_name in short_names
                        for n in ast.walk(ann.annotation)
                    ):
                        return True
        return False

    def _module_may_escape_family(
        self,
        parsed: ParsedModule,
        family_names: set[str],
    ) -> bool:
        """Whether a producer module may let an instance of `self.family` escape to
        importers or external callees. Returns False only when every mention of the
        family is confined to local variables inside functions/methods whose only uses
        are attribute accesses (`v.attr`) or arguments to closed same-module/same-class
        helpers that also never escape."""

        if parsed.has_star_import:
            return True
        local_names = set(family_names)
        fact = parsed.fact(_ModuleSymbolAccessFact)
        for _level, _raw_mod, pairs in fact.from_imports:
            for orig, bound in pairs:
                if orig in family_names:
                    local_names.add(bound)

        index = parsed.fact(ModuleNodeIndex)
        parents = index.parents
        syntax = parsed.syntax_index
        funcs_by_node: dict[ast.AST, ast.FunctionDef | ast.AsyncFunctionDef] = {
            **{fn: fn for _i, fn in syntax.indexed_nodes_of_type(ast.FunctionDef)},
            **{fn: fn for _i, fn in syntax.indexed_nodes_of_type(ast.AsyncFunctionDef)},
        }
        classes_by_node: dict[ast.AST, ast.ClassDef] = {
            cls: cls for _i, cls in syntax.indexed_nodes_of_type(ast.ClassDef)
        }
        attrs_by_node: dict[ast.AST, ast.Attribute] = {
            attr: attr for _i, attr in syntax.indexed_nodes_of_type(ast.Attribute)
        }
        calls_by_node: dict[ast.AST, ast.Call] = {call: call for call in index.calls}
        ann_by_node: dict[ast.AST, ast.AnnAssign] = {
            ann: ann for _i, ann in syntax.indexed_nodes_of_type(ast.AnnAssign)
        }
        load_ctxs = {ctx for _i, ctx in syntax.indexed_nodes_of_type(ast.Load)}
        load_names = tuple(
            node
            for _i, node in syntax.indexed_nodes_of_type(ast.Name)
            if node.ctx in load_ctxs
        )

        seeded_vars: dict[ast.FunctionDef | ast.AsyncFunctionDef, set[str]] = {}
        for name_node in load_names:
            if name_node.id not in local_names:
                continue
            owner_fn = _escape_enclosing_function(name_node, parents, funcs_by_node)
            if owner_fn is None:
                return True
            if _is_return_annotation_node(name_node, owner_fn, parents):
                return True
            if _is_param_or_local_annotation(name_node, owner_fn, parents, ann_by_node):
                param_name = _annotated_param_name(name_node, owner_fn, parents)
                if param_name is not None:
                    seeded_vars.setdefault(owner_fn, set()).add(param_name)
                continue
            bound_var = _local_var_assigned_from_family_call(name_node, parents, calls_by_node)
            if bound_var is None:
                return True
            seeded_vars.setdefault(owner_fn, set()).add(bound_var)

        if not seeded_vars:
            return False

        names_by_fn: dict[ast.FunctionDef | ast.AsyncFunctionDef, list[ast.Name]] = {}
        for name_node in load_names:
            owner_fn = _escape_enclosing_function(name_node, parents, funcs_by_node)
            if owner_fn is not None:
                names_by_fn.setdefault(owner_fn, []).append(name_node)

        dynamic_scope_fns: set[ast.FunctionDef | ast.AsyncFunctionDef] = set()
        for call in index.calls:
            if (ExpressionReference.decoded(call.func).terminal_name or "") in _DYNAMIC_SCOPE_CALLS:
                owner_fn = _escape_enclosing_function(call, parents, funcs_by_node)
                if owner_fn is not None:
                    dynamic_scope_fns.add(owner_fn)

        module_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
            fn.name: fn
            for stmt in parsed.module.body
            if (fn := funcs_by_node.get(stmt)) is not None
        }
        class_methods = self._closed_class_methods_in_module(parsed, funcs_by_node)
        checked_vars: dict[ast.FunctionDef | ast.AsyncFunctionDef, set[str]] = {}
        pending: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = [
            (fn, var) for fn, vars_set in seeded_vars.items() for var in vars_set
        ]
        while pending:
            fn, var = pending.pop()
            seen = checked_vars.setdefault(fn, set())
            if var in seen:
                continue
            seen.add(var)
            if fn in dynamic_scope_fns:
                return True
            owner_class = _escape_enclosing_class(fn, parents, classes_by_node)
            allowed_methods = class_methods.get(owner_class, {}) if owner_class is not None else {}
            for read in names_by_fn.get(fn, ()):
                if read.id != var:
                    continue
                parent = parents.get(read)
                if parent is None:
                    return True
                attr_parent = attrs_by_node.get(parent)
                if attr_parent is not None and attr_parent.value is read:
                    continue
                target = _same_module_call_forwarding_param(
                    read, parents, calls_by_node, allowed_methods, module_funcs
                )
                if target is None:
                    return True
                target_fn, target_param = target
                if target_param not in checked_vars.get(target_fn, set()):
                    pending.append((target_fn, target_param))
        return False

    def _closed_class_methods_in_module(
        self,
        parsed: ParsedModule,
        funcs_by_node: Mapping[ast.AST, ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> dict[ast.ClassDef, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
        """For each class declared in `parsed` with no subclasses outside `parsed`,
        map its direct method names to their function definition nodes."""

        class_index = self.snapshot.compact_class_index
        classes_by_symbol = class_index.classes_by_symbol
        by_line = {
            cls.line: symbol
            for symbol, cls in classes_by_symbol.items()
            if cls.file_path == parsed.file_path
        }
        closed: dict[ast.ClassDef, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        for _idx, cls_node in parsed.syntax_index.indexed_nodes_of_type(ast.ClassDef):
            symbol = by_line.get(cls_node.lineno)
            if symbol is None:
                continue
            if any(
                (desc := classes_by_symbol.get(desc_sym)) is None
                or desc.file_path != parsed.file_path
                for desc_sym in class_index.descendant_symbols(symbol)
            ):
                continue
            closed[cls_node] = {
                fn.name: fn
                for stmt in cls_node.body
                if (fn := funcs_by_node.get(stmt)) is not None
            }
        return closed

    def references(self) -> list[TypedReceiver]:
        """Every attribute reference spelling the member's name, each with its receiver
        to type; a string reaching it needs input, and a `super()` read from the family
        is `super_read`'s to answer."""

        snapshot = self.snapshot
        reachable_paths = self._family_reachable_file_paths
        attr_pattern = re.compile(
            rf"(?:\.\s*{re.escape(self.name)}\b|['\"]{re.escape(self.name)}['\"])"
        )
        receivers: list[TypedReceiver] = []
        for parsed in snapshot.parsed_modules:
            if reachable_paths is not None and parsed.file_path not in reachable_paths:
                continue
            source = parsed.source
            if self.name not in source or attr_pattern.search(source) is None:
                continue
            index = parsed.fact(ModuleNodeIndex)
            parents = index.parents
            for call in index.calls:
                if dynamic_access(call, self.name):
                    self.reached_by_string(f"{parsed.file_path}:{call.lineno}")
            for node in index.attributes_by_attr.get(self.name, ()):
                if node is self.method:
                    continue
                where = f"{parsed.file_path}:{node.lineno}"
                parent = parents.get(node)
                site = MethodReference.at_attribute(parsed.file_path, node, parent)
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and (
                    node.value.func.id == "super"
                ):
                    self.collect_super_references(
                        TypedReceiver(parsed, node.value, node, where, site), parents, receivers,
                    )
                    continue
                receivers.append(TypedReceiver(parsed, node.value, node, where, site))
        return receivers

    def reached_by_string(self, where: str) -> None:
        """A call at `where` that reaches the member by a string (`getattr(x, "name")`):
        by default the proof needs it gone, since no receiver typing sees it."""

        raise ValueError(f"{where} reaches {self.name!r} by a string")

    def collect_super_references(
        self, receiver: TypedReceiver, parents: Mapping[ast.AST, ast.AST],
        receivers: list[TypedReceiver],
    ) -> None:
        """Apply the family policy eagerly at the original reference traversal cut."""
        if _enclosing_class(
            self.snapshot, receiver.parsed.file_path, receiver.anchor, parents,
        ) in self.family:
            receivers.append(self.super_read(receiver))

    def super_read(self, receiver: TypedReceiver) -> TypedReceiver:
        """A `super()` read of the member from inside the family: by default the proof
        needs it gone, since the call leaves the family's dispatch for an ancestor's."""

        raise ValueError(f"{receiver.where} reaches {self.name!r} through super()")

    def _attribute_name_is_mutated(self, name: str) -> bool:
        """Whether `name` is assigned or deleted as an attribute anywhere in the snapshot."""

        cache: dict[str, bool] = self.snapshot.retained_operation_derivation(
            ("answered_method_mutated_attr_cache",), dict
        )
        cached = cache.get(name)
        if cached is not None:
            return cached
        attr_pattern = re.compile(rf"\.\s*{re.escape(name)}\b")
        mutated = False
        for parsed in self.snapshot.parsed_modules:
            source = parsed.source
            if name not in source or attr_pattern.search(source) is None:
                continue
            if name in parsed.fact(_ModuleMutatedAttributesFact).names:
                mutated = True
                break
        cache[name] = mutated
        return mutated

    def _receiver_is_bound_once(self, parsed: ParsedModule, read: ast.Name) -> bool:
        index = parsed.fact(ModuleNodeIndex)
        if index.bound_once(read):
            return True
        name = read.id
        if (
            name not in parsed.fact(_ModuleSingleBoundNamesFact).names
            or self._attribute_name_is_mutated(name)
        ):
            return False
        node: ast.AST | None = index.parents.get(read)
        while node is not None and not isinstance(node, ast.Module):
            match node:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                    if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node):
                        return False
                    body = node.body if isinstance(node.body, list) else [node.body]
                    collector = ScopeBindingCollector()
                    for statement in body:
                        collector.visit(statement)
                    if name in collector.binding_nodes:
                        return False
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    collector = ScopeBindingCollector()
                    for generator in node.generators:
                        collector.visit(generator.target)
                    if name in collector.binding_nodes:
                        return False
                case ast.ClassDef():
                    collector = ScopeBindingCollector()
                    for statement in node.body:
                        collector.visit(statement)
                    if name in collector.binding_nodes:
                        return False
            node = index.parents.get(node)
        return True

    def _is_unbound_module_dunder(self, parsed: ParsedModule, read: ast.Name) -> bool:
        """Whether `read` refers to an unbound Python module dunder (never a scanned class instance)."""

        name = read.id
        if name not in _MODULE_BUILTIN_DUNDERS or self._attribute_name_is_mutated(name):
            return False
        index = parsed.fact(ModuleNodeIndex)
        node: ast.AST | None = index.parents.get(read)
        while node is not None:
            match node:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                    if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node):
                        return False
                    body = node.body if isinstance(node.body, list) else [node.body]
                    collector = ScopeBindingCollector()
                    for statement in body:
                        collector.visit(statement)
                    if name in collector.binding_nodes:
                        return False
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    collector = ScopeBindingCollector()
                    for generator in node.generators:
                        collector.visit(generator.target)
                    if name in collector.binding_nodes:
                        return False
                case ast.ClassDef() | ast.Module():
                    collector = ScopeBindingCollector()
                    for statement in node.body:
                        collector.visit(statement)
                    if name in collector.binding_nodes:
                        return False
            node = index.parents.get(node)
        return True

    @staticmethod
    def _multi_bound_value_spans(
        parsed: ParsedModule, read: ast.AST, name: str
    ) -> tuple[ReceiverSpan, ...] | None:
        """Every value span bound to local `name` across its defining function scope (and any
        nested `nonlocal` writers), when every binding maps cleanly to a type-checkable expression."""
        index = parsed.fact(ModuleNodeIndex)
        parents = index.parents
        defining_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        current: ast.AST | None = parents.get(read)
        while current is not None and not isinstance(current, ast.Module):
            match current:
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    collector = ScopeBindingCollector()
                    for generator in current.generators:
                        collector.visit(generator.target)
                    if name in collector.binding_nodes:
                        return None
                case ast.Lambda() | ast.ClassDef():
                    return None
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(current):
                        return None
                    collector = ScopeBindingCollector()
                    for statement in current.body:
                        collector.visit(statement)
                    if name in collector.global_names:
                        return None
                    if name in collector.nonlocal_names:
                        current = parents.get(current)
                        continue
                    if name in collector.binding_nodes:
                        defining_fn = current
                        break
            current = parents.get(current)
        if defining_fn is None:
            return None
        binding_scopes: list[ast.FunctionDef | ast.AsyncFunctionDef] = [defining_fn]
        # Include any nested functions that write to this binding via `nonlocal`.
        pending: list[ast.AST] = list(defining_fn.body)
        while pending:
            item = pending.pop()
            match item:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    nested_collector = ScopeBindingCollector()
                    for statement in item.body:
                        nested_collector.visit(statement)
                    if name in nested_collector.global_names:
                        return None
                    if name in nested_collector.nonlocal_names:
                        binding_scopes.append(item)
                        pending.extend(item.body)
                case ast.ClassDef() | ast.Lambda():
                    continue
                case _:
                    pending.extend(ast.iter_child_nodes(item))
        spans: list[ReceiverSpan] = []
        for scope in binding_scopes:
            collector = ScopeBindingCollector()
            for statement in scope.body:
                collector.visit(statement)
            if name in collector.global_names:
                return None
            for binding_node in collector.binding_nodes.get(name, ()):
                parent = parents.get(binding_node)
                match parent:
                    case ast.Assign(targets=[target], value=rhs) if target is binding_node:
                        spans.append(ReceiverSpan.of(parsed.file_path, rhs))
                    case ast.AnnAssign(target=target, value=rhs) if (
                        target is binding_node and rhs is not None
                    ):
                        spans.append(ReceiverSpan.of(parsed.file_path, rhs))
                    case ast.For(target=target) | ast.AsyncFor(target=target) if (
                        target is binding_node
                    ):
                        spans.append(ReceiverSpan.of(parsed.file_path, binding_node))
                    case ast.AugAssign(target=target) if target is binding_node:
                        spans.append(ReceiverSpan.of(parsed.file_path, binding_node))
                    case ast.Tuple(elts=target_elts) if isinstance(
                        parents.get(parent), ast.Assign
                    ):
                        assign_node = parents.get(parent)
                        if (
                            not isinstance(assign_node, ast.Assign)
                            or len(assign_node.targets) != 1
                            or assign_node.targets[0] is not parent
                        ):
                            return None
                        match_pos = next(
                            (idx for idx, elt in enumerate(target_elts) if elt is binding_node),
                            None,
                        )
                        if match_pos is None:
                            return None
                        match assign_node.value:
                            case ast.Tuple(elts=value_elts) if (
                                len(value_elts) == len(target_elts)
                                and not any(isinstance(elt, ast.Starred) for elt in target_elts)
                                and not any(isinstance(elt, ast.Starred) for elt in value_elts)
                            ):
                                spans.append(ReceiverSpan.of(parsed.file_path, value_elts[match_pos]))
                            case _:
                                spans.append(ReceiverSpan.of(parsed.file_path, binding_node))
                    case _:
                        return None
        return tuple(dict.fromkeys(spans)) if spans else None

    def reaching(
        self,
        receivers: Sequence[TypedReceiver],
        *,
        prevalidate_use: Callable[[AnsweredUse], object] | None = None,
    ) -> list[tuple[TypedReceiver, ReceiverBinding]]:
        """The receivers that are the family, each with what binds it: by the class
        binding, the declarations, then the snapshot's type checker for the rest. A
        receiver typed as some family classes and some others needs input."""

        declared = self.declared_reach(receivers)
        reached = list(declared.reached)
        undeclared = declared.undeclared
        multi_undeclared = declared.multi_undeclared
        blocking_needs = list(declared.blocking_needs)
        untyped: list[ValueError] = []
        snapshot = self.snapshot
        if undeclared or multi_undeclared:
            if blocking_needs:
                NeedsInput.refuse_all(
                    [NeedsInput(need, NeededInput.SOURCE_CHANGE) for need in blocking_needs]
                )
            if reached:
                declared_uses = self.answered_uses(reached)
                if prevalidate_use is not None:
                    for use in declared_uses:
                        prevalidate_use(use)
            all_spans: list[ReceiverSpan] = list(undeclared)
            for _receiver, extra_spans, _initial_verdicts in multi_undeclared:
                all_spans.extend(extra_spans)
            answers = snapshot.type_checker.receiver_types(tuple(dict.fromkeys(all_spans)))
            for span, receiver in undeclared.items():
                try:
                    inferred = answers[span].require_inferred(receiver.where)
                except NeedsInput as missing:
                    untyped.append(missing)
                    continue
                try:
                    if self.inferred_answers(inferred, receiver):
                        reached.append((receiver, ReceiverBinding(self.symbol)))
                except NeedsInput as missing:
                    blocking_needs.append(str(missing))
            for receiver, extra_spans, initial_verdicts in multi_undeclared:
                verdicts: list[bool] = list(initial_verdicts)
                for span in extra_spans:
                    try:
                        inferred = answers[span].require_inferred(
                            f"{receiver.where}: for a binding of `{ast.unparse(receiver.expression)}`"
                        )
                    except NeedsInput as missing:
                        untyped.append(missing)
                        break
                    try:
                        verdicts.append(self.inferred_answers(inferred, receiver))
                    except NeedsInput as missing:
                        blocking_needs.append(str(missing))
                        break
                else:
                    if verdicts and all(verdicts):
                        reached.append((receiver, ReceiverBinding(self.symbol)))
                    elif any(verdicts):
                        blocking_needs.append(
                            f"{receiver.where} reads `{ast.unparse(receiver.expression)}`, whose "
                            f"bindings include both `{self.symbol}` and another type"
                        )
        NeedsInput.refuse_all(
            [*untyped, *(NeedsInput(need, NeededInput.SOURCE_CHANGE) for need in blocking_needs)]
        )
        self._verify_reached_receivers(reached)
        return reached

    def _verify_reached_receivers(
        self,
        reached: Sequence[tuple[TypedReceiver, ReceiverBinding]],
    ) -> None:
        """Verify that no reached receiver relies on an unchecked `cast(...)`, a
        contradicted local annotation/default, or a holder field populated outside
        `self.family` (for instance inside `typing.Annotated[...]` metadata, which
        mypy never type-checks)."""

        refused: list[ValueError] = []
        for receiver, binding in reached:
            binding.verify_soundness(self, receiver, refused)
        NeedsInput.refuse_all(refused)

    def _verify_receiver_soundness(
        self,
        receiver: TypedReceiver,
        refused: list[ValueError],
    ) -> None:
        typing = self.snapshot.declared_receiver_typing
        classes = self.snapshot.compact_class_index.classes_by_symbol
        path = ProbeOwnerResolver.of(receiver.parsed).owner(receiver.expression).path
        if not path.steps:
            for cast_root in path.root.cast_roots():
                cast_val = cast_root.value.declared(typing)
                val_syms = cast_val.class_symbols()
                if not val_syms or any(sym not in self.family for sym in val_syms):
                    refused.append(
                        NeedsInput(
                            f"{receiver.where} reads {self.name!r} through unchecked "
                            f"`cast({cast_root.annotation}, ...)`, whose value is not "
                            f"proved to be in `{self.symbol}`'s family",
                            NeededInput.PROOF,
                        )
                    )
        receiver_ident = ExpressionReference.decoded(receiver.expression).identifier
        if receiver_ident is not None:
            local_reason = self._local_binding_violation(
                receiver.parsed, receiver.expression, receiver_ident
            )
            if local_reason is not None:
                refused.append(
                    NeedsInput(
                        f"{receiver.where} reads {self.name!r} on `{receiver_ident}`, "
                        f"which {local_reason}",
                        NeededInput.PROOF,
                    )
                )
        holder_fields: list[tuple[str, str]] = []
        for branch in path.branch_paths_with():
            current = branch.root.declared(typing)
            root_syms = current.class_symbols()
            if root_syms and all(sym in self.family for sym in root_syms):
                for holder_sym in branch.root.called_holder_symbols(typing):
                    if holder_sym in classes:
                        holder_fields.extend(self._holder_family_fields(holder_sym))
            for step in branch.steps:
                next_type = step.applied(current, typing)
                next_syms = next_type.class_symbols()
                if next_syms and all(sym in self.family for sym in next_syms):
                    step.collect_holder_fields(
                        current, classes, self._holder_family_fields, holder_fields
                    )
                current = next_type
        for holder_sym, field_name in dict.fromkeys(holder_fields):
            violation = self._holder_field_violation(holder_sym, field_name)
            if violation is not None:
                refused.append(
                    NeedsInput(
                        f"{receiver.where} reads {self.name!r} through "
                        f"`{holder_sym}.{field_name}`, which {violation}",
                        NeededInput.PROOF,
                    )
                )

    def _holder_family_fields(self, holder_symbol: str) -> tuple[tuple[str, str], ...]:
        """Declared fields on `holder_symbol`'s MRO whose resolved type lies in `self.family`."""

        typing = self.snapshot.declared_receiver_typing
        mro = self.snapshot.compact_class_index.declared_mro_authority.resolve(holder_symbol).mro_type
        if mro is None:
            return ()
        receiver_instance = DeclaredInstance((holder_symbol,))
        seen_names: set[str] = set()
        found: list[tuple[str, str]] = []
        for decl in mro.declarations:
            for member in decl.direct_member_declarations:
                if member.name in seen_names:
                    continue
                seen_names.add(member.name)
                member_syms = typing.member_read(
                    holder_symbol, member.name, receiver_instance
                ).class_symbols()
                if member_syms and all(sym in self.family for sym in member_syms):
                    found.append((holder_symbol, member.name))
        return tuple(found)

    def _local_binding_violation(
        self, parsed: ParsedModule, read: ast.expr, name: str
    ) -> str | None:
        """Check whether an annotated assignment RHS or parameter default for `name`
        in its enclosing function puts a value outside `self.family` into `name`."""

        node_index = parsed.fact(ModuleNodeIndex)
        parents = node_index.parents
        fn = next(FunctionDefinition.within((node_index.scope_of(read),)), None)
        if fn is None:
            return None
        for default in _parameter_defaults_for_name(fn.args, name):
            reason = self._value_outside_family_reason(
                parsed, default, parents, unchecked=_is_unchecked_by_mypy(parsed, default, node_index)
            )
            if reason is not None:
                return reason
        scope = ScopeBindingCollector()
        for statement in fn.body:
            scope.visit(statement)
        for bound_node in scope.binding_nodes.get(name, ()):
            ann_assign = next(AnnotatedAssignment.within((parents.get(bound_node),)), None)
            if ann_assign is not None and ann_assign.target is bound_node:
                rhs = _SoundnessAstProbe.ann_assign_value(ann_assign)
                if rhs is not None:
                    reason = self._value_outside_family_reason(
                        parsed,
                        rhs,
                        parents,
                        unchecked=_is_unchecked_by_mypy(parsed, rhs, node_index),
                    )
                    if reason is not None:
                        return reason
        return None

    def _value_outside_family_reason(
        self,
        parsed: ParsedModule,
        expression: ast.expr,
        parents: Mapping[ast.AST, ast.AST],
        *,
        unchecked: bool,
    ) -> str | None:
        """Return why `expression` can hold a non-None runtime value outside `self.family`,
        or None when proved inside `self.family` (or left to mypy in checked code)."""

        if ast.unparse(expression) == "None":
            return None
        direct_sym = self.class_symbol(parsed.file_path, expression, parents)
        if direct_sym is not None:
            if direct_sym in self.family:
                return None
            return (
                f"{parsed.file_path}:{expression.lineno} populates with `{direct_sym}` "
                f"(outside `{self.symbol}`'s family)"
            )
        typing = self.snapshot.declared_receiver_typing
        declared = ProbeOwnerResolver.of(parsed).owner(expression).path.declared(typing)
        outside = declared.outside_family_symbols(self.family)
        if outside is not None:
            if not outside:
                return None
            if unchecked or not any(self.may_be_family(sym) for sym in outside):
                return (
                    f"{parsed.file_path}:{expression.lineno} populates with "
                    f"`{', '.join(outside)}` (outside `{self.symbol}`'s family)"
                )
            return None
        if unchecked:
            return (
                f"{parsed.file_path}:{expression.lineno} populates in unchecked code with "
                f"`{ast.unparse(expression)}` (not proved to be in `{self.symbol}`'s family)"
            )
        return None

    def _holder_field_violation(self, holder_symbol: str, field_name: str) -> str | None:
        """Whether any construction, default, `replace(...)`, or attribute write in the
        snapshot populates `holder_symbol.<field_name>` outside `self.family`."""

        cache_key = ("answered_method_holder_field_violation", self.symbol, holder_symbol, field_name)
        return self.snapshot.retained_operation_derivation(
            cache_key,
            lambda: self._compute_holder_field_violation(holder_symbol, field_name),
        )

    def _compute_holder_field_violation(self, holder_symbol: str, field_name: str) -> str | None:
        typing = self.snapshot.declared_receiver_typing
        declared_field = typing.member_read(
            holder_symbol, field_name, DeclaredInstance((holder_symbol,))
        )
        field_syms = declared_field.class_symbols()
        if not field_syms or not all(sym in self.family for sym in field_syms):
            return None
        compact = self.snapshot.compact_class_index
        classes = compact.classes_by_symbol
        holder_family = frozenset((holder_symbol, *compact.descendant_symbols(holder_symbol)))
        slots_by_sub: dict[str, tuple[int | None, str]] = {}
        for sub_sym in holder_family:
            slot = _constructor_field_slot(self.snapshot, sub_sym, field_name)
            if slot is not None:
                slots_by_sub[sub_sym] = slot
            sub_decl = classes.get(sub_sym)
            if sub_decl is None:
                continue
            sub_parsed = self.snapshot.parsed_module_for_source_path(sub_decl.file_path)
            sub_index = sub_parsed.fact(ModuleNodeIndex)
            for default_expr in _class_field_default_values(
                self.snapshot, sub_decl.file_path, sub_decl.qualname, field_name
            ):
                reason = self._value_outside_family_reason(
                    sub_parsed,
                    default_expr,
                    sub_index.parents,
                    unchecked=_is_unchecked_by_mypy(sub_parsed, default_expr, sub_index),
                )
                if reason is not None:
                    return reason
        short_names = frozenset(
            classes[sym].simple_name for sym in holder_family if sym in classes
        )
        field_mutated = self._attribute_name_is_mutated(field_name)
        proof = self.snapshot.module_binding_proof
        for parsed in self.snapshot.parsed_modules:
            source = parsed.source
            has_holder = any(name in source for name in short_names)
            has_replace = "replace" in source and field_name in source
            has_write = field_mutated and field_name in source
            if not (has_holder or has_replace or has_write):
                continue
            node_index = parsed.fact(ModuleNodeIndex)
            parents = node_index.parents
            if has_holder or has_replace:
                for _idx, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call):
                    if has_holder:
                        callee_ref = ExpressionReference.decoded(call.func).referenced
                        witness = proof.reference_or_builtin_witness_at(
                            parsed, callee_ref, line=call.lineno
                        )
                        target_sym = (
                            witness.qualified_name
                            if witness is not None and witness.qualified_name in holder_family
                            else None
                        )
                        if target_sym is None:
                            direct_cls = self.class_symbol(parsed.file_path, call.func, parents)
                            if direct_cls in holder_family:
                                target_sym = direct_cls
                        if target_sym is not None and target_sym in slots_by_sub:
                            pos_idx, kw_name = slots_by_sub[target_sym]
                            in_annotated = _is_in_annotated_metadata(parsed, call, parents, proof)
                            unchecked = in_annotated or _is_unchecked_by_mypy(parsed, call, node_index)
                            keywords = CallKeywords.of(call.keywords)
                            arg: ast.expr | None = keywords.by_name.get(kw_name)
                            if arg is None and pos_idx is not None:
                                if any(StarredArgument.within(call.args[: pos_idx + 1])):
                                    if unchecked:
                                        return (
                                            f"{parsed.file_path}:{call.lineno} passes unpacked "
                                            f"arguments in unchecked code to `{target_sym}`"
                                        )
                                    continue
                                if pos_idx < len(call.args):
                                    arg = call.args[pos_idx]
                            if arg is None:
                                if unchecked and keywords.splats:
                                    return (
                                        f"{parsed.file_path}:{call.lineno} passes unpacked "
                                        f"keywords in unchecked code to `{target_sym}`"
                                    )
                                continue
                            reason = self._value_outside_family_reason(
                                parsed, arg, parents, unchecked=unchecked
                            )
                            if reason is not None:
                                return reason
                    if has_replace:
                        replaced_arg = _replace_field_argument(call, field_name)
                        if replaced_arg is not None:
                            target_syms = (
                                ProbeOwnerResolver.of(parsed)
                                .owner(call.args[0])
                                .resolved(typing)
                                .class_symbols()
                            )
                            if any(sym in holder_family for sym in target_syms):
                                unchecked = _is_in_annotated_metadata(
                                    parsed, call, parents, proof
                                ) or _is_unchecked_by_mypy(parsed, call, node_index)
                                reason = self._value_outside_family_reason(
                                    parsed, replaced_arg, parents, unchecked=unchecked
                                )
                                if reason is not None:
                                    return reason
            if has_write:
                for _idx, assign in parsed.syntax_index.indexed_nodes_of_type(ast.Assign):
                    for target in assign.targets:
                        access = next(AttributeAccess.within((target,)), None)
                        if access is not None and access.attr == field_name:
                            owner_syms = (
                                ProbeOwnerResolver.of(parsed)
                                .owner(access.value)
                                .resolved(typing)
                                .class_symbols()
                            )
                            if any(sym in holder_family for sym in owner_syms):
                                reason = self._value_outside_family_reason(
                                    parsed,
                                    assign.value,
                                    parents,
                                    unchecked=_is_unchecked_by_mypy(parsed, assign, node_index),
                                )
                                if reason is not None:
                                    return reason
                for _idx, ann_assign in parsed.syntax_index.indexed_nodes_of_type(ast.AnnAssign):
                    rhs = _SoundnessAstProbe.ann_assign_value(ann_assign)
                    if rhs is None:
                        continue
                    access = next(AttributeAccess.within((ann_assign.target,)), None)
                    if access is not None and access.attr == field_name:
                        owner_syms = (
                            ProbeOwnerResolver.of(parsed)
                            .owner(access.value)
                            .resolved(typing)
                            .class_symbols()
                        )
                        if any(sym in holder_family for sym in owner_syms):
                            reason = self._value_outside_family_reason(
                                parsed,
                                rhs,
                                parents,
                                unchecked=_is_unchecked_by_mypy(parsed, ann_assign, node_index),
                            )
                            if reason is not None:
                                return reason
        return None

    def inferred_answers(self, inferred: InferredReceiverType, receiver: TypedReceiver) -> bool:
        """`answers` for a receiver the type checker typed: one it types as no class at all
        (`Any`) needs its annotation fixed, not a new one."""

        member = receiver.member_name(self.name)
        inferred.require_classes(f"{receiver.where} reads {member!r}")
        return self.answers(
            inferred.classes,
            receiver.where,
            non_nominal=not inferred.instances and not inferred.families,
            member_name=member,
        )

    def declared_reach(self, receivers: Sequence[TypedReceiver]) -> _DeclaredReach:
        """What the class bindings and declarations alone say about `receivers`, before
        any type checker: the ones they prove are the family, and the ones only a type
        checker could settle."""

        snapshot = self.snapshot
        typing = snapshot.declared_receiver_typing
        reached: list[tuple[TypedReceiver, ReceiverBinding]] = []
        undeclared: dict[ReceiverSpan, TypedReceiver] = {}
        multi_undeclared: list[tuple[TypedReceiver, tuple[ReceiverSpan, ...], tuple[bool, ...]]] = []
        blocking_needs: list[str] = []
        for receiver in receivers:
            parents = receiver.parsed.fact(ModuleNodeIndex).parents
            if _rebound(receiver.expression, parents):
                rebound_owner = ProbeOwnerResolver.of(receiver.parsed).owner(receiver.expression).resolved(typing)
                rebound_symbols = () if rebound_owner.type_checker_spans() else rebound_owner.class_symbols()
                rebound_initial: tuple[bool, ...] | None = None
                if rebound_symbols and all(symbol in self.family for symbol in rebound_symbols):
                    rebound_initial = (True,)
                elif rebound_symbols and not any(self.may_be_family(symbol) for symbol in rebound_symbols):
                    rebound_initial = (False,)
                multi_spans = (
                    self._multi_bound_value_spans(
                        receiver.parsed, receiver.expression, ast.unparse(receiver.expression)
                    )
                    if rebound_initial is not None
                    else None
                )
                if rebound_initial is not None and multi_spans:
                    multi_undeclared.append((receiver, multi_spans, rebound_initial))
                    continue
                raise NeedsInput(
                    f"{receiver.where} needs a receiver type proof for `{ast.unparse(receiver.expression)}`: "
                    f"its function rebinds it, so cannot prove whether it is `{self.symbol}`",
                    NeededInput.PROOF,
                )
            if isinstance(receiver.expression, ast.Name) and self._is_unbound_module_dunder(
                receiver.parsed, receiver.expression
            ):
                continue
            enclosing = _enclosing_class(snapshot, receiver.parsed.file_path, receiver.anchor, parents)
            bound = self.bound_class(
                receiver.expression, receiver.parsed.file_path, enclosing,
                _name_scopes(receiver.anchor, parents),
            )
            if bound is not None:
                bound.record_if_reaching(reached, receiver)
                continue
            owner = ProbeOwnerResolver.of(receiver.parsed).owner(receiver.expression).resolved(typing)
            spans = owner.type_checker_spans()
            if spans:
                if isinstance(receiver.expression, ast.Name) and not self._receiver_is_bound_once(
                    receiver.parsed, receiver.expression
                ):
                    multi_spans = self._multi_bound_value_spans(
                        receiver.parsed, receiver.expression, receiver.expression.id
                    )
                    if multi_spans is None:
                        raise NeedsInput(
                            f"{receiver.where} reads `{receiver.expression.id}`, which its scope binds "
                            "more than once, so no one type holds every value it has",
                            NeededInput.PROOF,
                        )
                    multi_undeclared.append((receiver, multi_spans, ()))
                    continue
                if isinstance(receiver.expression, ast.Name):
                    call_spans = closed_parameter_call_argument_spans(
                        snapshot, receiver.parsed, receiver.expression
                    )
                    if call_spans is not None:
                        multi_undeclared.append((receiver, call_spans, ()))
                        continue
                undeclared[spans[0]] = receiver
            else:
                symbols = owner.class_symbols()
                if symbols and all(symbol in self.family for symbol in symbols):
                    reached.append((receiver, ReceiverBinding(self.symbol)))
                elif symbols and not any(self.may_be_family(symbol) for symbol in symbols):
                    continue
                elif not symbols:
                    try:
                        self.answers(
                            symbols,
                            receiver.where,
                            member_name=receiver.member_name(self.name),
                        )
                    except NeedsInput as missing:
                        blocking_needs.append(str(missing))
                else:
                    # The declared type overlaps `self.family` without being contained in
                    # it (a superclass, MI sibling with a common subclass, Protocol, or
                    # union). Ask the type checker in case flow-sensitive narrowing
                    # (`isinstance(...)`) narrows this site into or out of `self.family`.
                    if isinstance(receiver.expression, ast.Name) and not self._receiver_is_bound_once(
                        receiver.parsed, receiver.expression
                    ):
                        multi_spans = self._multi_bound_value_spans(
                            receiver.parsed, receiver.expression, receiver.expression.id
                        )
                        if multi_spans is None:
                            raise NeedsInput(
                                f"{receiver.where} reads `{receiver.expression.id}`, which its scope binds "
                                "more than once, so no one type holds every value it has",
                                NeededInput.PROOF,
                            )
                        multi_undeclared.append((receiver, multi_spans, ()))
                        continue
                    undeclared[ReceiverSpan.of(receiver.parsed.file_path, receiver.expression)] = receiver
        return _DeclaredReach(tuple(reached), undeclared, tuple(multi_undeclared), tuple(blocking_needs))

    def _field_literal_names(self, source: _FieldNameSource) -> frozenset[str] | None:
        """Every string a dataclass field is ever given: its default and the argument
        each construction of the class (or a subclass) passes for it, across the
        snapshot. None unless all of them are string literals, the field's position is
        known with no inherited fields before it, and no `replace(..., field=...)`
        rewrites it."""

        cache: dict[_FieldNameSource, frozenset[str] | None] = (
            self.snapshot.retained_operation_derivation(
                ("answered_method_field_literal_names",), dict
            )
        )
        if source not in cache:
            cache[source] = _FieldLiteralNames(self.snapshot, source).names
        return cache[source]

    def attribute_may_spell(self, attribute: str) -> bool:
        """Whether some declaration of `attribute` in the scanned program can hold this
        member's name: a class-body value, a dataclass field (through what its
        constructions give it), a property or method's return, an attribute store or a
        `setattr`. Each must be a literal or an f-string whose literal fragments rule the
        name out; anything else may spell it."""

        if attribute not in self._attribute_verdicts:
            self._attribute_verdicts[attribute] = _AttributeDeclarations(self, attribute).may_spell()
        return self._attribute_verdicts[attribute]

    @cached_property
    def _attribute_verdicts(self) -> dict[str, bool]:
        return {}

    @cached_property
    def is_dataclass_field(self) -> bool:
        """Whether a class whose instances can be the family's (a family class or a scanned
        ancestor of one) declares a dataclass field spelled like the member: only then can
        a name drawn from `dataclasses.fields(value)` of a family instance spell it. A field
        of that name on an unrelated dataclass is that class's own attribute."""

        classes = self.snapshot.compact_class_index.classes_by_symbol
        return any(
            self.name in (classes[symbol].own_dataclass_field_names or ())
            for symbol in self.lineage
            if symbol in classes
        )

    @cached_property
    def spelled_in_strings(self) -> tuple[str, ...]:
        """Where a string literal (not a docstring) spells the member as a whole word or
        a dotted-path part; none when none does, so no name the program cuts from its
        strings can reach it."""

        return self.string_spelling(self.name)

    def string_spelling(self, name: str) -> tuple[str, ...]:
        """Every string literal (not a docstring) that spells `name` as a whole word or a
        dotted-path part."""

        word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        found: list[str] = []
        for parsed in self.snapshot.parsed_modules:
            if name not in parsed.source:
                continue
            index = parsed.fact(ModuleNodeIndex)
            for constant in index.string_constants:
                text = CompactValueExpression.project(constant).constant_string or ""
                if word.search(text) and not _is_docstring(constant, index.parents):
                    found.append(f"{parsed.file_path}:{constant.lineno}")
        return tuple(found)

    def lookups_reaching_family(self) -> tuple[str, ...]:
        """Every attribute lookup by a name that is not a constant that may run on a
        family receiver; such a lookup can reach the member through any string that
        spells it. A lookup that only takes names, or whose receiver this proof
        cannot type, may. All of them at once, so one scan shows every site to answer."""

        found: list[str] = []
        receivers: list[TypedReceiver] = []
        unbounded: list[TypedReceiver] = []
        namespaces: list[TypedReceiver] = []
        unbounded_namespaces: list[TypedReceiver] = []
        passed_name_sites: list[_DynamicLookupSite] = []
        reachable_modules = self._reachable_lookup_modules()
        total_modules = len(reachable_modules)
        last_progress = monotonic()
        for index, parsed in enumerate(reachable_modules, start=1):
            now = monotonic()
            if now - last_progress >= 1.0:
                CodemodProgress.phase(
                    f"reflective lookup for {self.name!r}: scanning {index}/{total_modules} ({parsed.file_path})"
                )
                last_progress = now
            sites = parsed.fact(_DynamicAttributeLookupFact)
            found.extend(sites.unconditional_wheres)
            found.extend(site.receiver.where for site in sites.field_lookups if site.reaches_name(self))
            for site in self.namespace_reads(sites):
                if not site.reaches_name(self):
                    continue
                if not site.names.spells(self):
                    unbounded_namespaces.append(site.receiver)
                    continue
                if next(CallExpression.within((site.receiver.expression,)), None) is not None:
                    found.append(site.receiver.where)
                    continue
                namespaces.append(site.receiver)
            for site in sites.receivers:
                if isinstance(site.names, (_PassedName, _FieldNames, _AttributeName)):
                    passed_name_sites.append(site)
                else:
                    site.names.collect_receiver(self, site.receiver, receivers, unbounded)
        if passed_name_sites:
            CodemodProgress.phase(
                f"reflective lookup for {self.name!r}: filtering {len(passed_name_sites)} deferred lookup site(s)"
            )
            declared_passed = self.declared_reach(
                [site.receiver for site in passed_name_sites]
            )
            possibly_family_ids: set[int] = {
                id(receiver) for receiver, _binding in declared_passed.reached
            }
            possibly_family_ids.update(
                id(receiver) for receiver in declared_passed.undeclared.values()
            )
            possibly_family_ids.update(
                id(receiver) for receiver, _spans, _initial in declared_passed.multi_undeclared
            )
            for site in passed_name_sites:
                if id(site.receiver) in possibly_family_ids:
                    site.names.collect_receiver(self, site.receiver, receivers, unbounded)
        if receivers:
            CodemodProgress.phase(
                f"reflective lookup for {self.name!r}: typing {len(receivers)} lookup receiver(s)"
            )
        try:
            found.extend(receiver.where for receiver, _binding in self.reaching(receivers))
        except ValueError as error:
            found.append(str(error))
        if namespaces:
            CodemodProgress.phase(
                f"reflective lookup for {self.name!r}: typing {len(namespaces)} namespace receiver(s)"
            )
        try:
            found.extend(
                owner.where
                for receiver, binding in self.reaching(namespaces)
                for owner in binding.namespace_owners(receiver)
            )
        except ValueError as error:
            found.append(str(error))
        if unbounded or unbounded_namespaces:
            CodemodProgress.phase(
                f"reflective lookup for {self.name!r}: checking {len(unbounded)} unbounded lookup(s) "
                f"and {len(unbounded_namespaces)} namespace read(s)"
            )
        return (*found, *self._unbounded_lookups_on_family(unbounded, unbounded_namespaces))

    def _reachable_lookup_modules(self) -> tuple[ParsedModule, ...]:
        """Every scanned module that can hold a family instance."""

        reachable_paths = self._family_reachable_file_paths
        if reachable_paths is None:
            return tuple(self.snapshot.parsed_modules)
        return tuple(
            parsed for parsed in self.snapshot.parsed_modules if parsed.file_path in reachable_paths
        )

    def _reachable_lookup_sites(self) -> Iterator[_DynamicAttributeLookupFact]:
        """The dynamic lookup sites of every scanned module that can hold a family instance."""

        for parsed in self._reachable_lookup_modules():
            yield parsed.fact(_DynamicAttributeLookupFact)

    def collect_enumerated_lookup(self, receiver: TypedReceiver, unbounded: list[TypedReceiver]) -> None:
        """Record a `getattr(x, f.name)` over `fields(x)` as blocking; a rename overrides this
        because moving the field moves what the walk reads by construction."""

        unbounded.append(receiver)

    def namespace_reads(self, sites: _DynamicAttributeLookupFact) -> tuple[_DynamicLookupSite, ...]:
        """The module's namespace reads by a name that is not a constant (`vars(x)[k]`) that
        may read the member: a class's namespace holds its methods and properties."""

        return sites.namespaces

    def _unbounded_lookups_on_family(
        self, lookups: Sequence[TypedReceiver], namespaces: Sequence[TypedReceiver],
    ) -> tuple[str, ...]:
        """Where a lookup whose name is not bounded runs on a receiver declared to be the
        family (an instance for an attribute lookup, the class for a namespace read):
        those block. Any other is listed instead: nothing shows its name can be this
        member, so typing its receiver (a whole-repository mypy build) would buy no
        proof of harm, and if it ever does spell the old name it fails loudly at
        runtime."""

        blocking: list[str] = []
        unresolved: list[str] = []
        for lookup in lookups:
            try:
                if self.declared_reach((lookup,)).reached:
                    blocking.append(lookup.where)
                    continue
            except ValueError:
                pass
            unresolved.append(lookup.where)
        for namespace in namespaces:
            try:
                if any(
                    binding.namespace_owners(receiver)
                    for receiver, binding in self.declared_reach((namespace,)).reached
                ):
                    blocking.append(namespace.where)
                    continue
            except ValueError:
                pass
            unresolved.append(namespace.where)
        if unresolved:
            shown = ", ".join(unresolved[:12]) + (f" and {len(unresolved) - 12} more" if len(unresolved) > 12 else "")
            CodemodProgress.phase(
                f"dynamic lookups not bounded, not blocking ({len(unresolved)}): {shown}"
            )
        return tuple(blocking)


@dataclass(frozen=True)
class _DeclaredReach:
    """What class bindings and declarations say about some receivers: the ones they
    prove are the family, and the ones left for a type checker."""

    reached: tuple[tuple[TypedReceiver, ReceiverBinding], ...]
    undeclared: dict[ReceiverSpan, TypedReceiver]
    multi_undeclared: tuple[tuple[TypedReceiver, tuple[ReceiverSpan, ...], tuple[bool, ...]], ...]
    blocking_needs: tuple[str, ...]


@dataclass(frozen=True)
class _FieldNameSource:
    """A lookup whose name is `self.<field>` read inside a method of a top-level class:
    the names it can reach are the values that field is ever given."""

    class_symbol: str
    field: str

    @classmethod
    def read_by(
        cls, module: ParsedModule, names: Sequence[ast.expr], node_index: ModuleNodeIndex
    ) -> _LookupNames:
        """The names a lookup can reach when its one name is `self.<field>` read in a
        method declared directly in a top-level class; open names otherwise."""

        chain = ExpressionReference.decoded(names[0]).attribute_chain if len(names) == 1 else None
        method = None if chain is None or len(chain) != 2 else node_index.scope_of(names[0])
        owner = None if method is None else node_index.scope_of(method)
        owner_class = next(ClassDefinition.within((owner,)), None)
        if owner_class is None or node_index.scope_of(owner) is not None:
            return _OpenNames()
        receiver = _first_parameter(method)
        if chain is None or receiver != chain[0]:
            return _OpenNames()
        return _FieldNames(cls(f"{module.module_name}.{owner_class.name}", chain[1]))


class _LookupNames(ABC):
    """Which attribute names one dynamic lookup can reach."""

    @abstractmethod
    def reaches(self, method: AnsweredMethod) -> bool:
        """Whether a name this lookup can take spells `method`'s member, or cannot be
        ruled out."""

    def spells(self, method: AnsweredMethod) -> bool:
        """Whether a name this lookup is known to take spells the member: a literal, a
        name the family declares, a string the program writes. A lookup whose names are
        not bounded never spells it by this test; it only fails to rule it out."""

        return self.reaches(method)

    def collect_receiver(
        self,
        method: AnsweredMethod,
        receiver: TypedReceiver,
        receivers: list[TypedReceiver],
        unbounded: list[TypedReceiver],
    ) -> None:
        if self.spells(method):
            receivers.append(receiver)
        elif self.reaches(method):
            unbounded.append(receiver)

    def collect_followed_enumeration(self, method: AnsweredMethod, where: str, out: list[str]) -> None:
        del method, where, out

    def judged_without_receiver(self, site: _DynamicLookupSite) -> _DynamicLookupSite | None:
        """The site, when its names alone decide it although its receiver is untyped;
        absent when nothing short of the receiver can."""

        return site

    @staticmethod
    def of(module: ParsedModule, names: Sequence[ast.expr], node_index: ModuleNodeIndex) -> _LookupNames:
        closed = _closed_literal_attr_names(names, node_index.parents)
        if closed is not None:
            return _ClosedNames(closed)
        if len(names) == 1:
            origin = _name_origin_of(module, node_index, names[0])
            if origin is not None:
                return origin
        return _FieldNameSource.read_by(module, names, node_index).or_attribute(names)

    def or_attribute(self, names: Sequence[ast.expr]) -> _LookupNames:
        """These names, or the names `<receiver>.<attr>` can hold when nothing narrower
        bounds them; only an open lookup widens to the attribute's declarations."""

        return self


class _UnboundedNames(_LookupNames):
    """A lookup whose names nothing bounds: it may reach a member, and is never known
    to spell one."""

    def spells(self, method: AnsweredMethod) -> bool:
        return False


class _ClassQualnameWalk(_LookupNames):
    """A `getattr(decl, part)` loop resolving a dotted class qualname from `import_module`
    and enforcing `isinstance(decl, type)`: cannot resolve a provably non-`type` member."""

    _NON_TYPE_ANNOTATION_NAMES: ClassVar[frozenset[str]] = frozenset({
        "str", "int", "float", "bool", "bytes", "bytearray", "complex",
        "tuple", "list", "dict", "set", "frozenset", "Path", "PurePath",
        "Decimal", "UUID", "datetime", "date", "time", "timedelta",
        "Literal", "None",
    })
    _TRANSPARENT_WRAPPERS: ClassVar[frozenset[str]] = frozenset({
        "ClassVar", "Final", "Optional", "Annotated", "Required", "NotRequired",
    })

    _ALLOWED_ANNOTATION_TOKENS: ClassVar[frozenset[str]] = (
        _NON_TYPE_ANNOTATION_NAMES | _TRANSPARENT_WRAPPERS | frozenset({"Union"})
    )

    @classmethod
    def _annotation_text_is_non_type(cls, text: str) -> bool:
        if "(" in text or ")" in text:
            return False
        tokens = [
            tok.rsplit(".", 1)[-1]
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text)
        ]
        return (
            bool(tokens)
            and all(tok in cls._ALLOWED_ANNOTATION_TOKENS for tok in tokens)
            and any(tok in cls._NON_TYPE_ANNOTATION_NAMES for tok in tokens)
        )

    @staticmethod
    def _literal_text_is_non_type(text: str) -> bool:
        try:
            ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return False
        return True

    @staticmethod
    def _is_type_guard_source(stmt_src: str, var_name: str) -> bool:
        lines = stmt_src.splitlines()
        if not lines or lines[0].strip() != f"if not isinstance({var_name}, type):":
            return False
        if any(line.startswith("else:") for line in lines[1:]):
            return False
        return any(line.strip().startswith("raise") for line in lines[1:])

    @classmethod
    def matches_call(cls, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool:
        call_src = ast.unparse(call)
        call_match = re.fullmatch(r"getattr\(([A-Za-z_]\w*),\s*([A-Za-z_]\w*)\)", call_src)
        if call_match is None:
            return False
        var_name, part_name = call_match.group(1), call_match.group(2)
        assign = parents.get(call)
        if assign is None:
            return False
        assign_src = ast.unparse(assign)
        if not re.fullmatch(
            rf"{var_name}(?:\s*:\s*[^=]+)?\s*=\s*{re.escape(call_src)}",
            assign_src,
        ):
            return False
        loop = parents.get(assign)
        if loop is None:
            return False
        loop_src = ast.unparse(loop)
        loop_header = loop_src.splitlines()[0].strip()
        if not re.fullmatch(
            rf"for\s+{part_name}\s+in\s+.+\.split\(\s*['\"]\.['\"]\s*\):",
            loop_header,
        ):
            return False
        if len(re.findall(rf"\b{var_name}\b", loop_src)) != 2:
            return False
        parent = parents.get(loop)
        if parent is None:
            return False
        siblings = list(ast.iter_child_nodes(parent))
        if loop not in siblings:
            return False
        loop_idx = siblings.index(loop)
        seeded = False
        for stmt in reversed(siblings[:loop_idx]):
            stmt_src = ast.unparse(stmt)
            init_match = re.fullmatch(
                rf"{var_name}(?:\s*:\s*[^=]+)?\s*=\s*(.+)",
                stmt_src,
                flags=re.DOTALL,
            )
            if init_match is not None:
                seeded = bool(
                    re.match(r"^(?:[A-Za-z_]\w*\.)*import_module\(", init_match.group(1).strip())
                )
                break
        if not seeded:
            return False
        for nxt in siblings[loop_idx + 1 :]:
            nxt_src = ast.unparse(nxt)
            if cls._is_type_guard_source(nxt_src, var_name):
                return True
            if re.search(rf"\b{var_name}\b", nxt_src):
                return False
        return False

    def reaches(self, method: AnsweredMethod) -> bool:
        src = ast.unparse(method.method).lstrip()
        if src.startswith(("def ", "async def ", "@")):
            return False
        ann_match = re.match(
            rf"^{re.escape(method.name)}\s*:\s*([^=\n]+)(?:=\s*(.+))?$",
            src,
            flags=re.DOTALL,
        )
        if ann_match is not None:
            return not self._annotation_text_is_non_type(ann_match.group(1).strip())
        assign_match = re.match(
            rf"^{re.escape(method.name)}\s*=\s*(.+)$",
            src,
            flags=re.DOTALL,
        )
        if assign_match is not None:
            return not self._literal_text_is_non_type(assign_match.group(1).strip())
        return True

class _OpenNames(_UnboundedNames):
    """A lookup by any name: it may reach every member."""

    def or_attribute(self, names: Sequence[ast.expr]) -> _LookupNames:
        access = next(AttributeAccess.within(names[:1]), None) if len(names) == 1 else None
        return self if access is None else _AttributeName(access.attr)

    def judged_without_receiver(self, site: _DynamicLookupSite) -> _DynamicLookupSite | None:
        return None

    def reaches(self, method: AnsweredMethod) -> bool:
        return True


@dataclass(frozen=True)
class _ClosedNames(_LookupNames):
    """A lookup over a closed set of literal names."""

    names: frozenset[str]

    def reaches(self, method: AnsweredMethod) -> bool:
        return method.name in self.names


@dataclass(frozen=True)
class _FieldNames(_LookupNames):
    """A lookup by `self.<field>`: it reaches what that field is ever given."""

    source: _FieldNameSource

    def reaches(self, method: AnsweredMethod) -> bool:
        given = method._field_literal_names(self.source)
        if given is None:
            return method.attribute_may_spell(self.source.field)
        return method.name in given

    def spells(self, method: AnsweredMethod) -> bool:
        given = method._field_literal_names(self.source)
        return given is not None and method.name in given


@dataclass(frozen=True)
class _AttributeDeclarations:
    """Every value the scanned program declares or stores for one attribute name."""

    method: AnsweredMethod
    attribute: str

    def may_spell(self) -> bool:
        for parsed in self.method.snapshot.parsed_modules:
            if self.attribute in parsed.source and self._module_may_spell(parsed):
                return True
        return False

    def _module_may_spell(self, parsed: ParsedModule) -> bool:
        syntax_index = parsed.syntax_index
        for _idx, class_node in syntax_index.indexed_nodes_of_type(ast.ClassDef):
            for definition in ClassDefinition.within((class_node,)):
                if any(
                    self._class_binding_spells(parsed, definition, statement)
                    for statement in definition.body
                ):
                    return True
        index = parsed.fact(ModuleNodeIndex)
        functions = (
            *(fn for _idx, fn in syntax_index.indexed_nodes_of_type(ast.FunctionDef)),
            *(fn for _idx, fn in syntax_index.indexed_nodes_of_type(ast.AsyncFunctionDef)),
        )
        for function in FunctionDefinition.within(functions):
            if function.name != self.attribute:
                continue
            owner = next(ClassDefinition.within((index.parents.get(cast(ast.AST, function)),)), None)
            if owner is not None and any(
                self._value_spells(cast(ast.expr, value))
                for returned in _function_returns(function)
                for value in ast.iter_child_nodes(returned)
            ):
                return True
        assignments = (
            *(node for _idx, node in syntax_index.indexed_nodes_of_type(ast.Assign)),
            *(node for _idx, node in syntax_index.indexed_nodes_of_type(ast.AnnAssign)),
            *(node for _idx, node in syntax_index.indexed_nodes_of_type(ast.AugAssign)),
        )
        for assign_node in assignments:
            assignment = AssignmentStatement.decoded(assign_node)
            if assignment is None:
                continue
            stored = [
                access.attr
                for target in assignment.targets
                for access in AttributeAccess.within((target,))
            ]
            if self.attribute in stored and any(
                self._value_spells(value) for value in assignment.values
            ):
                return True
        if "setattr" in parsed.source:
            for _idx, call_node in syntax_index.indexed_nodes_of_type(ast.Call):
                call = ExpressionReference.decoded(call_node)
                if call.callee.attribute_chain == ("setattr",) and len(call.arguments) == 3:
                    names = CompactValueExpression.project(call.arguments[1]).constant_strings
                    reaches = self.attribute in names if names else self._dynamic_name_reaches
                    if reaches and self._value_spells(call.arguments[2]):
                        return True
        return False

    @cached_property
    def _dynamic_name_reaches(self) -> bool:
        """Whether a `setattr` by a computed name can store this attribute: only when some
        string spells it. A name copied from another object (`for k, v in vars(a).items()`)
        copies a value this proof already checks where it was declared."""

        return bool(self.method.string_spelling(self.attribute))

    def _class_binding_spells(self, parsed: ParsedModule, definition: ClassDefinition, statement: ast.stmt) -> bool:
        assignment = AssignmentStatement.decoded(statement)
        if assignment is None or assignment.single_name != self.attribute:
            return False
        if assignment.values:
            return any(self._value_spells(value) for value in assignment.values)
        symbol = f"{parsed.module_name}.{definition.name}"
        given = self.method._field_literal_names(_FieldNameSource(symbol, self.attribute))
        return given is None or self.method.name in given

    def _value_spells(self, value: ast.expr) -> bool:
        literals = CompactValueExpression.project(value).constant_strings
        if literals:
            return self.method.name in literals
        formatted = next(_FormattedString.within((value,)), None)
        if formatted is None:
            return True
        pattern = "".join(
            ".*" if any(_FormattedValue.within((part,)))
            else "".join(map(re.escape, CompactValueExpression.project(part).constant_strings))
            for part in formatted.values
        )
        return re.fullmatch(pattern, self.method.name, re.DOTALL) is not None


def _function_returns(function: FunctionDefinition) -> list[ast.Return]:
    """The `return`s of `function` itself, not of the functions, classes and lambdas it
    nests."""

    found: list[ast.Return] = []
    pending: list[ast.AST] = list(function.body)
    for _visit in range(1_000_000):
        if not pending:
            break
        node = pending.pop()
        if next(ReturnStatement.within((node,)), None) is not None:
            found.append(cast(ast.Return, node))
        if next(NestedScope.within((node,)), None) is None:
            pending.extend(ast.iter_child_nodes(node))
    return found


@dataclass(frozen=True)
class _ParameterSlot:
    """Where a call passes one keyword-only parameter: by its name."""

    name: str

    def passed_at(self, call: ast.Call, bound: int) -> tuple[ast.expr, ...]:
        """What `call` passes for the parameter, none when it passes nothing; `bound`
        counts the leading parameters the call's receiver fills."""

        named = tuple(value for keyword, value in CallKeywords.of(call.keywords).by_name.items() if keyword == self.name)
        return named or self.positional(call, bound)

    def positional(self, call: ast.Call, bound: int) -> tuple[ast.expr, ...]:
        return ()

    @staticmethod
    def of(function: FunctionDefinition, name: str) -> tuple[_ParameterSlot, ...]:
        """The slot `name` takes in `function`'s signature, none when it is no parameter."""

        positional = [*function.args.posonlyargs, *function.args.args]
        for index, argument in enumerate(positional):
            if argument.arg == name:
                return (_PositionalSlot(name, index),)
        return tuple(_ParameterSlot(name) for argument in function.args.kwonlyargs if argument.arg == name)


@dataclass(frozen=True)
class _PositionalSlot(_ParameterSlot):
    """A parameter a call may pass by position or by name."""

    index: int

    def positional(self, call: ast.Call, bound: int) -> tuple[ast.expr, ...]:
        start = self.index - bound
        return tuple(call.args[start : start + 1]) if start >= 0 else ()


HOPS: int = 3

def passed_parameter_literals(
    snapshot: CodemodSourceSnapshot, parsed: ParsedModule, value: ast.expr, hop: int = 0
) -> tuple[str, ...] | None:
    """The literals a parameter is ever given, when `value` is that parameter passed
    straight through (`json_report_alias(source_name)` building the field from its own
    argument): its literal default and what every call passes for it, following a
    caller that passes its own parameter on, up to `HOPS` deep. A module-level
    function's calls are those its binding reaches; a method's are the calls its
    family answers, each receiver typed. None when any of those is not a literal,
    the function rebinds the parameter, or a call cannot be typed."""

    name = ExpressionReference.decoded(value).identifier
    index = parsed.fact(ModuleNodeIndex)
    function = next(FunctionDefinition.within((index.scope_of(value),)), None)
    if name is None or function is None:
        return None
    if hop > HOPS:
        return None
    slots = _ParameterSlot.of(function, name)
    if not slots or name in _rebound_names(function):
        return None
    callers = _callers(snapshot, parsed, index, function)
    if callers is None:
        return None
    collected: list[str] = []
    for given in (
        _default(function, name),
        *(_passed_parameter_given(snapshot, module, call, slots[0], bound, hop) for module, call, bound in callers),
    ):
        if given is None:
            return None
        collected.extend(given)
    return tuple(collected)

def _callers(
    snapshot: CodemodSourceSnapshot, parsed: ParsedModule, index: ModuleNodeIndex, function: FunctionDefinition
) -> tuple[tuple[ParsedModule, ast.Call, int], ...] | None:
    """Every call of `function`, with how many leading parameters its receiver fills;
    None for a nested function or a method call that cannot be typed."""

    owner = index.scope_of(cast(ast.AST, function))
    owner_class = next(ClassDefinition.within((owner,)), None)
    if owner_class is not None:
        bound = 0 if _is_static(function) else 1
        calls = _method_calls(snapshot, parsed, owner_class, function)
        return None if calls is None else tuple((module, call, bound) for module, call in calls)
    if owner is not None:
        return None
    qualified = f"{parsed.module_name}.{function.name}"
    proof = snapshot.module_binding_proof
    return tuple(
        (module, call, 0)
        for module in snapshot.parsed_modules
        if function.name in module.source
        for _index, call in module.syntax_index.indexed_nodes_of_type(ast.Call)
        for witness in (
            proof.reference_or_builtin_witness_at(
                module, ExpressionReference.decoded(call.func).referenced, line=call.lineno
            ),
        )
        if witness is not None and witness.qualified_name == qualified
    )

def _passed_parameter_given(
    snapshot: CodemodSourceSnapshot,
    module: ParsedModule,
    call: ast.Call,
    slot: _ParameterSlot,
    bound: int,
    hop: int,
) -> tuple[str, ...] | None:
    """What one call gives the parameter: nothing, a literal, or what the caller's own
    parameter is given when it passes that straight on."""

    keywords = CallKeywords.of(call.keywords)
    if any(StarredArgument.within(call.args)) or keywords.splats:
        return None
    collected: list[str] = []
    for passed in slot.passed_at(call, bound):
        given = CompactValueExpression.project(passed).constant_strings or passed_parameter_literals(
            snapshot, module, passed, hop + 1
        )
        if given is None:
            return None
        collected.extend(given)
    return tuple(collected)

def _default(function: FunctionDefinition, name: str) -> tuple[str, ...] | None:
    """The literal default the parameter takes, none without a default, None when the
    default is not a literal."""

    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    pairs = [
        *zip(positional[len(positional) - len(arguments.defaults) :], arguments.defaults),
        *zip(arguments.kwonlyargs, arguments.kw_defaults),
    ]
    defaults = [default for argument, default in pairs if argument.arg == name and default is not None]
    literals = tuple(literal for default in defaults for literal in CompactValueExpression.project(default).constant_strings)
    return None if len(literals) != len(defaults) else literals

def _is_static(function: FunctionDefinition) -> bool:
    return any(ExpressionReference.decoded(decorator).attribute_chain == ("staticmethod",) for decorator in function.decorator_list)

def _method_calls(
    snapshot: CodemodSourceSnapshot,
    parsed: ParsedModule,
    owner_class: ClassDefinition,
    function: FunctionDefinition,
) -> tuple[tuple[ParsedModule, ast.Call], ...] | None:
    """The calls the method's family answers, each receiver typed; None when one
    cannot be typed."""

    qualnames = [
        indexed.qualname
        for indexed in snapshot.compact_class_index.classes_by_symbol.values()
        if indexed.file_path == parsed.file_path and indexed.line == owner_class.lineno
    ]
    if len(qualnames) != 1:
        return None
    target = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget.for_symbol(parsed.file_path, qualnames[0])
    )
    try:
        uses = AnsweredMethod(snapshot, target, cast(ast.FunctionDef, function)).answering_calls()
    except ValueError:
        # The calls are unproven (an untyped receiver, a `super()` read): what the
        # parameter is given stays open.
        return None
    return tuple(
        (snapshot.parsed_module_for_source_path(use.file_path), use.call)
        for use in uses
        if isinstance(use, MethodCall)
    )


def _rebound_names(function: FunctionDefinition) -> frozenset[str]:
    """Names `function`'s body binds again."""

    scope = ScopeBindingCollector()
    for statement in function.body:
        scope.visit(statement)
    return frozenset(scope.bound_names)


@dataclass(frozen=True)
class _PassedName(_LookupNames):
    """A lookup by a module-level function's parameter as passed in: it reaches the
    literals its default and every call of the function give it."""

    file_path: str
    expression: ast.expr

    def reaches(self, method: AnsweredMethod) -> bool:
        given = self._given(method)
        return given is None or method.name in given

    def spells(self, method: AnsweredMethod) -> bool:
        given = self._given(method)
        return given is not None and method.name in given

    def _given(self, method: AnsweredMethod) -> tuple[str, ...] | None:
        cache_key = (
            _PassedName,
            self.file_path,
            self.expression.lineno,
            self.expression.col_offset,
        )
        return method.snapshot.derived(
            cache_key,
            lambda: passed_parameter_literals(
                method.snapshot,
                method.snapshot.parsed_module_for_source_path(self.file_path),
                self.expression,
            ),
        )


@dataclass(frozen=True)
class _AttributeName(_UnboundedNames):
    """A lookup by `<receiver>.<attr>` (`self.export_attribute`,
    `cls.__enum_member_attr__`): it reaches a member only if some declaration of `attr` in
    the scanned program can hold that member's name."""

    attribute: str

    def reaches(self, method: AnsweredMethod) -> bool:
        return method.attribute_may_spell(self.attribute)


@dataclass(frozen=True)
class _ConstantName(_LookupNames):
    """A lookup by a name bound once to a string literal: a module constant or a class
    attribute (`FunctionContractAttribute.raw_processing_function`). It reaches the one
    member that literal spells."""

    file_path: str
    expressions: tuple[ast.expr, ...]

    def reaches(self, method: AnsweredMethod) -> bool:
        for expression in self.expressions:
            value = bound_constant_string(method.snapshot, self.file_path, expression)
            if value is None or value == method.name:
                return True
        return False

    def spells(self, method: AnsweredMethod) -> bool:
        return any(
            bound_constant_string(method.snapshot, self.file_path, expression) == method.name
            for expression in self.expressions
        )


class _DeclaredFieldName(_LookupNames):
    """A lookup by `f.name` for `f` in `dataclasses.fields(...)`, directly or through a
    tuple of those names: it reaches the dataclass fields of the value's own class only,
    never a method or property, nor a field of an unrelated dataclass."""

    def reaches(self, method: AnsweredMethod) -> bool:
        return method.is_dataclass_field


class _EnumeratedFieldName(_DeclaredFieldName):
    """The lookup of a `FieldWalk` whose names also leave the loop: `getattr(x, f.name)`
    for `f` in `fields(x)` or `fields(type(x))`. It reads whatever the field is named now,
    so a change that moves the field's name (a rename) moves what it reads by
    construction; it reaches the member only for a change that does not."""

    def collect_receiver(
        self,
        method: AnsweredMethod,
        receiver: TypedReceiver,
        receivers: list[TypedReceiver],
        unbounded: list[TypedReceiver],
    ) -> None:
        del receivers
        if self.reaches(method):
            method.collect_enumerated_lookup(receiver, unbounded)

    def collect_followed_enumeration(self, method: AnsweredMethod, where: str, out: list[str]) -> None:
        if self.reaches(method):
            out.append(where)


class _ParsedStringName(_LookupNames):
    """A lookup by a name the function cuts from strings (a `qualname.split(".")` walk, a
    decoded key, `node.attr` of `ast.parse(text)`, an environment value), never a raw
    parameter: it reaches a member only through some string that spells it, and a rename
    moves every name the program derives from its own declarations."""

    def reaches(self, method: AnsweredMethod) -> bool:
        return bool(method.spelled_in_strings)


@dataclass(frozen=True)
class FieldWalk:
    """A loop over `dataclasses.fields(x)` or `fields(type(x))` whose target's name is
    read back as `getattr(x, f.name)` (or hasattr/setattr/delattr) on that same `x`; its
    other attributes (`f.metadata`, `f.type`) carry no name. Each such lookup reads
    whatever the field of `x` is named now, so a field rename moves the declaration and
    the lookup together, and a method is never a field. A name the loop also hands on
    (a dict key, a serialized form) `escapes`: it changes with the rename."""

    lookups: tuple[ast.AST, ...]
    escapes: tuple[ast.AST, ...]

    FIELD_CALLS: ClassVar[frozenset[tuple[str, ...]]] = frozenset({("fields",), ("dataclasses", "fields")})

    @property
    def closed(self) -> bool:
        """Whether no field name leaves the loop: every name it hands out goes straight
        back to `x`."""

        return not self.escapes

    @classmethod
    def of(cls, call: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> FieldWalk | None:
        """The walk `call` drives, when `call` is `fields(x)` (or `fields(type(x))`)
        iterated by a loop whose target's name is looked up on `x` at least once; None
        otherwise."""

        reference = ExpressionReference.decoded(call)
        loop = LoopIteration.decoded(parents.get(call))
        match reference.arguments:
            case (enumerated,) if reference.callee.attribute_chain in cls.FIELD_CALLS and not reference.keywords.entries:
                receiver = cls._instance_of(enumerated)
            case _:
                return None
        if loop is None or loop.iterable is not call:
            return None
        bound = ExpressionReference.decoded(loop.target).identifier
        if bound is None:
            return None
        uses = [
            node
            for root in loop.region(parents)
            for node in ast.walk(root)
            if node is not loop.target and ExpressionReference.decoded(node).identifier == bound
        ]
        named = [use for use in uses if not cls._nameless_read(use, parents)]
        found = [(use, cls._own_lookup(use, bound, ast.dump(receiver), parents)) for use in named]
        lookups = tuple(lookup for _use, lookup in found if lookup is not None)
        if not lookups:
            return None
        return cls(lookups, tuple(use for use, lookup in found if lookup is None))

    @staticmethod
    def _instance_of(enumerated: ast.expr) -> ast.expr:
        """The instance whose fields `fields(...)` enumerates: `x` of `type(x)`, else the
        argument itself."""

        reference = ExpressionReference.decoded(enumerated)
        match reference.arguments:
            case (instance,) if reference.callee.attribute_chain == ("type",) and not reference.keywords.entries:
                return instance
        return enumerated

    @staticmethod
    def _nameless_read(use: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> bool:
        """Whether this use of the target reads one of its attributes other than `.name`."""

        attribute = parents.get(use)
        chain = ExpressionReference.decoded(attribute).attribute_chain if attribute is not None else None
        return chain is not None and len(chain) == 2 and chain[1] != "name"

    @staticmethod
    def _own_lookup(
        use: ast.AST, bound: str, receiver: str, parents: Mapping[ast.AST, ast.AST]
    ) -> ast.AST | None:
        """The `getattr(<receiver>, <bound>.name)` this use of the target is the name of."""

        attribute = parents.get(use)
        if attribute is None or ExpressionReference.decoded(attribute).attribute_chain != (bound, "name"):
            return None
        lookup = parents.get(attribute)
        call = ExpressionReference.decoded(lookup)
        match call.arguments:
            case (owner, name, *_) if name is attribute and ast.dump(owner) == receiver:
                pass
            case _:
                return None
        if module_lookup_callee(call.callee.referenced) not in OBJECT_LOOKUPS:
            return None
        return lookup


@dataclass(frozen=True)
class _DynamicLookupSite:
    """One dynamic attribute lookup receiver and the names it can reach."""

    receiver: TypedReceiver
    names: _LookupNames = _OpenNames()

    def reaches_name(self, method: AnsweredMethod) -> bool:
        return self.names.reaches(method)



@dataclass(frozen=True)
class _NamespaceSite:
    """A read of a namespace by a name that is not a constant: `vars(x)[k]`,
    `x.__dict__.get(k)`."""

    @staticmethod
    def of(module: ParsedModule, node: ast.AST, node_index: ModuleNodeIndex) -> _DynamicLookupSite | None:
        found = _namespace_lookup(node)
        if found is None:
            return None
        owner, key = found
        where = f"{module.file_path}:{cast(ast.expr, node).lineno}"
        return _DynamicLookupSite(
            TypedReceiver(module, owner, node, where, None),
            _LookupNames.of(module, (key,), node_index),
        )


@dataclass(frozen=True)
class _DynamicAttributeLookupFact(ParsedModuleFact):
    """Dynamic attribute and namespace lookup sites collected once per module."""

    unconditional_wheres: tuple[str, ...]
    namespaces: tuple[_DynamicLookupSite, ...]
    receivers: tuple[_DynamicLookupSite, ...]
    field_lookups: tuple[_DynamicLookupSite, ...] = ()

    @classmethod
    def derive(cls, module: ParsedModule) -> _DynamicAttributeLookupFact:
        source = module.source
        if not any(
            token in source
            for token in (*LOOKUPS, "__dict__", "vars")
        ):
            return cls((), (), (), ())
        syntax_index = module.syntax_index
        namespaces: list[_DynamicLookupSite] = []
        receivers: list[_DynamicLookupSite] = []
        field_lookups: list[_DynamicLookupSite] = []
        node_index = module.fact(ModuleNodeIndex)
        for _index, subscript in syntax_index.indexed_nodes_of_type(ast.Subscript):
            site = _NamespaceSite.of(module, subscript, node_index)
            if site is not None:
                namespaces.append(site)
        builtins_aliases: set[str] = {"builtins"}
        operator_aliases: set[str] = {"operator"}
        alias_targets: dict[str, set[str]] = {
            "builtins": builtins_aliases,
            "operator": operator_aliases,
        }
        for statement in module.module.body:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    target_aliases = alias_targets.get(alias.name)
                    if target_aliases is not None:
                        target_aliases.add(
                            ImportBoundNameProjection(statement).alias_bound_name(alias)
                        )
        walks = [
            walk for candidate in node_index.calls
            if (walk := FieldWalk.of(candidate, node_index.parents)) is not None
        ]
        field_walk_lookups = frozenset(lookup for walk in walks if walk.closed for lookup in walk.lookups)
        enumerating_lookups = frozenset(lookup for walk in walks if not walk.closed for lookup in walk.lookups)
        for _index, call in syntax_index.indexed_nodes_of_type(ast.Call):
            site = _NamespaceSite.of(module, call, node_index)
            if site is not None:
                namespaces.append(site)
                continue
            callee_name = module_lookup_callee(
                call.func,
                builtins_aliases=frozenset(builtins_aliases),
                operator_aliases=frozenset(operator_aliases),
            )
            if callee_name is None:
                continue
            names = name_arguments_for_callee(call, callee_name)
            if not names or all(isinstance(name, ast.Constant) for name in names):
                continue
            where = f"{module.file_path}:{call.lineno}"
            if call in field_walk_lookups:
                continue
            lookup_names = (
                _EnumeratedFieldName()
                if call in enumerating_lookups
                else _ClassQualnameWalk()
                if callee_name == "getattr" and _ClassQualnameWalk.matches_call(call, node_index.parents)
                else _LookupNames.of(module, names, node_index)
            )
            if callee_name in NAME_LOOKUPS:
                parent = node_index.parents.get(call)
                if (
                    isinstance(parent, ast.Call)
                    and parent.func is call
                    and len(parent.args) == 1
                    and not isinstance(parent.args[0], ast.Starred)
                    and not parent.keywords
                ):
                    receivers.append(
                        _DynamicLookupSite(
                            TypedReceiver(module, parent.args[0], parent, where, None),
                            lookup_names,
                        )
                    )
                    continue
                judged = lookup_names.judged_without_receiver(
                    _DynamicLookupSite(TypedReceiver(module, call, call, where, None), lookup_names)
                )
                if judged is not None:
                    field_lookups.append(judged)
                    continue
                return cls((where,), (), ())
            for receiver in _literal_loop_values(call.args[0], node_index.parents) or (
                call.args[0],
            ):
                receivers.append(
                    _DynamicLookupSite(
                        TypedReceiver(module, receiver, call, where, None),
                        lookup_names,
                    )
                )
        return cls((), tuple(namespaces), tuple(receivers), tuple(field_lookups))



def bound_constant_string(
    snapshot: CodemodSourceSnapshot, file_path: str, expression: ast.expr
) -> str | None:
    """The string literal a module constant or a class attribute is bound to once:
    `NAME` or `Owner.attr` as read in `file_path`; None when it is anything else."""

    parsed = snapshot.parsed_module_for_source_path(file_path)
    chain = ExpressionReference.decoded(expression).attribute_chain
    if chain is None:
        return None
    head = ast.copy_location(ast.Name(id=chain[0], ctx=ast.Load()), expression)
    witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
        parsed, head, line=expression.lineno
    )
    if witness is None:
        return _bound_string(parsed.module.body, chain[0]) if len(chain) == 1 else None
    if len(chain) == 1:
        module_name, _, constant = witness.qualified_name.rpartition(".")
        owner = next((module for module in snapshot.parsed_modules if module.module_name == module_name), None)
        return None if owner is None else _bound_string(owner.module.body, constant)
    declaration = snapshot.compact_class_index.classes_by_symbol.get(witness.qualified_name)
    if declaration is None:
        return None
    owner_class = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget.for_symbol(declaration.file_path, declaration.qualname)
    )
    return _bound_string(owner_class.node.body, chain[1])


def _bound_string(body: Sequence[ast.stmt], name: str) -> str | None:
    """The string literal `name` is bound to by the one statement of `body` binding it."""

    bindings = [
        assignment
        for statement in body
        if (assignment := AssignmentStatement.decoded(statement)) is not None and assignment.single_name == name
    ]
    strings = tuple(
        string
        for binding in bindings
        for value in binding.values
        for string in CompactValueExpression.project(value).constant_strings
    )
    return strings[0] if len(bindings) == 1 and len(strings) == 1 else None


def _is_docstring(constant: ast.Constant, parents: Mapping[ast.AST, ast.AST]) -> bool:
    statement = parents.get(constant)
    owner = next(StatementBlock.within((parents.get(statement) if statement is not None else None,)), None)
    return owner is not None and bool(owner.body) and owner.body[0] is statement


def _first_parameter(scope: ast.AST | None) -> str | None:
    """The first positional parameter of a function scope: its receiver in a method."""

    function = next(FunctionDefinition.within((scope,)), None)
    if function is None:
        return None
    positional = (*function.args.posonlyargs, *function.args.args)
    return positional[0].arg if positional else None


@dataclass(frozen=True)
class _FieldLiteralNames:
    """The literal strings a dataclass field is given anywhere in the snapshot."""

    snapshot: CodemodSourceSnapshot
    source: _FieldNameSource

    @cached_property
    def names(self) -> frozenset[str] | None:
        compact = self.snapshot.compact_class_index.classes_by_symbol
        indexed = compact.get(self.source.class_symbol)
        if indexed is None:
            return None
        own_fields = indexed.own_dataclass_field_names
        if own_fields is None or self.source.field not in own_fields:
            return None
        family_index = self.snapshot.compact_class_index
        for ancestor in family_index.ancestor_symbols(self.source.class_symbol):
            ancestor_class = compact.get(ancestor)
            if ancestor_class is not None and ancestor_class.own_dataclass_field_names:
                return None
        position = sum(
            1
            for declared in indexed.dataclass_declaration.fields[
                : [field.name for field in indexed.dataclass_declaration.fields].index(self.source.field)
            ]
            if declared.binds_by_position(self.source.class_symbol)
        )
        family = frozenset(
            (self.source.class_symbol, *family_index.descendant_symbols(self.source.class_symbol))
        )
        defaults = self._default_literals(indexed)
        if defaults is None:
            return None
        collected: set[str] = set(defaults)
        proof = self.snapshot.module_binding_proof
        classes = family_index.classes_by_symbol
        family_short_names = frozenset(symbol.rsplit(".", 1)[-1] for symbol in family)
        declaring_paths = frozenset(
            classes[symbol].file_path for symbol in family if symbol in classes
        )
        for parsed in self.snapshot.parsed_modules:
            source = parsed.source
            has_star_import = parsed.has_star_import
            may_construct = (
                has_star_import
                or parsed.file_path in declaring_paths
                or any(short in source for short in family_short_names)
            )
            may_replace = has_star_import or (
                self.source.field in source and "replace" in source
            )
            if not may_construct and not may_replace:
                continue
            candidate_callees = (
                self._candidate_callees_in_module(parsed, family_short_names)
                if may_construct and not has_star_import
                else frozenset()
            )
            for _index, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call):
                if not has_star_import and not self._call_may_target_family(call, candidate_callees):
                    continue
                given = self._given_by(proof, parsed, call, family, position)
                if given is None:
                    return None
                collected.update(given)
        return frozenset(collected)

    def _call_may_target_family(
        self,
        call: ast.Call,
        candidate_callees: frozenset[str],
    ) -> bool:
        """Whether `call` can construct a family class or pass `self.source.field` by keyword."""

        if self.source.field in CallKeywords.of(call.keywords).by_name:
            return True
        return ExpressionReference.decoded(call.func).terminal_name in candidate_callees

    @staticmethod
    def _candidate_callees_in_module(
        parsed: ParsedModule,
        family_short_names: frozenset[str],
    ) -> frozenset[str]:
        """Every terminal callee name in `parsed` that can resolve via module bindings to `family`."""

        names = set(family_short_names)
        fact = parsed.fact(_ModuleSymbolAccessFact)
        for _level, _raw_mod, pairs in fact.from_imports:
            for orig, bound in pairs:
                if orig in family_short_names:
                    names.add(bound)
        for statement in parsed.module.body:
            assignment = AssignmentStatement.decoded(statement)
            if assignment is None:
                continue
            if any(ExpressionReference.decoded(val).terminal_name in names for val in assignment.values):
                for target in assignment.targets:
                    chain = ExpressionReference.decoded(target).attribute_chain or ()
                    if len(chain) == 1:
                        names.add(chain[0])
        return frozenset(names)

    def _given_by(
        self,
        proof: RepositoryModuleBindingProof,
        parsed: ParsedModule,
        call: ast.Call,
        family: frozenset[str],
        position: int,
    ) -> tuple[str, ...] | None:
        """The literals one call gives the field: none when it constructs another
        class; None when what it gives is not a literal."""

        keywords = CallKeywords.of(call.keywords)
        named = keywords.by_name.get(self.source.field)
        constructor = ExpressionReference.decoded(call.func).referenced
        witness = proof.reference_or_builtin_witness_at(parsed, constructor, line=call.lineno)
        if witness is None or witness.qualified_name not in family:
            return None if named is not None and self._rewrites(parsed, call, family) else ()
        positional = call.args[position : position + 1]
        values = (named,) if named is not None else tuple(positional)
        splatted = any(StarredArgument.within(call.args[: position + 1]))
        if splatted or (not values and keywords.splats):
            return None
        collected: list[str] = []
        for value in values:
            literal = CompactValueExpression.project(value).constant_string
            given = (literal,) if literal is not None else passed_parameter_literals(self.snapshot, parsed, value)
            if given is None:
                return None
            collected.extend(given)
        return tuple(collected)

    REPLACE_FUNCTIONS: ClassVar[frozenset[tuple[str, ...]]] = frozenset(
        {("replace",), ("dataclasses", "replace"), ("copy", "replace")}
    )

    def _rewrites(self, parsed: ParsedModule, call: ast.Call, family: frozenset[str]) -> bool:
        """Whether a call passing the field by name can rebuild a family instance with a
        new value: `replace(obj, field=...)` (dataclasses or copy) on an `obj` that may be
        one, or `obj.replace(...)` when a family class declares a `replace` method.
        Another object's `replace` (a store's, a string's, another dataclass's) gives the
        field nothing."""

        func = ExpressionReference.decoded(call.func)
        if func.attribute_chain in self.REPLACE_FUNCTIONS:
            return not call.args or self._may_be_family(parsed, call.args[0], family)
        classes = self.snapshot.compact_class_index.classes_by_symbol
        return func.terminal_name == "replace" and any(
            "replace" in classes[symbol].member_binding_names for symbol in family if symbol in classes
        )

    def _may_be_family(self, parsed: ParsedModule, value: ast.expr, family: frozenset[str]) -> bool:
        """Whether the type checker leaves `value` able to be a family instance: untyped,
        or typed as a family class, an ancestor of one, or `object`."""

        span = ReceiverSpan.of(parsed.file_path, value)
        classes = self.snapshot.type_checker.receiver_types((span,))[span].inferred_instance_classes()
        index = self.snapshot.compact_class_index
        lineage = family | {ancestor for symbol in family for ancestor in index.ancestor_symbols(symbol)}
        return not classes or any(symbol in lineage or symbol == "builtins.object" for symbol in classes)

    def _default_literals(self, indexed: CompactIndexedClass) -> tuple[str, ...] | None:
        """The field's default as a literal; none when it has no default; None when
        its default is not a string literal."""

        default = ClassFieldDefaults(self.snapshot, indexed.file_path, indexed.qualname).by_field.get(
            self.source.field
        )
        if default is None:
            return ()
        literal = CompactValueExpression.project(default).constant_string
        return None if literal is None else (literal,)


@dataclass(frozen=True)
class _ModuleSingleBoundNamesFact(ParsedModuleFact):
    """Module-level names bound once in top-level statements and never declared `global`."""

    names: frozenset[str]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleSingleBoundNamesFact:
        collector = ScopeBindingCollector()
        for statement in module.module.body:
            collector.visit(statement)
        globals_written = frozenset(
            name
            for node in ast.walk(module.module)
            if isinstance(node, ast.Global)
            for name in node.names
        )
        return cls(
            frozenset(
                name
                for name, bindings in collector.binding_nodes.items()
                if len(bindings) == 1 and name not in globals_written
            )
        )


@dataclass(frozen=True)
class _ModuleMutatedAttributesFact(ParsedModuleFact):
    """Attribute names assigned or deleted anywhere in one module."""

    names: frozenset[str]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleMutatedAttributesFact:
        return cls(
            frozenset(
                node.attr
                for node in ast.walk(module.module)
                if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, (ast.Store, ast.Del))
            )
        )


@dataclass(frozen=True)
class ReceiverBinding:
    """What a call's receiver says about the class the moved method runs on."""

    symbol: str
    describes: ClassVar[str] = "on an instance"

    def verify_soundness(
        self, method: AnsweredMethod, receiver: TypedReceiver, refused: list[ValueError]
    ) -> None:
        """Verify that this reached receiver cannot hold a non-family runtime value."""
        method._verify_receiver_soundness(receiver, refused)

    def namespace_owners(self, receiver: TypedReceiver) -> tuple[TypedReceiver, ...]:
        """The receivers whose namespace a read through this binding reads the family's
        members from: none for an instance, whose `__dict__` holds only its own state."""

        return ()

    def names(self, symbol: str) -> bool:
        """Whether the receiver fixes the runtime class to exactly this one."""

        return False

    def require_instance_member(self, where: str) -> None:
        """An instance receiver can reach a constructor-owned member."""


@dataclass(frozen=True)
class ClassBinding(ReceiverBinding):
    """A receiver that is a class rather than an instance of one."""

    def namespace_owners(self, receiver: TypedReceiver) -> tuple[TypedReceiver, ...]:
        return (receiver,)

    def require_instance_member(self, where: str) -> None:
        raise NeedsInput(
            f"{where} accesses a constructor-owned instance member on a class; "
            "its class namespace behavior needs proof",
            NeededInput.PROOF,
        )

    def reaches_family(self) -> bool:
        return True

    def record_if_reaching(self, reached, receiver):
        """Append this binding to reached when it resolves into the family."""
        reached.append((receiver, self))


@dataclass(frozen=True)
class ForeignClass(ClassBinding):
    """A class that is not the family's: its attribute of the method's name is its own."""

    def reaches_family(self) -> bool:
        return False

    def record_if_reaching(self, reached, receiver):
        pass


@dataclass(frozen=True)
class OutsideScan(ForeignClass):
    """A name imported from outside the scan (the standard library, a dependency)."""


@dataclass(frozen=True)
class OtherClass(ForeignClass):
    """Another class the scan declares."""


@dataclass(frozen=True)
class NamedClass(ClassBinding):
    """The class spelled by its binding: the runtime class is exactly it."""

    describes: ClassVar[str] = "on a class named outright"

    def verify_soundness(
        self, method: AnsweredMethod, receiver: TypedReceiver, refused: list[ValueError]
    ) -> None:
        """A literal named class binding resolves to exactly that class object."""
        del method, receiver, refused

    def names(self, symbol: str) -> bool:
        return self.symbol == symbol


@dataclass(frozen=True)
class _ClassBody:
    bound_names_of_body: frozenset[str]


def _class_node(snapshot: CodemodSourceSnapshot, symbol: str) -> _ClassBody:
    declaration = snapshot.compact_class_index.classes_by_symbol[symbol]
    scope: ast.AST = snapshot.module_nodes_by_file_path[declaration.file_path]
    for part in declaration.qualname.split("."):
        scope = next(
            statement for statement in scope.body  # type: ignore[attr-defined]
            if isinstance(statement, ast.ClassDef) and statement.name == part
        )
    assert isinstance(scope, ast.ClassDef)
    return _ClassBody(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(scope.body))


@dataclass(frozen=True)
class OtherModule(ForeignClass):
    """A module bound by `import`: its attribute of the method's name is its own."""


@dataclass(frozen=True)
class NameBinding:
    """How one scope binds a name: by default as a value, typed as an instance."""

    def class_binding(
        self,
        moved: AnsweredMethod,
        file_path: str,
        scope: ast.AST,
        resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]],
    ) -> ClassBinding | None:
        return None


@dataclass(frozen=True)
class ImportedName(NameBinding):
    """`from module import name`: what that module binds the name to (its own class, or one it
    imports in turn), or outside the scan."""

    statement: ast.ImportFrom
    alias: ast.alias

    def class_binding(
        self,
        moved: AnsweredMethod,
        file_path: str,
        scope: ast.AST,
        resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]],
    ) -> ClassBinding | None:
        graph = moved.snapshot.module_import_graph
        source_file = graph.source_file_for_path(file_path)
        if source_file is None:
            return None
        module = source_file.module_path_identity.resolve_import_from_module(
            imported_module=self.statement.module, level=self.statement.level,
        )
        provider = None if module is None else graph.unique_source_file_for_module_name(module)
        if provider is None:
            return OutsideScan(str(module))
        declared = moved.named_class(
            provider.file_path,
            self.alias.name,
            (moved.snapshot.module_nodes_by_file_path[provider.file_path],),
            resolving,
        )
        submodule = f"{module}.{self.alias.name}"
        if declared is None and graph.unique_source_file_for_module_name(submodule) is not None:
            return OtherModule(submodule)
        return declared


@dataclass(frozen=True)
class ImportedModule(NameBinding):
    """`import module`: a module, never a family class."""

    alias: ast.alias

    def class_binding(
        self,
        moved: AnsweredMethod,
        file_path: str,
        scope: ast.AST,
        resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]],
    ) -> ClassBinding | None:
        return OtherModule(self.alias.name)


@dataclass(frozen=True)
class DeclaredClass(NameBinding):
    """`class Name:` in the scope: the class the index declares there, when it is top-level."""

    node: ast.ClassDef

    def class_binding(
        self,
        moved: AnsweredMethod,
        file_path: str,
        scope: ast.AST,
        resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]],
    ) -> ClassBinding | None:
        return moved.declared_class(file_path, self.node.name) if isinstance(scope, ast.Module) else None


@dataclass(frozen=True)
class AliasBinding(NameBinding):
    """`Alias = Name` in the scope: whatever `Name` binds there, the alias binds too."""

    value: ast.Name

    def class_binding(
        self,
        moved: AnsweredMethod,
        file_path: str,
        scope: ast.AST,
        resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]],
    ) -> ClassBinding | None:
        return moved.named_class(file_path, self.value.id, (scope,), resolving)


_NESTED_SCOPES = NestedScope.members


@dataclass(frozen=True)
class _ScopeBindings:
    """The names one scope binds itself, without the scopes nested in it."""

    scope: ast.AST

    def nodes(self) -> list[ast.AST]:
        found: list[ast.AST] = []
        pending = list(ast.iter_child_nodes(self.scope))
        while pending:
            node = pending.pop()
            found.append(node)
            if not isinstance(node, _NESTED_SCOPES):
                pending.extend(ast.iter_child_nodes(node))
        return found

    def bindings_map(self) -> dict[str, NameBinding]:
        all_nodes = self.nodes()
        assigned_values: dict[int, ast.Name] = {}
        for node in all_nodes:
            match node:
                case ast.Assign(targets=[bound], value=ast.Name() as value):
                    assigned_values.setdefault(id(bound), value)
        bindings: dict[str, NameBinding] = {}
        for node in all_nodes:
            match node:
                case ast.ImportFrom():
                    proj = ImportBoundNameProjection(node)
                    for alias in node.names:
                        bound_name = proj.alias_bound_name(alias)
                        if bound_name is not None:
                            bindings[bound_name] = ImportedName(node, alias)
                case ast.Import():
                    proj = ImportBoundNameProjection(node)
                    for alias in node.names:
                        bound_name = proj.alias_bound_name(alias)
                        if bound_name is not None:
                            bindings[bound_name] = ImportedModule(alias)
                case ast.ClassDef(name=cls_name):
                    bindings[cls_name] = DeclaredClass(node)
                case ast.FunctionDef(name=fn_name) | ast.AsyncFunctionDef(name=fn_name):
                    bindings[fn_name] = NameBinding()
                case ast.Name(id=var_name, ctx=ast.Store()):
                    assigned = assigned_values.get(id(node))
                    bindings[var_name] = (
                        NameBinding()
                        if assigned is None or assigned.id == var_name
                        else AliasBinding(assigned)
                    )
                case ast.arg(arg=arg_name):
                    bindings[arg_name] = NameBinding()
        return bindings

    def binding(self, name: str) -> NameBinding | None:
        return self.bindings_map().get(name)


def _enclosing_literal_loop(
    expression: ast.expr, parents: Mapping[ast.AST, ast.AST]
) -> tuple[ast.For, tuple[ast.expr, ...]] | None:
    """The enclosing `for` over a literal sequence/set and the values `expression` takes."""

    if not isinstance(expression, ast.Name):
        return None
    loop = parents.get(expression)
    while loop is not None and not isinstance(loop, ast.For):
        loop = parents.get(loop)
    if loop is None:
        return None
    match loop.iter:
        case ast.Tuple(elts=iter_elts) | ast.List(elts=iter_elts) | ast.Set(elts=iter_elts):
            pass
        case _:
            return None
    match loop.target:
        case ast.Name(id=name) if name == expression.id:
            return loop, tuple(iter_elts)
        case ast.Tuple(elts=targets):
            position = next(
                (i for i, target in enumerate(targets) if isinstance(target, ast.Name) and target.id == expression.id),
                None,
            )
            if position is None:
                return None
            values = []
            for element in iter_elts:
                if not isinstance(element, (ast.Tuple, ast.List)) or len(element.elts) != len(targets):
                    return None
                values.append(element.elts[position])
            return loop, tuple(values)
    return None


def _literal_loop_values(
    expression: ast.expr, parents: Mapping[ast.AST, ast.AST]
) -> tuple[ast.expr, ...] | None:
    """The values a loop target takes when its loop runs over a literal: for `for a, b
    in ((X, "m"), (Y, "n")):`, `a` is X, then Y. None when the name is no such target."""

    found = _enclosing_literal_loop(expression, parents)
    return None if found is None else found[1]


class _Unpacking(ForeignFamily):
    """A target that splits one value into several names: `a, *rest = value`."""

    members = (ast.Tuple, ast.List, ast.Starred)


class _StoreContext(ForeignFamily):
    """A name being bound."""

    members = (ast.Store,)


class _FormattedString(ForeignFamily):
    """An f-string: literal fragments and formatted values."""

    members = (ast.JoinedStr,)

    values: list[ast.expr]


class _FormattedValue(ForeignFamily):
    members = (ast.FormattedValue,)

    value: ast.expr


class _Subscript(ForeignFamily):
    members = (ast.Subscript,)

    value: ast.expr




STRING_METHODS: frozenset[str] = frozenset(
    {"split", "rsplit", "partition", "rpartition", "strip", "lstrip", "rstrip", "lower",
     "upper", "decode", "removeprefix", "removesuffix", "replace", "splitlines", "casefold"}
)


STRING_SOURCES: frozenset[tuple[str, ...]] = frozenset(
    {("os", "environ"), ("os", "environ", "get"), ("os", "getenv"), ("bytes", "fromhex")}
)


STRING_TYPES: frozenset[str] = frozenset({"str", "bytes"})


COLLECTIONS: frozenset[tuple[str, ...]] = frozenset({("tuple",), ("list",), ("frozenset",), ("set",)})


MAPPING_TYPES: frozenset[str] = frozenset({"dict", "Mapping", "MutableMapping"})


def _name_origin_of(module: ParsedModule, node_index: ModuleNodeIndex, expression: ast.expr) -> _LookupNames | None:
    if _name_origin_field_name(node_index, expression, depth=0):
        return _DeclaredFieldName()
    if not _name_origin_raw_parameter(node_index, expression) and _name_origin_from_strings(node_index, expression, depth=0):
        return _ParsedStringName()
    constants = _name_origin_constants(node_index, expression, depth=0)
    if constants is not None:
        return _ConstantName(module.file_path, constants)
    if _name_origin_raw_parameter(node_index, expression):
        return _PassedName(module.file_path, expression)
    return None


def _name_origin_constants(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> tuple[ast.expr, ...] | None:
    """The module constants or class attributes (`NAME`, `Owner.attr`) the name is,
        directly or through a local alias bound only to such constants."""

    if depth > 4:
        return None
    chain = ExpressionReference.decoded(expression).attribute_chain
    if chain is None or len(chain) > 2:
        return None
    if _name_origin_parameter_annotation(node_index, expression, chain[0]) is not None:
        return None
    values = _name_origin_bindings(node_index, expression, chain[0])
    if values == ():
        return (expression,)
    if values is None or len(chain) != 1:
        return None
    found: list[ast.expr] = []
    for value in values:
        constants = _name_origin_constants(node_index, value, depth + 1)
        if constants is None:
            return None
        found.extend(constants)
    return tuple(found)


def _name_origin_decoded_mapping(node_index: ModuleNodeIndex, expression: ast.expr) -> bool:
    """A parameter annotated as a mapping (`data: dict[str, Any]`, a decoded JSON or
        cache record): its values are external data, like the environment's."""

    name = ExpressionReference.decoded(expression).identifier
    annotation = None if name is None else _name_origin_parameter_annotation(node_index, expression, name)
    return annotation is not None and annotation.partition("[")[0].rpartition(".")[2] in MAPPING_TYPES


def _name_origin_raw_parameter(node_index: ModuleNodeIndex, expression: ast.expr) -> bool:
    """Whether the lookup's name is a parameter as passed in (`getattr(obj, attr_name)`)
        rather than cut from a string inside the function: a caller can hand it any name,
        including one from `dir()` or `__dict__` that no string literal spells."""

    name = ExpressionReference.decoded(expression).identifier
    if name is None:
        return False
    if _name_origin_parameter_annotation(node_index, expression, name) is not None:
        return True
    values = _name_origin_bindings(node_index, expression, name)
    return bool(values) and any(_name_origin_raw_parameter(node_index, value) for value in values or ())


def _name_origin_bindings(node_index: ModuleNodeIndex, read: ast.expr, name: str) -> tuple[ast.expr, ...] | None:
    """What each binding of `name` assigns it, in the innermost scope of `read` that
        binds it (a comprehension's or lambda's, else its function's): the value, or the
        iterable a loop draws it from. None when one of them is neither."""

    scope = node_index.scope_of(read)
    for _level in range(8):
        if scope is None:
            return ()
        found = _name_origin_bindings_in(node_index, scope, name)
        if found != () or next(FunctionDefinition.within((scope,)), None) is not None:
            return found
        scope = node_index.scope_of(scope)
    return None


def _name_origin_bindings_in(node_index: ModuleNodeIndex, scope: ast.AST, name: str) -> tuple[ast.expr, ...] | None:
    values: list[ast.expr] = []
    for node in ast.walk(scope):
        reference = next(NameExpression.within((node,)), None)
        if reference is None or reference.id != name:
            continue
        if next(_StoreContext.within((cast(ast.Name, node).ctx,)), None) is None:
            continue
        target: ast.AST = node
        for _level in range(8):
            parent = node_index.parents.get(target)
            if next(_Unpacking.within((parent,)), None) is None:
                break
            target = cast(ast.AST, parent)
        holder = node_index.parents.get(target)
        loop = LoopIteration.decoded(holder)
        assignment = AssignmentStatement.decoded(holder)
        if loop is not None and loop.target is target:
            values.append(loop.iterable)
        elif assignment is not None and assignment.values:
            values.extend(assignment.values)
        else:
            return None
    return tuple(values)


def _name_origin_parameter_annotation(node_index: ModuleNodeIndex, read: ast.expr, name: str) -> str | None:
    function = next(FunctionDefinition.within((node_index.scope_of(read),)), None)
    if function is None:
        return None
    for argument in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
        if argument.arg == name:
            return "".join(ast.unparse(child) for child in ast.iter_child_nodes(argument))
    return None


def _name_origin_from_strings(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    if depth > 8:
        return False
    if CompactValueExpression.project(expression).constant_strings:
        return True
    reference = ExpressionReference.decoded(expression)
    if reference.attribute_chain in STRING_SOURCES:
        return True
    formatted = next(_FormattedString.within((expression,)), None)
    if formatted is not None:
        return all(
            _name_origin_from_strings(node_index, part.value, depth + 1)
            for part in _FormattedValue.within(formatted.values)
        )
    subscript = next(_Subscript.within((expression,)), None)
    if subscript is not None:
        return _name_origin_decoded_mapping(node_index, subscript.value) or _name_origin_from_strings(node_index, subscript.value, depth + 1)
    callee = reference.callee
    if callee.attribute_chain in STRING_SOURCES:
        return all(_name_origin_from_strings(node_index, argument, depth + 1) for argument in reference.arguments[:1])
    if callee.referenced is not expression:
        return any(_name_origin_string_method_result(node_index, method, depth) for method in AttributeAccess.within((callee.referenced,)))
    access = next(AttributeAccess.within((expression,)), None)
    if access is not None:
        return access.attr in {"attr", "id"} and _name_origin_parsed_node(node_index, access.value, depth + 1)
    name = reference.identifier
    if name is None:
        return False
    annotation = _name_origin_parameter_annotation(node_index, expression, name)
    if annotation is not None:
        return annotation in STRING_TYPES
    values = _name_origin_bindings(node_index, expression, name)
    return bool(values) and all(_name_origin_from_strings(node_index, value, depth + 1) for value in values or ())


def _name_origin_string_method_result(node_index: ModuleNodeIndex, method: AttributeAccess, depth: int) -> bool:
    """Whether `<value>.<method>(...)` yields strings: a decoded mapping's `get`, or a
        string method on a value from strings."""

    if method.attr == "get" and _name_origin_decoded_mapping(node_index, method.value):
        return True
    return method.attr in STRING_METHODS and _name_origin_from_strings(node_index, method.value, depth + 1)


def _name_origin_parsed_node(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    """A node of `ast.walk(ast.parse(text))` with `text` from strings."""

    name = ExpressionReference.decoded(expression).identifier
    values = None if name is None else _name_origin_bindings(node_index, expression, name)
    if not values:
        return False
    for value in values:
        walk = ExpressionReference.decoded(value)
        if walk.callee.attribute_chain != ("ast", "walk") or len(walk.arguments) != 1:
            return False
        parse = ExpressionReference.decoded(walk.arguments[0])
        if parse.callee.attribute_chain != ("ast", "parse") or not parse.arguments:
            return False
        if not _name_origin_from_strings(node_index, parse.arguments[0], depth + 1):
            return False
    return True


_DATACLASS_FIELD_NAME_ATTRS: frozenset[str] = frozenset({"name"})


def _name_origin_field_name(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    """`f.name` for `f` drawn from `dataclasses.fields(...)`, or a name drawn from a
        collection of exactly those."""

    if depth > 4:
        return False
    access = next(AttributeAccess.within((expression,)), None)
    if access is not None:
        name = ExpressionReference.decoded(access.value).identifier
        values = None if name is None or access.attr not in _DATACLASS_FIELD_NAME_ATTRS else _name_origin_bindings(node_index, access.value, name)
        return bool(values) and all(
            ExpressionReference.decoded(value).callee.attribute_chain in FieldWalk.FIELD_CALLS
            for value in values or ()
        )
    name = ExpressionReference.decoded(expression).identifier
    values = None if name is None else _name_origin_bindings(node_index, expression, name)
    return bool(values) and all(_name_origin_field_names_collection(node_index, value, depth + 1) for value in values or ())


def _name_origin_field_names_collection(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    reference = ExpressionReference.decoded(expression)
    if reference.callee.attribute_chain in COLLECTIONS:
        return len(reference.arguments) == 1 and _name_origin_field_names_collection(node_index, reference.arguments[0], depth)
    collection = next(ElementComprehension.within((expression,)), None)
    if collection is not None:
        return _name_origin_field_name(node_index, collection.elt, depth + 1)
    name = reference.identifier
    values = None if name is None else _name_origin_bindings(node_index, expression, name)
    return bool(values) and all(_name_origin_field_names_collection(node_index, value, depth + 1) for value in values or ())


def _closed_literal_attr_names(
    names: Sequence[ast.expr], parents: Mapping[ast.AST, ast.AST]
) -> frozenset[str] | None:
    """Closed finite set of string attribute names a dynamic lookup can access, or None."""

    collected: set[str] = set()
    for expr in names:
        match expr:
            case ast.Constant(value=str() as value):
                collected.add(value)
                continue
            case ast.Name(id=target_name):
                found = _enclosing_literal_loop(expr, parents)
                if found is None:
                    return None
                loop, values = found
                if not values or target_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(loop.body):
                    return None
                for item in values:
                    match item:
                        case ast.Constant(value=str() as value):
                            collected.add(value)
                        case _:
                            return None
            case _:
                return None
    return frozenset(collected)


def _rebound(expression: ast.expr, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether a receiver name is a parameter its enclosing function also assigns:
    the annotation then types only some of the values it holds."""

    if not isinstance(expression, ast.Name):
        return False
    function = parents.get(expression)
    while function is not None and not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        function = parents.get(function)
    if function is None:
        return False
    arguments = function.args
    if expression.id not in {
        argument.arg for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
    }:
        return False
    return any(
        isinstance(node, ast.Name) and node.id == expression.id and isinstance(node.ctx, ast.Store)
        for node in _ScopeBindings(function).nodes()
    )


def _name_scopes(node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
    """The scopes a name read at `node` resolves through: enclosing functions innermost first,
    a class body only when the read sits directly in it, then the module."""

    scopes: list[ast.AST] = []
    current = parents.get(node)
    direct = True
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            scopes.append(current)
            direct = False
        elif isinstance(current, ast.ClassDef):
            if direct:
                scopes.append(current)
            direct = False
        elif isinstance(current, ast.Module):
            scopes.append(current)
        current = parents.get(current)
    return tuple(scopes)


def _parameter_defaults_for_name(arguments: ast.arguments, name: str) -> tuple[ast.expr, ...]:
    """Default value expressions declared for parameter `name`."""

    positional = (*arguments.posonlyargs, *arguments.args)
    defaults = arguments.defaults
    offset = len(positional) - len(defaults)
    found: list[ast.expr] = []
    for param, default in zip(positional[offset:], defaults):
        if param.arg == name:
            found.append(default)
    for param, kw_default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        if param.arg == name and kw_default is not None:
            found.append(kw_default)
    return tuple(found)


def _replace_field_argument(call: ast.Call, field_name: str) -> ast.expr | None:
    """Return the keyword argument for `field_name` in `replace(obj, field_name=...)`."""

    if not call.args:
        return None
    if ExpressionReference.decoded(call.func).attribute_chain not in _FieldLiteralNames.REPLACE_FUNCTIONS:
        return None
    return CallKeywords.of(call.keywords).by_name.get(field_name)


class _SoundnessAstProbe(ShallowAstNodeProbe):
    """Shallow AST decoder for soundness checks (AnnAssign RHS and `Annotated[T, meta...]` tuples)."""

    ann_value: ast.expr | None = None
    tuple_first: ast.expr | None = None
    tuple_has_metadata: bool = False
    sub_value: ast.expr | None = None
    sub_slice: ast.expr | None = None
    sub_lineno: int = 0

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.ann_value = node.value

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if len(node.elts) >= 2:
            self.tuple_first = node.elts[0]
            self.tuple_has_metadata = True

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.sub_value = node.value
        self.sub_slice = node.slice
        self.sub_lineno = node.lineno

    @classmethod
    def ann_assign_value(cls, node: object) -> ast.expr | None:
        probe = cls()
        probe.visit(cast(ast.AST, node))
        return probe.ann_value

    @classmethod
    def is_metadata_slot(cls, container: ast.AST, child: ast.AST) -> bool:
        probe = cls()
        probe.visit(container)
        return probe.tuple_has_metadata and child is not probe.tuple_first

    @classmethod
    def subscript_header_for_slice(
        cls, node: ast.AST, expected_slice: ast.AST
    ) -> tuple[ast.expr, int] | None:
        probe = cls()
        probe.visit(node)
        if probe.sub_value is not None and probe.sub_slice is expected_slice:
            return (probe.sub_value, probe.sub_lineno)
        return None


def _is_in_annotated_metadata(
    parsed: ParsedModule,
    node: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
    proof: RepositoryModuleBindingProof,
) -> bool:
    """Whether `node` sits inside the metadata slots of `typing.Annotated[T, meta...]`
    (which mypy never type-checks)."""

    prev: ast.AST = node
    current = parents.get(node)
    while current is not None:
        if _SoundnessAstProbe.is_metadata_slot(current, prev):
            outer = parents.get(current)
            header = (
                None
                if outer is None
                else _SoundnessAstProbe.subscript_header_for_slice(outer, current)
            )
            if header is not None:
                outer_value, outer_lineno = header
                witness = proof.reference_or_builtin_witness_at(
                    parsed,
                    ExpressionReference.decoded(outer_value).referenced,
                    line=outer_lineno,
                )
                if witness is not None and witness.qualified_name in _ANNOTATED_QUALIFIED:
                    return True
        prev = current
        current = parents.get(current)
    return False


def _is_unchecked_by_mypy(
    parsed: ParsedModule,
    node: ast.expr | ast.stmt,
    node_index: ModuleNodeIndex,
) -> bool:
    """Whether `node` sits on a `# type: ignore` line or inside an unannotated function
    whose body default mypy skips."""

    lines = parsed.source.splitlines()
    if 1 <= node.lineno <= len(lines) and _TYPE_IGNORE_RE.search(lines[node.lineno - 1]) is not None:
        return True
    fn = next(FunctionDefinition.within((node_index.scope_of(node),)), None)
    if fn is None:
        return False
    if declared_annotations(cast(ast.FunctionDef | ast.AsyncFunctionDef, fn)):
        return False
    all_args = (
        *fn.args.posonlyargs,
        *fn.args.args,
        *fn.args.kwonlyargs,
        *variadic_parameters(fn.args),
    )
    return not any(declared_annotations(arg) for arg in all_args)


def _class_field_default_values(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    qualname: str,
    field_name: str,
) -> tuple[ast.expr, ...]:
    """Non-sentinel default expressions declared on `qualname` for `field_name`."""

    body = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget.for_symbol(file_path, qualname)
    ).node.body
    values: list[ast.expr] = []
    for statement in body:
        assignment = AssignmentStatement.decoded(statement)
        if assignment is None or not assignment.values:
            continue
        if assignment.single_name != field_name:
            continue
        assigned = assignment.values[0]
        decoded_call = ExpressionReference.decoded(assigned)
        if decoded_call.callee.attribute_chain in {("field",), ("dataclasses", "field")}:
            kw = decoded_call.keywords.by_name
            if "default" in kw:
                values.append(kw["default"])
            if "default_factory" in kw:
                values.append(kw["default_factory"])
            continue
        values.append(assigned)
    return tuple(values)


def _constructor_field_slot(
    snapshot: CodemodSourceSnapshot,
    class_symbol: str,
    field_name: str,
) -> tuple[int | None, str] | None:
    """Resolve how `class_symbol(...)` accepts `field_name`: `(positional_index, kw_name)`."""

    compact = snapshot.compact_class_index
    mro = compact.declared_mro_authority.resolve(class_symbol).mro_type
    if mro is None:
        return None
    for decl in mro.declarations:
        if decl.dataclass_declaration.fields:
            break
        if "__init__" in decl.direct_declared_member_names:
            target = ResolvedClassTarget.from_rewrite_target(
                snapshot, SourceRewriteTarget.for_symbol(decl.file_path, decl.qualname)
            )
            init_fn = next(
                (
                    stmt
                    for stmt in FunctionDefinition.within(target.node.body)
                    if stmt.name == "__init__"
                ),
                None,
            )
            if init_fn is None:
                return None
            pos_params = (*init_fn.args.posonlyargs, *init_fn.args.args)[1:]
            for idx, param in enumerate(pos_params):
                if param.arg == field_name:
                    return (idx, field_name)
            if any(param.arg == field_name for param in init_fn.args.kwonlyargs):
                return (None, field_name)
            return None
    ordered: list[tuple[str, DataclassInitBinding]] = []
    positions: dict[str, int] = {}
    for decl in reversed(mro.declarations):
        for field_decl in decl.dataclass_declaration.fields:
            if field_decl.role.init_parameter is not True:
                continue
            if field_decl.name in positions:
                ordered[positions[field_decl.name]] = (field_decl.name, field_decl.binding)
            else:
                positions[field_decl.name] = len(ordered)
                ordered.append((field_decl.name, field_decl.binding))
    if field_name not in positions:
        return None
    field_pos = positions[field_name]
    _name, binding = ordered[field_pos]
    if binding is DataclassInitBinding.POSITIONAL:
        pos_idx = sum(
            1
            for _fname, fb in ordered[:field_pos]
            if fb is DataclassInitBinding.POSITIONAL
        )
        return (pos_idx, field_name)
    return (None, field_name)


def _enclosing_class(
    snapshot: CodemodSourceSnapshot, file_path: str, node: ast.AST, parents: Mapping[ast.AST, ast.AST],
) -> str | None:
    """The symbol of the class whose body a node sits in, when the index knows it."""

    names: list[str] = []
    current = parents.get(node)
    while current is not None:
        if isinstance(current, ast.ClassDef):
            names.append(current.name)
        current = parents.get(current)
    if not names:
        return None
    return snapshot.compact_class_index.symbol_for(
        file_path=file_path, qualname=".".join(reversed(names))
    )


@dataclass(frozen=True)
class TypedReceiver:
    """One receiver expression to type, the node it is read at, and what it is for."""

    parsed: ParsedModule
    expression: ast.expr
    anchor: ast.AST
    where: str
    site: MethodReference | None

    def member_name(self, default: str) -> str:
        """The attribute name accessed at this receiver site, or `default` when unattached."""

        return default if self.site is None else self.site.attribute.attr

    def may_pass_keyword(self, name: str) -> bool:
        """Whether the read can bind `name` by keyword; a receiver with no reference
        site (a `super()` read) is assumed to."""

        return self.site is None or self.site.may_pass_keyword(name)

    def may_bind_signatures(self, signatures: tuple[CompactFunctionSignature, ...]) -> bool:
        """Keep unattached reads; otherwise let their call site answer binding."""

        return self.site is None or self.site.may_bind_signatures(signatures)


@dataclass(frozen=True)
class MethodReference:
    """An uncalled member read; later invocations still need receiver proof."""

    file_path: str
    attribute: ast.Attribute

    @staticmethod
    def at_attribute(
        file_path: str, attribute: ast.Attribute, parent: ast.AST | None,
    ) -> MethodReference:
        """Decide immediate-call syntax once from the original indexed parent."""
        if isinstance(parent, ast.Call) and parent.func is attribute:
            return CalledMethodReference(file_path, attribute, parent)
        return MethodReference(file_path, attribute)

    @property
    def where(self) -> str:
        return f"{self.file_path}:{self.attribute.lineno}"

    def may_pass_keyword(self, name: str) -> bool:
        """An uncalled reference's later keyword arguments are not known."""
        return True

    def may_bind_signatures(self, signatures: tuple[CompactFunctionSignature, ...]) -> bool:
        """An uncalled reference's later descriptor binding is not known."""
        return True

    def require_parameter_invocation(self, where: str) -> ast.Call:
        """Require immediate syntax, not a proved destination or activation."""
        raise NeedsInput(f"{where} needs original super invocation binding", NeededInput.PROOF)

    def answer(self, owner, binding):
        raise ValueError(f'{self.where} uses {owner.name!r} other than by calling it')


@dataclass(frozen=True)
class CalledMethodReference(MethodReference):
    """A member's original immediate call, before its receiver is typed."""

    call: ast.Call

    def may_pass_keyword(self, name: str) -> bool:
        """Only actual named keywords or unpacking can pass this keyword."""
        keywords = CallKeywords.of(self.call.keywords)
        return bool(keywords.splats) or name in keywords.names

    def may_bind_signatures(self, signatures: tuple[CompactFunctionSignature, ...]) -> bool:
        """Bind actual syntax in both descriptor forms; keep unknowns conservative."""
        if not signatures:
            return True
        arguments = CompactCallArguments.from_call(self.call, lambda value: value)
        if any(argument.is_unpacked for argument in arguments.positional) or any(
            keyword.is_unpacked for keyword in arguments.keywords
        ):
            return True
        return any(
            signature.without_leading_parameters(receiver_count).bind(
                arguments.positional, arguments.keywords,
            ).is_exact
            for signature in signatures
            for receiver_count in (0, 1)
        )

    def require_parameter_invocation(self, where: str) -> ast.Call:
        """Project original syntax only; native binding remains the caller's duty."""
        return self.call

    def answer(self, owner, binding):
        """Construct an answered use only after the existing binding admission."""
        owner.admits(binding, self.where)
        return MethodCall(self.file_path, self.attribute, self.call)



@dataclass(frozen=True)
class AnsweredUse:
    """One use of the member the proof answers: the attribute, and the expression a
    rewrite replaces."""

    file_path: str
    attribute: ast.Attribute

    @property
    def node(self) -> ast.expr:
        return self.attribute

    @property
    def where(self) -> str:
        return f"{self.file_path}:{self.node.lineno}"


@dataclass(frozen=True)
class MethodCall(AnsweredUse):
    """One call the moved method answers, and the receiver it is called on."""

    call: ast.Call

    @property
    def node(self) -> ast.expr:
        return self.call


class FamilySuperReads(AnsweredMethod):
    """`super().member` from a family class reaches a family declaration (no class outside
    the family declares the member above it), so the proof keeps it with the family's
    other reads instead of refusing it."""

    def bound_class(
        self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...],
    ) -> ClassBinding | None:
        if ExpressionReference.decoded(receiver).callee.attribute_chain == ("super",):
            return ClassBinding(self.symbol)
        return super().bound_class(receiver, file_path, enclosing, scopes)

    def super_read(self, receiver: TypedReceiver) -> TypedReceiver:
        return receiver


@dataclass(frozen=True)
class NamedFamilyMember(FamilySuperReads):
    """A member of a class family given by its name rather than read off its declaration."""

    member_name: str

    @property
    def name(self) -> str:
        return self.member_name


@dataclass(frozen=True)
class MroResolvedMember(NamedFamilyMember):
    """A member by name, read where the class family's MRO picks which class answers it:
    `x.m`, `getattr(x, "m")`, `super().m`, or a lookup by a name that may spell it, on a
    receiver that may be the family. A read of one class's own namespace (`vars(c)["m"]`,
    `c.__dict__.get("m")`, a helper reading `vars(base)` for each base of `__mro__`) gets
    that class's own binding whichever class wins, so it never sees the winner change."""

    def namespace_reads(self, sites: _DynamicAttributeLookupFact) -> tuple[_DynamicLookupSite, ...]:
        """None: a namespace read takes one class's own binding, not the MRO winner."""

        return ()

    def resolving_reads(self) -> tuple[str, ...]:
        """The first read that resolves the member through the family's MRO, or why a
        receiver reading it cannot be typed; none when no read does."""

        try:
            reached = self.reaching(self.references())
        except ValueError as unproved:
            return (str(unproved),)
        if reached:
            return (reached[0][0].where,)
        return self.lookups_reaching_family()

    def own_namespace_reads(self) -> tuple[str, ...]:
        """Where the member is read from a class's own namespace by its name: a string that
        is exactly the name (a namespace key once no MRO read takes it), or a namespace read
        by a name that may spell it."""

        found: list[str] = []
        for parsed in self.snapshot.parsed_modules:
            if self.member_name not in parsed.source:
                continue
            index = parsed.fact(ModuleNodeIndex)
            found.extend(
                f"{parsed.file_path}:{constant.lineno}"
                for constant in index.string_constants
                if constant.value == self.member_name and not _is_docstring(constant, index.parents)
            )
            found.extend(
                site.receiver.where
                for site in parsed.fact(_DynamicAttributeLookupFact).namespaces
                if site.reaches_name(self)
            )
        return tuple(dict.fromkeys(found))


@dataclass(frozen=True)
class AnsweredProperty(AnsweredMethod):
    """A property of a class family: it is answered by every read of its name on a
    family receiver. A write or delete would need a setter it does not have."""

    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
        if not isinstance(site.attribute.ctx, ast.Load):
            raise ValueError(f"{site.where} assigns or deletes the property {self.name!r}")
        self.admits(binding, site.where)
        return AnsweredUse(site.file_path, site.attribute)


@dataclass(frozen=True)
class AnsweredField(AnsweredMethod):
    """A field of a class family, declared `name: T` in the class body: it is
    answered by every read and every write of its name on a family receiver."""

    @property
    def name(self) -> str:
        declaration = self.method
        assert isinstance(declaration, ast.AnnAssign) and isinstance(declaration.target, ast.Name)
        return declaration.target.id

    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
        if isinstance(site.attribute.ctx, ast.Del):
            raise ValueError(f"{site.where} deletes the field {self.name!r}")
        self.admits(binding, site.where)
        return AnsweredUse(site.file_path, site.attribute)


OBJECT_LOOKUPS: frozenset[str] = frozenset({"getattr", "hasattr", "setattr", "delattr"})

NAME_LOOKUPS: frozenset[str] = frozenset({"attrgetter", "methodcaller"})

LOOKUPS: frozenset[str] = OBJECT_LOOKUPS | NAME_LOOKUPS

def attribute_lookup_callee_name(func: ast.expr) -> str | None:
    match func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None

def module_lookup_callee(
    func: ast.expr,
    *,
    builtins_aliases: frozenset[str] = frozenset({"builtins"}),
    operator_aliases: frozenset[str] = frozenset({"operator"}),
) -> str | None:
    """Return the lookup name when `func` calls `builtins`/`operator` directly, not a method like `self.getattr`."""

    match func:
        case ast.Name(id=name) if name in LOOKUPS:
            return name
        case ast.Attribute(value=ast.Name(id=owner), attr=name) if (
            (name in OBJECT_LOOKUPS and owner in builtins_aliases)
            or (name in NAME_LOOKUPS and owner in operator_aliases)
        ):
            return name
    return None

def name_arguments_for_callee(call: ast.Call, callee: str | None) -> list[ast.expr]:
    """The arguments a lookup reads as attribute names for an already-classified callee."""

    if callee in OBJECT_LOOKUPS:
        return call.args[1:2]
    if callee == "methodcaller":
        return call.args[:1]
    if callee in NAME_LOOKUPS:
        return list(call.args)
    return []

def name_arguments(call: ast.Call) -> list[ast.expr]:
    """The arguments a lookup reads as attribute names; none for any other call."""

    return name_arguments_for_callee(call, module_lookup_callee(call.func))


def _namespace_lookup(node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
    """The object whose namespace a read takes by a name that is not a constant
    (`x.__dict__[k]`, `x.__dict__.get(k)`, `vars(x)[k]`), with that name `k`, or None
    for any other node. Only a class's namespace holds its methods and properties: an
    instance's holds its own values. `type(x)` comes back as the call itself, a class
    this proof cannot name."""

    def namespace_of(expression: ast.expr) -> ast.expr | None:
        match expression:
            case ast.Attribute(value=owner, attr="__dict__"):
                return owner
            case ast.Call(func=ast.Name(id="vars"), args=[owner]):
                return owner
        return None

    match node:
        case ast.Subscript(value=value, slice=key) if not isinstance(key, ast.Constant):
            owner = namespace_of(value)
            return None if owner is None else (owner, key)
        case ast.Call(func=ast.Attribute(value=value, attr="get"), args=[key, *_]) if not isinstance(key, ast.Constant):
            owner = namespace_of(value)
            return None if owner is None else (owner, key)
    return None


def _call_argument_for_parameter(
    call: ast.Call,
    positional_index: int,
    param_name: str,
    default_expr: ast.expr | None,
) -> ast.expr | None:
    """Return the argument expression passed to `(positional_index, param_name)` at `call`."""

    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    if any(kw.arg is None for kw in call.keywords):
        return None
    for kw in call.keywords:
        if kw.arg == param_name:
            return kw.value
    if positional_index < len(call.args):
        return call.args[positional_index]
    return default_expr


def _module_local_dispatch_base(
    parsed: ParsedModule,
    owner_cls: ast.ClassDef,
) -> ast.ClassDef | None:
    """If `owner_cls` subclasses a module-top-level dispatch base with `__registry__`, return it."""

    top_classes = {
        stmt.name: stmt
        for stmt in parsed.module.body
        if isinstance(stmt, ast.ClassDef)
    }
    for base_expr in owner_cls.bases:
        if not isinstance(base_expr, ast.Name):
            continue
        base_cls = top_classes.get(base_expr.id)
        if base_cls is None:
            continue
        if any(
            (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == "__registry__")
            or (
                isinstance(item, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__registry__" for t in item.targets)
            )
            for item in base_cls.body
        ):
            return base_cls
    return None


@dataclass(frozen=True)
class _ModuleMethodCallIndexFact(ParsedModuleFact):
    """Per-module index of attribute call sites and dispatch-registry variables, built once per module."""

    calls_by_attr: dict[str, tuple[ast.Call, ...]]
    non_call_attrs: frozenset[str]
    dispatch_vars_by_base: dict[str, frozenset[str]]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleMethodCallIndexFact:
        parents = module.fact(ModuleNodeIndex).parents
        calls_by_attr: dict[str, list[ast.Call]] = {}
        non_call_attrs: set[str] = set()
        dispatch_vars_by_base: dict[str, set[str]] = {}
        for node in ast.walk(module.module):
            match node:
                case ast.Attribute(attr=attr_name):
                    parent = parents.get(node)
                    if isinstance(parent, ast.Call) and parent.func is node:
                        calls_by_attr.setdefault(attr_name, []).append(parent)
                    else:
                        non_call_attrs.add(attr_name)
                case ast.Constant(value=str() as const_name):
                    match parents.get(node):
                        case ast.Call(func=ast.Name(id="getattr" | "hasattr" | "setattr")):
                            non_call_attrs.add(const_name)
                case ast.Assign(
                    targets=[ast.Name(id=var_name)],
                    value=ast.Call(
                        func=ast.Attribute(
                            value=ast.Attribute(
                                value=ast.Name(id=base_name),
                                attr="__registry__",
                            ),
                            attr="get",
                        ),
                    ),
                ):
                    dispatch_vars_by_base.setdefault(base_name, set()).add(var_name)
        return cls(
            calls_by_attr={k: tuple(v) for k, v in calls_by_attr.items()},
            non_call_attrs=frozenset(non_call_attrs),
            dispatch_vars_by_base={k: frozenset(v) for k, v in dispatch_vars_by_base.items()},
        )


def _closed_method_calls_for_name(
    snapshot: CodemodSourceSnapshot,
    method_name: str,
) -> tuple[tuple[str, ast.Call], ...] | None:
    """Resolve closed method calls for one method name, scanning only modules mentioning it."""

    def _build() -> tuple[tuple[str, ast.Call], ...] | None:
        entries: list[tuple[str, ast.Call]] = []
        for mod in snapshot.parsed_modules:
            if method_name not in mod.source:
                continue
            fact = mod.fact(_ModuleMethodCallIndexFact)
            if method_name in fact.non_call_attrs:
                return None
            for call in fact.calls_by_attr.get(method_name, ()):
                entries.append((mod.file_path, call))
        return tuple(entries)

    return snapshot.retained_operation_derivation(
        (_ModuleMethodCallIndexFact, "closed_method_calls_for_name", method_name),
        _build,
    )


def closed_parameter_call_argument_spans(
    snapshot: CodemodSourceSnapshot,
    parsed: ParsedModule,
    name_node: ast.Name,
) -> tuple[ReceiverSpan, ...] | None:
    """When `name_node` reads an unannotated positional parameter of a closed-caller
    nested function or method, return the `ReceiverSpan`s of every call-site argument."""

    node_index = parsed.fact(ModuleNodeIndex)
    parents = node_index.parents
    fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    current: ast.AST | None = parents.get(name_node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = current
            break
        if isinstance(current, (ast.ClassDef, ast.Lambda)):
            return None
        current = parents.get(current)
    if fn is None or not node_index.bound_once(name_node):
        return None
    full_pos = (*fn.args.posonlyargs, *fn.args.args)
    raw_idx = next(
        (idx for idx, arg in enumerate(full_pos) if arg.arg == name_node.id),
        None,
    )
    if raw_idx is None or full_pos[raw_idx].annotation is not None:
        return None
    defaults = fn.args.defaults
    first_default_idx = len(full_pos) - len(defaults)
    default_expr = (
        defaults[raw_idx - first_default_idx]
        if raw_idx >= first_default_idx
        else None
    )
    # Locate the lexical parent container (enclosing function or enclosing class).
    container = parents.get(fn)
    while container is not None and not isinstance(
        container, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
    ):
        container = parents.get(container)
    if isinstance(container, (ast.FunctionDef, ast.AsyncFunctionDef)):
        # Nested function: every load of `fn.name` in `container` must be a direct call.
        spans: list[ReceiverSpan] = []
        pending: list[ast.AST] = [stmt for stmt in container.body if stmt is not fn]
        while pending:
            item = pending.pop()
            if item is fn:
                continue
            if isinstance(item, ast.Name) and item.id == fn.name and isinstance(item.ctx, ast.Load):
                parent = parents.get(item)
                if not isinstance(parent, ast.Call) or parent.func is not item:
                    return None
                arg_expr = _call_argument_for_parameter(
                    parent, raw_idx, name_node.id, default_expr
                )
                if arg_expr is None:
                    return None
                spans.append(ReceiverSpan.of(parsed.file_path, arg_expr))
                continue
            pending.extend(ast.iter_child_nodes(item))
        return tuple(dict.fromkeys(spans)) if spans else None
    if not isinstance(container, ast.ClassDef):
        return None
    if fn.name.startswith("__") and fn.name.endswith("__"):
        return None
    is_static = any(
        isinstance(dec, ast.Name) and dec.id == "staticmethod"
        for dec in fn.decorator_list
    )
    if any(
        isinstance(dec, ast.Name) and dec.id in ("property", "abstractmethod")
        for dec in fn.decorator_list
    ):
        return None
    if not is_static and raw_idx == 0:
        return None
    call_arg_idx = raw_idx if is_static else raw_idx - 1
    # Subcase 2a: module-local `*DispatchCase` subclass dispatched via `Base.__registry__`.
    dispatch_base = _module_local_dispatch_base(parsed, container)
    if dispatch_base is not None:
        base_name = dispatch_base.name
        owner_name = container.name
        mod_fact = parsed.fact(_ModuleMethodCallIndexFact)
        dispatch_vars = mod_fact.dispatch_vars_by_base.get(base_name, frozenset())
        if dispatch_vars and all(
            mod.file_path == parsed.file_path
            or (base_name not in mod.source and owner_name not in mod.source)
            for mod in snapshot.parsed_modules
        ):
            allowed_receivers = dispatch_vars | {base_name, owner_name}
            local_spans: list[ReceiverSpan] = []
            for call in mod_fact.calls_by_attr.get(fn.name, ()):
                if not isinstance(call.func, ast.Attribute):
                    continue
                recv = call.func.value
                is_dispatch_recv = (
                    (
                        isinstance(recv, ast.Call)
                        and isinstance(recv.func, ast.Name)
                        and recv.func.id in allowed_receivers
                    )
                    or (isinstance(recv, ast.Name) and recv.id in allowed_receivers)
                )
                if not is_dispatch_recv:
                    continue
                arg_expr = _call_argument_for_parameter(
                    call, call_arg_idx, name_node.id, default_expr
                )
                if arg_expr is None:
                    return None
                local_spans.append(ReceiverSpan.of(parsed.file_path, arg_expr))
            if local_spans:
                return tuple(dict.fromkeys(local_spans))
    # Subcase 2b: lazy per-name lookup of globally closed method calls across the snapshot.
    closed_entries = _closed_method_calls_for_name(snapshot, fn.name)
    if not closed_entries:
        return None
    global_spans: list[ReceiverSpan] = []
    for mod_file_path, call in closed_entries:
        arg_expr = _call_argument_for_parameter(
            call, call_arg_idx, name_node.id, default_expr
        )
        if arg_expr is None:
            return None
        global_spans.append(ReceiverSpan.of(mod_file_path, arg_expr))
    return tuple(dict.fromkeys(global_spans)) if global_spans else None


def dynamic_access(node: ast.AST, name: str) -> bool:
    """Whether a node reaches an attribute of this name by a string, past any receiver typing."""

    return isinstance(node, ast.Call) and any(
        isinstance(argument, ast.Constant) and argument.value == name
        for argument in name_arguments(node)
    )


@dataclass(frozen=True)
class _ModuleImportAdjacency:
    """Snapshot-wide module import adjacency for sound family-instance reachability."""

    imports_of: Mapping[str, frozenset[str]]
    importers_of: Mapping[str, frozenset[str]]
    parsed_by_module: Mapping[str, ParsedModule]
    parsed_by_file: Mapping[str, ParsedModule]
    module_by_file: Mapping[str, str]


_INDENTED_IMPORT_RE = re.compile(r"^[ \t]+(?:from|import)\s", re.MULTILINE)


def _snapshot_import_adjacency(snapshot: CodemodSourceSnapshot) -> _ModuleImportAdjacency:
    def _build() -> _ModuleImportAdjacency:
        graph = snapshot.module_import_graph
        parsed_by_module = {m.module_name: m for m in snapshot.parsed_modules}
        parsed_by_file = {m.file_path: m for m in snapshot.parsed_modules}
        module_by_file = {m.file_path: m.module_name for m in snapshot.parsed_modules}
        top_level_edges = graph.import_edges_by_module
        imports_sets: dict[str, set[str]] = {name: set() for name in parsed_by_module}
        importers_sets: dict[str, set[str]] = {name: set() for name in parsed_by_module}
        for parsed in snapshot.parsed_modules:
            edges = set(top_level_edges.get(parsed.module_name, ()))
            if _INDENTED_IMPORT_RE.search(parsed.source) is not None:
                stmts = parsed.fact(ModuleImportStatements)
                from_stmts = frozenset(stmts.import_froms)
                for stmt in stmts.inner_imports:
                    if stmt not in from_stmts:
                        for alias in stmt.names:
                            edges.update(graph.known_import_targets(alias.name))
                for stmt, resolved in parsed.fact(ModuleImportFromTargets).entries:
                    edges.update(graph.known_import_targets(resolved))
                    for alias in stmt.names:
                        if alias.name != "*":
                            candidate = f"{resolved}.{alias.name}"
                            if candidate in parsed_by_module:
                                edges.add(candidate)
            edges.discard(parsed.module_name)
            for target in edges:
                if target in parsed_by_module:
                    imports_sets[parsed.module_name].add(target)
                    importers_sets[target].add(parsed.module_name)
        return _ModuleImportAdjacency(
            imports_of={k: frozenset(v) for k, v in imports_sets.items()},
            importers_of={k: frozenset(v) for k, v in importers_sets.items()},
            parsed_by_module=parsed_by_module,
            parsed_by_file=parsed_by_file,
            module_by_file=module_by_file,
        )

    return snapshot.retained_operation_derivation(
        ("answered_method_import_adjacency",), _build
    )


@dataclass(frozen=True)
class _ModuleSymbolAccessFact(ParsedModuleFact):
    """Cached per-module import bindings and name references for family reachability."""

    import_targets: tuple[str, ...]
    from_imports: tuple[tuple[int, str | None, tuple[tuple[str, str], ...]], ...]
    referenced_names: frozenset[str]
    non_base_referenced_names: frozenset[str]
    has_module_globals_call: bool

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleSymbolAccessFact:
        syntax_index = module.syntax_index
        import_targets = tuple(
            alias.name
            for _idx, stmt in syntax_index.indexed_nodes_of_type(ast.Import)
            for alias in stmt.names
        )
        from_imports = tuple(
            (
                stmt.level,
                stmt.module,
                tuple((alias.name, alias.asname or alias.name) for alias in stmt.names),
            )
            for _idx, stmt in syntax_index.indexed_nodes_of_type(ast.ImportFrom)
        )
        base_node_ids = {
            id(base)
            for _idx, cls_node in syntax_index.indexed_nodes_of_type(ast.ClassDef)
            for base in cls_node.bases
        }
        referenced_names: set[str] = set()
        non_base_referenced_names: set[str] = set()
        for _idx, name_node in syntax_index.indexed_nodes_of_type(ast.Name):
            referenced_names.add(name_node.id)
            if id(name_node) not in base_node_ids:
                non_base_referenced_names.add(name_node.id)
        name_ids = {
            id(name_node): name_node.id
            for _idx, name_node in syntax_index.indexed_nodes_of_type(ast.Name)
        }
        has_module_globals_call = any(
            not call.args
            and not call.keywords
            and name_ids.get(id(call.func)) in ("globals", "vars")
            for _idx, call in syntax_index.indexed_nodes_of_type(ast.Call)
        )
        return cls(
            import_targets=import_targets,
            from_imports=from_imports,
            referenced_names=frozenset(referenced_names),
            non_base_referenced_names=frozenset(non_base_referenced_names),
            has_module_globals_call=has_module_globals_call,
        )


def _declaring_module_produces_family(
    parsed: ParsedModule,
    *,
    family_class_names: frozenset[str],
    ancestor_class_names: frozenset[str],
) -> bool:
    """Whether a declaring module references a family class (outside its own `ClassDef`)
    or a registry ancestor (outside class base lists and tracked `ClassDef`s)."""

    tracked_class_names = family_class_names | ancestor_class_names
    syntax_index = parsed.syntax_index
    parents = syntax_index.parent_index
    class_names_by_id: dict[int, str] = {}
    base_node_ids: set[int] = set()
    for _idx, cls_node in syntax_index.indexed_nodes_of_type(ast.ClassDef):
        class_names_by_id[id(cls_node)] = cls_node.name
        for base in cls_node.bases:
            base_node_ids.add(id(base))
    for _idx, node in syntax_index.indexed_nodes_of_type(ast.Name):
        in_family_name = node.id in family_class_names
        in_ancestor_name = node.id in ancestor_class_names
        if not in_family_name and not in_ancestor_name:
            continue
        if in_ancestor_name and not in_family_name and id(node) in base_node_ids:
            continue
        enclosing_tracked = False
        cursor = parents.get(node)
        while cursor is not None:
            enclosing_name = class_names_by_id.get(id(cursor))
            if enclosing_name is not None:
                if in_family_name and enclosing_name in family_class_names:
                    enclosing_tracked = True
                    break
                if in_ancestor_name and not in_family_name and enclosing_name in tracked_class_names:
                    enclosing_tracked = True
                    break
            cursor = parents.get(cursor)
        if not enclosing_tracked:
            return True
    return False


def _transitive_module_closure(
    seeds: set[str],
    adjacency: Mapping[str, frozenset[str]],
) -> set[str]:
    visited = set(seeds)
    stack = list(seeds)
    while stack:
        current = stack.pop()
        for neighbor in adjacency.get(current, ()):
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    return visited


_DYNAMIC_SCOPE_CALLS: frozenset[str] = frozenset({"locals", "vars", "globals"})


def _escape_enclosing_function(
    node: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
    funcs_by_node: Mapping[ast.AST, ast.FunctionDef | ast.AsyncFunctionDef],
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    current = parents.get(node)
    while current is not None:
        if (fn := funcs_by_node.get(current)) is not None:
            return fn
        current = parents.get(current)
    return None


def _escape_enclosing_class(
    node: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
    classes_by_node: Mapping[ast.AST, ast.ClassDef],
) -> ast.ClassDef | None:
    current = parents.get(node)
    while current is not None:
        if (cls := classes_by_node.get(current)) is not None:
            return cls
        current = parents.get(current)
    return None


def _is_return_annotation_node(
    node: ast.AST,
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    returns = fn.returns
    if returns is None:
        return False
    current: ast.AST | None = node
    while current is not None and current is not fn:
        if current is returns:
            return True
        current = parents.get(current)
    return False


def _is_param_or_local_annotation(
    node: ast.AST,
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    parents: Mapping[ast.AST, ast.AST],
    ann_by_node: Mapping[ast.AST, ast.AnnAssign],
) -> bool:
    current: ast.AST | None = node
    while current is not None and current is not fn:
        parent = parents.get(current)
        if parent is None:
            return False
        ann = ann_by_node.get(parent)
        if ann is not None and ann.annotation is current:
            return True
        if parent is fn.args or parents.get(parent) is fn.args:
            return True
        current = parent
    return False


def _annotated_param_name(
    node: ast.AST,
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    parents: Mapping[ast.AST, ast.AST],
) -> str | None:
    all_args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    by_annotation: dict[ast.AST, str] = {
        ann: arg.arg for arg in all_args if (ann := arg.annotation)
    }
    current: ast.AST | None = node
    while current is not None and current is not fn:
        if current in by_annotation:
            return by_annotation[current]
        current = parents.get(current)
    return None


def _local_var_assigned_from_family_call(
    name_node: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
    calls_by_node: Mapping[ast.AST, ast.Call],
) -> str | None:
    parent = parents.get(name_node)
    call = calls_by_node.get(parent) if parent is not None else None
    if call is None or call.func is not name_node:
        return None
    stmt = parents.get(call)
    assignment = AssignmentStatement.decoded(stmt) if stmt is not None else None
    if assignment is None or assignment.value is not call:
        return None
    return assignment.single_name


def _same_module_call_forwarding_param(
    read: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
    calls_by_node: Mapping[ast.AST, ast.Call],
    allowed_methods: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    module_funcs: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str] | None:
    parent = parents.get(read)
    if parent is None:
        return None
    call = calls_by_node.get(parent)
    kw_name: str | None = None
    if call is None:
        grandparent = parents.get(parent)
        call = calls_by_node.get(grandparent) if grandparent is not None else None
        if call is None:
            return None
        kw_name = next(
            (name for name, value in CallKeywords.of(call.keywords).by_name.items() if value is read),
            None,
        )
        if kw_name is None:
            return None

    chain = ExpressionReference.decoded(call.func).attribute_chain or ()
    target_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    is_method = False
    match chain:
        case ("self", method_name) if method_name in allowed_methods:
            target_fn = allowed_methods[method_name]
            is_method = True
        case (func_name,) if func_name in module_funcs:
            target_fn = module_funcs[func_name]
        case _:
            return None

    if kw_name is not None:
        valid_kw = {arg.arg for arg in (*target_fn.args.args, *target_fn.args.kwonlyargs)}
        return (target_fn, kw_name) if kw_name in valid_kw else None

    if any(StarredArgument.within(call.args)):
        return None
    pos_idx = next((idx for idx, arg in enumerate(call.args) if arg is read), None)
    if pos_idx is None:
        return None
    pos_params = (*target_fn.args.posonlyargs, *target_fn.args.args)
    param_idx = pos_idx + (1 if is_method else 0)
    if param_idx >= len(pos_params):
        return None
    return (target_fn, pos_params[param_idx].arg)


def _method_may_escape_self(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    parents: Mapping[ast.AST, ast.AST],
    attrs_by_node: Mapping[ast.AST, ast.Attribute],
    names_by_node: Mapping[ast.AST, ast.Name],
    load_ctxs: set[ast.Load],
) -> bool:
    if fn.decorator_list:
        return True
    params = fn.args.posonlyargs or fn.args.args
    if not params:
        return True
    self_name = params[0].arg
    for body_stmt in fn.body:
        for node in ast.walk(body_stmt):
            name_node = names_by_node.get(node)
            if name_node is None or name_node.ctx not in load_ctxs:
                continue
            if name_node.id in {"locals", "vars", "globals", "eval", "exec"}:
                return True
            if name_node.id != self_name:
                continue
            parent = parents.get(name_node)
            attr_parent = attrs_by_node.get(parent) if parent is not None else None
            if attr_parent is None or attr_parent.value is not name_node:
                return True
    return False
