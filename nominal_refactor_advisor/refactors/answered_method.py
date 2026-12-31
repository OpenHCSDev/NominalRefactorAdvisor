"""A method of a class family and the calls it answers, each receiver typed by its binding, the declarations or the type checker."""
from __future__ import annotations
import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from time import monotonic
from typing import ClassVar, Protocol, cast
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, variadic_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.binding_proofs import RepositoryModuleBindingProof
from nominal_refactor_advisor.call_binding import CompactFunctionSignature
from nominal_refactor_advisor.class_index import DataclassInitBinding
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declared_receivers import DeclaredInstance
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.foreign_family import AssignmentStatement, ElementComprehension, LoopIteration, NestedScope, StatementBlock, ast_within
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, LEXICAL_SCOPE_BINDING_AUTHORITY, ScopeBindingCollector
from nominal_refactor_advisor.module_node_index import ModuleImportFromTargets, ModuleImportStatements, ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import InferredReceiverType, ProbeOwnerResolver
from nominal_refactor_advisor.product_flow import CompactCallArguments
from nominal_refactor_advisor.refactors.field_defaults import ClassFieldDefaults
from nominal_refactor_advisor.value_expression import CompactValueExpression
from dataclasses import KW_ONLY

_PROTOCOL_BASES: frozenset[str] = frozenset({f'{Protocol.__module__}.{Protocol.__qualname__}', 'typing_extensions.Protocol'})
_UNIVERSAL_SUPERTYPES: frozenset[str] = _PROTOCOL_BASES | frozenset({f'{object.__module__}.{object.__qualname__}', object.__qualname__, f'{type.__module__}.{type.__qualname__}', type.__qualname__, 'typing.Any', 'Any'})
_ANNOTATED_QUALIFIED: frozenset[str] = frozenset({'typing.Annotated', 'typing_extensions.Annotated'})
_TYPE_IGNORE_RE = re.compile('#\\s*type:\\s*ignore\\b')
_FOREIGN_STRUCTURAL_PREFIXES: tuple[str, ...] = ('collections.abc.', 'typing.', 'typing_extensions.')
_MODULE_BUILTIN_DUNDERS: frozenset[str] = frozenset({'__doc__', '__name__', '__file__', '__package__', '__spec__', '__loader__', '__cached__'})
_REPLACE_FUNCTIONS: frozenset[tuple[str, ...]] = frozenset({('replace',), ('dataclasses', 'replace'), ('copy', 'replace')})
_DYNAMIC_SCOPE_CALLS: frozenset[str] = frozenset({'locals', 'vars', 'globals'})
_INDENTED_IMPORT_RE = re.compile('^[ \\t]+(?:from|import)\\s', re.MULTILINE)
_NESTED_SCOPES = NestedScope.__args__
_FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

OBJECT_LOOKUPS: frozenset[str] = frozenset({'getattr', 'hasattr', 'setattr', 'delattr'})
NAME_LOOKUPS: frozenset[str] = frozenset({'attrgetter', 'methodcaller'})
LOOKUPS: frozenset[str] = OBJECT_LOOKUPS | NAME_LOOKUPS
STRING_METHODS: frozenset[str] = frozenset({'split', 'rsplit', 'partition', 'rpartition', 'strip', 'lstrip', 'rstrip', 'lower', 'upper', 'decode', 'removeprefix', 'removesuffix', 'replace', 'splitlines', 'casefold'})
STRING_SOURCES: frozenset[tuple[str, ...]] = frozenset({('os', 'environ'), ('os', 'environ', 'get'), ('os', 'getenv'), ('bytes', 'fromhex')})
STRING_TYPES: frozenset[str] = frozenset({'str', 'bytes'})
COLLECTIONS: frozenset[tuple[str, ...]] = frozenset({('tuple',), ('list',), ('frozenset',), ('set',)})
MAPPING_TYPES: frozenset[str] = frozenset({'dict', 'Mapping', 'MutableMapping'})
HOPS: int = 3


class MypyProofRequired(NeedsInput):
    """Nominal refusal raised when allow_mypy=False encounters unannotated receivers."""

    @classmethod
    def for_member(cls, symbol: str, member: str, count: int) -> MypyProofRequired:
        return cls(
            f'`{symbol}.{member}` has {count} unannotated receiver(s) requiring mypy (skipped under --fast-only)',
            NeededInput.PROOF,
        )


def _is_unshadowed_in_enclosing_scopes(parsed: ParsedModule, read: ast.Name, *, include_module: bool) -> bool:
    name = read.id
    parents = parsed.fact(ModuleNodeIndex).parents
    node: ast.AST | None = parents.get(read)
    while node is not None and (include_module or not isinstance(node, ast.Module)):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node):
                    return False
                collector = ScopeBindingCollector()
                for stmt in node.body if isinstance(node.body, list) else [node.body]:
                    collector.visit(stmt)
                if name in collector.binding_nodes:
                    return False
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                collector = ScopeBindingCollector()
                for gen in node.generators:
                    collector.visit(gen.target)
                if name in collector.binding_nodes:
                    return False
            case ast.ClassDef() | ast.Module():
                collector = ScopeBindingCollector()
                for stmt in node.body:
                    collector.visit(stmt)
                if name in collector.binding_nodes:
                    return False
        node = parents.get(node)
    return True


@dataclass(frozen=True)
class AnsweredMethod:
    snapshot: CodemodSourceSnapshot
    source_class: ResolvedClassTarget
    method: ast.FunctionDef | ast.AsyncFunctionDef | ast.AnnAssign | ast.Assign
    _: KW_ONLY
    _fn_name: object = None
    _fn_answer: object = None
    "The member's declaration in the class body."
    @property
    def name(self) -> str:
        if self._fn_name is not None: return self._fn_name(self)
        match self.method:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                return name
            case ast.AnnAssign(target=ast.Name(id=name)):
                return name
            case ast.Assign(targets=[ast.Name(id=name)]):
                return name
            case _:
                raise ValueError(f'Unsupported class-body declaration for AnsweredMethod: {ast.dump(self.method)}')
    @cached_property
    def symbol(self) -> str:
        return self.source_class.required_symbol(self.snapshot)
    @cached_property
    def descendants(self) -> frozenset[str]:
        return frozenset(self.snapshot.compact_class_index.descendant_symbols(self.symbol))
    @cached_property
    def family(self) -> frozenset[str]:
        return self.descendants | {self.symbol}
    @cached_property
    def lineage(self) -> frozenset[str]:
        index = self.snapshot.compact_class_index
        return self.family | frozenset(anc for sym in self.family for anc in index.ancestor_symbols(sym))
    @cached_property
    def _foreign_ancestors(self) -> tuple[frozenset[str], bool]:
        compact_classes = self.snapshot.compact_class_index.classes_by_symbol
        foreign: set[str] = set()
        opaque = False
        for symbol in self.lineage:
            if (decl := compact_classes.get(symbol)) is None:
                continue
            if not decl.base_references_are_complete:
                opaque = True
            for ref in decl.base_references:
                if (qualified := ref.qualified_name) is None:
                    opaque = True
                elif qualified not in compact_classes:
                    foreign.add(qualified)
        return (frozenset(foreign), opaque)
    def _is_scanned_protocol(self, symbol: str) -> bool:
        compact = self.snapshot.compact_class_index
        classes = compact.classes_by_symbol
        return any((decl := classes.get(cand)) is not None and any(ref.qualified_name in _PROTOCOL_BASES for ref in decl.base_references) for cand in (symbol, *compact.ancestor_symbols(symbol)))
    def may_be_family(self, symbol: str) -> bool:
        if symbol in self.family or symbol in _UNIVERSAL_SUPERTYPES:
            return True
        if symbol in (index := self.snapshot.compact_class_index).classes_by_symbol:
            return not self.family.isdisjoint(index.descendant_symbols(symbol)) or self._is_scanned_protocol(symbol)
        foreign, opaque = self._foreign_ancestors
        return opaque or symbol in foreign or symbol.startswith(_FOREIGN_STRUCTURAL_PREFIXES)
    @cached_property
    def family_declarations(self) -> dict[tuple[str, str], str]:
        classes = self.snapshot.compact_class_index.classes_by_symbol
        return {(classes[sym].file_path, classes[sym].qualname): sym for sym in self.family if sym in classes}
    @cached_property
    def overriding(self) -> tuple[str, ...]:
        classes = self.snapshot.compact_class_index.classes_by_symbol
        return tuple(classes[sym].qualname for sym in self.descendants if sym in classes and self.name in _class_body_bound_names(self.snapshot, sym))
    @cached_property
    def overridden(self) -> tuple[str, ...]:
        return self.snapshot.compact_class_index.overridden_declarations(self.symbol, self.name)
    def require_sole_dispatch(self, verb: str) -> None:
        if self.overriding:
            raise ValueError(f'{self.overriding!r} override {self.name!r}; {verb} breaks their dispatch')
        if (known_overridden := self.snapshot.compact_class_index.declaring_ancestors(self.symbol, self.name)):
            raise ValueError(f"{self.symbol}.{self.name} overrides {known_overridden!r}; {verb} sends every receiver typed as the base to the base's answer")
        if (opaque_bases := tuple(dict.fromkeys(spelled for _sym, spelled in self.snapshot.compact_class_index.unscanned_bases_that_may_declare(self.symbol, self.name)))):
            raise ValueError(f'{self.symbol}.{self.name} inherits from opaque external base(s) {opaque_bases!r} not proved free of {self.name!r}; {verb} cannot rule out dispatch through an opaque base')
    def named_class(self, file_path: str, name: str, scopes: tuple[ast.AST, ...], resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]]=frozenset()) -> ClassBinding | None:
        if (lookup := (file_path, name, scopes)) in resolving:
            return None
        resolving = resolving | {lookup}
        scope_cache: dict[ast.AST, dict[str, NameBinding]] = self.snapshot.retained_operation_derivation(('answered_method_scope_bindings',), dict)
        for scope in scopes:
            if (binding_map := scope_cache.get(scope)) is None:
                binding_map = _scope_bindings_map(scope)
                scope_cache[scope] = binding_map
            if (binding := binding_map.get(name)) is not None:
                return binding.class_binding(self, file_path, scope, resolving)
        return None
    def class_symbol(self, file_path: str, expression: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> str | None:
        scopes = _name_scopes(expression, parents)
        match expression:
            case ast.Name(id=name):
                return binding.symbol if isinstance((binding := self.named_class(file_path, name, scopes)), (NamedClass, OtherClass)) else None
            case ast.Attribute(value=ast.Name(id=module), attr=name):
                if not isinstance((binding := self.named_class(file_path, module, scopes)), OtherModule):
                    return None
                provider = self.snapshot.module_import_graph.unique_source_file_for_module_name(binding.symbol)
                return found.symbol if provider is not None and isinstance((found := self.named_class(provider.file_path, name, (self.snapshot.module_nodes_by_file_path[provider.file_path],))), (NamedClass, OtherClass)) else None
        return None
    def declared_class(self, file_path: str, qualname: str) -> ClassBinding | None:
        if (family := self.family_declarations.get((file_path, qualname))) is not None:
            return NamedClass(family)
        return None if (other := self.class_declarations.get((file_path, qualname))) is None else OtherClass(other)
    @cached_property
    def class_declarations(self) -> dict[tuple[str, str], str]:
        return {(decl.file_path, decl.qualname): sym for sym, decl in self.snapshot.compact_class_index.classes_by_symbol.items()}
    def answers(self, symbols: tuple[str, ...], where: str, *, non_nominal: bool=False, member_name: str | None=None) -> bool:
        attr_name = self.name if member_name is None else member_name
        inside = tuple(sym for sym in symbols if sym in self.family)
        if symbols and len(inside) == len(symbols):
            return True
        NeedsInput.fail_if(not symbols, f'{where} reads {attr_name!r} on a receiver typed by no declaration; it needs an annotation that says which class answers', NeededInput.SOURCE_CHANGE)
        if not non_nominal and not any(self.may_be_family(sym) for sym in symbols):
            return False
        raise NeedsInput(f'{where} reads {attr_name!r} on a receiver that may be {symbols!r}, which can hold a `{self.symbol}` instance without guaranteeing it; it needs a narrowed or family-typed receiver', NeededInput.SOURCE_CHANGE)
    def bound_class(self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...]) -> ClassBinding | None:
        return self.named_class(file_path, receiver.id, scopes) if isinstance(receiver, ast.Name) else None
    def admits(self, binding: ReceiverBinding, where: str) -> None:
        """Raise for a call whose receiver would change what the method means: it needs input."""
    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse: return self._fn_answer(self, site, binding) if self._fn_answer is not None else site.answer(self, binding)
    def answering_calls(
        self,
        *,
        prevalidate_use: Callable[[AnsweredUse], object] | None = None,
        allow_mypy: bool = True,
    ) -> tuple[AnsweredUse, ...]:
        return self.answered_uses(
            self.reaching(self.references(), prevalidate_use=prevalidate_use, allow_mypy=allow_mypy)
        )
    def answered_uses(self, reached: Sequence[tuple[TypedReceiver, ReceiverBinding]], *, additional: Sequence[AnsweredUse]=()) -> tuple[AnsweredUse, ...]:
        answering = (*(self.answer(receiver.site, binding) for receiver, binding in reached if receiver.site), *additional)
        identities_by_node: dict[ast.AST, set[int]] = {}
        for use in answering:
            identities_by_node.setdefault(use.node, set()).add(id(use))
        visited: set[ast.AST] = set()
        for site in answering:
            if site.node in visited:
                continue
            for node in ast.walk(site.node):
                if (ids := identities_by_node.get(node)) and (len(ids) > 1 or id(site) not in ids):
                    raise ValueError(f'{site.where} nests one answered use inside another')
            visited.add(site.node)
        return answering
    @cached_property
    def _family_reachable_file_paths(self) -> frozenset[str] | None:
        if len((snapshot := self.snapshot).parsed_modules) <= 1:
            return None
        imports_of, importers_of, parsed_by_module, parsed_by_file, module_by_file = _snapshot_import_adjacency(snapshot)
        graph = snapshot.module_import_graph
        classes = snapshot.compact_class_index.classes_by_symbol
        declaring_modules: set[str] = set()
        family_names: set[str] = set()
        reexport_family: dict[str, set[str]] = {}
        reexport_ancestors: dict[str, set[str]] = {}
        tracked_declaring_modules: set[str] = set()
        for symbol in self.family:
            if (cls := classes.get(symbol)) is None or (mod_name := module_by_file.get(cls.file_path)) is None:
                continue
            short = cls.qualname.split('.', 1)[0]
            declaring_modules.add(mod_name)
            tracked_declaring_modules.add(mod_name)
            family_names.add(short)
            reexport_family.setdefault(mod_name, set()).add(short)
        registry_ancestors: set[str] = set()
        for symbol in self.lineage - self.family:
            if (cls := classes.get(symbol)) is None:
                continue
            anc_parsed = parsed_by_file.get(cls.file_path)
            if not (any(meta not in {'ABCMeta', 'abc.ABCMeta', 'type'} for meta in cls.metaclass_names) or '__init_subclass__' in cls.direct_declared_member_names or (anc_parsed is not None and '__subclasses__' in anc_parsed.source)):
                continue
            if (mod_name := module_by_file.get(cls.file_path)) is None:
                continue
            short = cls.qualname.split('.', 1)[0]
            registry_ancestors.add(symbol)
            tracked_declaring_modules.add(mod_name)
            reexport_ancestors.setdefault(mod_name, set()).add(short)
        if not declaring_modules:
            return None
        producers: set[str] = set()
        for mod_name in tracked_declaring_modules:
            if (parsed := parsed_by_module.get(mod_name)) is None:
                continue
            if parsed.fact(_ModuleSymbolAccessFact).has_module_globals_call or _declaring_module_produces_family(parsed, family_class_names=frozenset(reexport_family.get(mod_name, frozenset())), ancestor_class_names=frozenset(reexport_ancestors.get(mod_name, frozenset()))):
                producers.add(mod_name)
        pending_sources = list(tracked_declaring_modules)
        while pending_sources:
            src_mod = pending_sources.pop()
            src_family = reexport_family.get(src_mod, frozenset())
            src_anc = reexport_ancestors.get(src_mod, frozenset())
            if not src_family and not src_anc:
                continue
            for importer in importers_of.get(src_mod, ()):
                if importer in producers or (parsed := parsed_by_module.get(importer)) is None:
                    continue
                source_file = graph.source_file_for_path(parsed.file_path)
                fact = parsed.fact(_ModuleSymbolAccessFact)
                if any(src_mod in graph.known_import_targets(imported) for imported in fact.import_targets):
                    producers.add(importer)
                    continue
                added_reexport = False
                for level, raw_mod, pairs in fact.from_imports:
                    if (resolved := source_file.module_path_identity.resolve_import_from_module(imported_module=raw_mod, level=level)) is None:
                        continue
                    if resolved == src_mod:
                        for orig, bound in pairs:
                            if orig == '*':
                                producers.add(importer)
                                if src_family - reexport_family.get(importer, set()):
                                    reexport_family.setdefault(importer, set()).update(src_family)
                                    added_reexport = True
                                if src_anc - reexport_ancestors.get(importer, set()):
                                    reexport_ancestors.setdefault(importer, set()).update(src_anc)
                                    added_reexport = True
                            elif orig in src_family:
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
                    elif any(orig != '*' and f'{resolved}.{orig}' == src_mod for orig, _bound in pairs):
                        producers.add(importer)
                if added_reexport:
                    pending_sources.append(importer)
        if not producers:
            return None
        seeds = set(producers) if registry_ancestors or self._family_has_self_or_method_escape() else {m for m in producers if m not in parsed_by_module or self._module_may_escape_family(parsed_by_module[m], reexport_family.get(m, set()) | family_names)}
        reachable_mods = declaring_modules | producers | _transitive_module_closure(_transitive_module_closure(seeds, importers_of), imports_of)
        return frozenset(parsed_by_module[m].file_path for m in reachable_mods if m in parsed_by_module)
    def _family_has_self_or_method_escape(self) -> bool:
        class_index = self.snapshot.compact_class_index
        classes = class_index.classes_by_symbol
        short_names = frozenset(cls.qualname.split('.', 1)[0] for sym in self.family if (cls := classes.get(sym)) is not None)
        declaring_lines: dict[str, set[int]] = {}
        for symbol in self.family:
            if (cls := classes.get(symbol)) is None:
                continue
            if any(anc not in self.family for anc in class_index.ancestor_symbols(symbol)):
                return True
            declaring_lines.setdefault(cls.file_path, set()).add(cls.line)
        for parsed in self.snapshot.parsed_modules:
            if (lines := declaring_lines.get(parsed.file_path)) is None:
                continue
            parents = parsed.fact(ModuleNodeIndex).parents
            for _idx, cls_node in parsed.syntax_index.indexed_nodes_of_type(ast.ClassDef):
                if cls_node.lineno not in lines:
                    continue
                for stmt in cls_node.body:
                    if isinstance(stmt, _FUNC_NODES) and _method_may_escape_self(stmt, parents):
                        return True
                    if isinstance(stmt, ast.AnnAssign) and any(ExpressionReference.decoded(n).terminal_name in short_names for n in ast.walk(stmt.annotation)):
                        return True
        return False
    def _module_may_escape_family(self, parsed: ParsedModule, family_names: set[str]) -> bool:
        if parsed.has_star_import:
            return True
        local_names = set(family_names)
        for _level, _raw_mod, pairs in parsed.fact(_ModuleSymbolAccessFact).from_imports:
            local_names.update(bound for orig, bound in pairs if orig in family_names)
        index = parsed.fact(ModuleNodeIndex)
        parents = index.parents
        load_names = tuple(node for _i, node in parsed.syntax_index.indexed_nodes_of_type(ast.Name) if isinstance(node.ctx, ast.Load))
        seeded_vars: dict[ast.FunctionDef | ast.AsyncFunctionDef, set[str]] = {}
        for name_node in load_names:
            if name_node.id not in local_names:
                continue
            if (owner_fn := _enclosing_node(name_node, parents, _FUNC_NODES)) is None or _is_return_annotation_node(name_node, owner_fn, parents):
                return True
            if _is_param_or_local_annotation(name_node, owner_fn, parents):
                if (param_name := _annotated_param_name(name_node, owner_fn, parents)) is not None:
                    seeded_vars.setdefault(owner_fn, set()).add(param_name)
                continue
            if (bound_var := _local_var_assigned_from_family_call(name_node, parents)) is None:
                return True
            seeded_vars.setdefault(owner_fn, set()).add(bound_var)
        if not seeded_vars:
            return False
        names_by_fn: dict[ast.FunctionDef | ast.AsyncFunctionDef, list[ast.Name]] = {}
        for name_node in load_names:
            if (owner_fn := _enclosing_node(name_node, parents, _FUNC_NODES)) is not None:
                names_by_fn.setdefault(owner_fn, []).append(name_node)
        dynamic_scope_fns = {owner_fn for call in index.calls if (ExpressionReference.decoded(call.func).terminal_name or '') in _DYNAMIC_SCOPE_CALLS and (owner_fn := _enclosing_node(call, parents, _FUNC_NODES)) is not None}
        module_funcs = {stmt.name: stmt for stmt in parsed.module.body if isinstance(stmt, _FUNC_NODES)}
        class_index = self.snapshot.compact_class_index
        classes_by_symbol = class_index.classes_by_symbol
        by_line = {c.line: sym for sym, c in classes_by_symbol.items() if c.file_path == parsed.file_path}
        class_methods: dict[ast.ClassDef, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {cls_node: {s.name: s for s in cls_node.body if isinstance(s, _FUNC_NODES)} for _idx, cls_node in parsed.syntax_index.indexed_nodes_of_type(ast.ClassDef) if (symbol := by_line.get(cls_node.lineno)) is not None and not any((desc := classes_by_symbol.get(d_sym)) is None or desc.file_path != parsed.file_path for d_sym in class_index.descendant_symbols(symbol))}
        checked_vars: dict[ast.FunctionDef | ast.AsyncFunctionDef, set[str]] = {}
        pending = [(fn, var) for fn, vars_set in seeded_vars.items() for var in vars_set]
        while pending:
            fn, var = pending.pop()
            if var in (seen := checked_vars.setdefault(fn, set())):
                continue
            seen.add(var)
            if fn in dynamic_scope_fns:
                return True
            owner_class = _enclosing_node(fn, parents, (ast.ClassDef,))
            allowed_methods = class_methods.get(owner_class, {}) if owner_class is not None else {}
            for read in names_by_fn.get(fn, ()):
                if read.id != var:
                    continue
                if (parent := parents.get(read)) is None:
                    return True
                if isinstance(parent, ast.Attribute) and parent.value is read:
                    continue
                if (target := _same_module_call_forwarding_param(read, parents, allowed_methods, module_funcs)) is None:
                    return True
                target_fn, target_param = target
                if target_param not in checked_vars.get(target_fn, set()):
                    pending.append((target_fn, target_param))
        return False
    def references(self) -> list[TypedReceiver]:
        reachable_paths = self._family_reachable_file_paths
        attr_pattern = re.compile(f"""(?:\\.\\s*{re.escape(self.name)}\\b|['\\"]{re.escape(self.name)}['\\"])""")
        receivers: list[TypedReceiver] = []
        for parsed in self.snapshot.parsed_modules:
            if (reachable_paths is not None and parsed.file_path not in reachable_paths) or self.name not in parsed.source or attr_pattern.search(parsed.source) is None:
                continue
            index = parsed.fact(ModuleNodeIndex)
            parents = index.parents
            for call in index.calls:
                if dynamic_access(call, self.name):
                    self.reached_by_string(f'{parsed.file_path}:{call.lineno}')
            for node in index.attributes_by_attr.get(self.name, ()):
                if cast(object, node) is self.method:
                    continue
                where = f'{parsed.file_path}:{node.lineno}'
                site = MethodReference.at_attribute(parsed.file_path, node, parents.get(node))
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'super':
                    self.collect_super_references(TypedReceiver(parsed, node.value, node, where, site), parents, receivers)
                else:
                    receivers.append(TypedReceiver(parsed, node.value, node, where, site))
        return receivers
    def reached_by_string(self, where: str) -> None:
        raise ValueError(f'{where} reaches {self.name!r} by a string')
    def collect_super_references(self, receiver: TypedReceiver, parents: Mapping[ast.AST, ast.AST], receivers: list[TypedReceiver]) -> None:
        if _enclosing_class(self.snapshot, receiver.parsed.file_path, receiver.anchor, parents) in self.family:
            receivers.append(self.super_read(receiver))
    def super_read(self, receiver: TypedReceiver) -> TypedReceiver:
        raise ValueError(f'{receiver.where} reaches {self.name!r} through super()')
    def _attribute_name_is_mutated(self, name: str) -> bool:
        cache = self.snapshot.retained_operation_derivation(('answered_method_mutated_attr_cache',), dict)
        if (cached := cache.get(name)) is not None:
            return cached
        attr_pattern = re.compile(f'\\.\\s*{re.escape(name)}\\b')
        mutated = any(name in p.source and attr_pattern.search(p.source) is not None and name in p.fact(_module_mutated_attributes_fact_derive) for p in self.snapshot.parsed_modules)
        cache[name] = mutated
        return mutated
    def _receiver_is_bound_once(self, parsed: ParsedModule, read: ast.Name) -> bool:
        if parsed.fact(ModuleNodeIndex).bound_once(read):
            return True
        return read.id in parsed.fact(_module_single_bound_names_fact_derive) and not self._attribute_name_is_mutated(read.id) and _is_unshadowed_in_enclosing_scopes(parsed, read, include_module=False)
    @staticmethod
    def _multi_bound_value_spans(parsed: ParsedModule, read: ast.AST, name: str) -> tuple[ReceiverSpan, ...] | None:
        parents = parsed.fact(ModuleNodeIndex).parents
        defining_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        current: ast.AST | None = parents.get(read)
        while current is not None and not isinstance(current, ast.Module):
            match current:
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    collector = ScopeBindingCollector()
                    for gen in current.generators:
                        collector.visit(gen.target)
                    if name in collector.binding_nodes:
                        return None
                case ast.Lambda() | ast.ClassDef():
                    return None
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(current):
                        return None
                    collector = ScopeBindingCollector()
                    for stmt in current.body:
                        collector.visit(stmt)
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
        pending: list[ast.AST] = list(defining_fn.body)
        while pending:
            match (item := pending.pop()):
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    nc = ScopeBindingCollector()
                    for stmt in item.body:
                        nc.visit(stmt)
                    if name in nc.global_names:
                        return None
                    if name in nc.nonlocal_names:
                        binding_scopes.append(item)
                        pending.extend(item.body)
                case ast.ClassDef() | ast.Lambda():
                    continue
                case _:
                    pending.extend(ast.iter_child_nodes(item))
        spans: list[ReceiverSpan] = []
        for scope in binding_scopes:
            collector = ScopeBindingCollector()
            for stmt in scope.body:
                collector.visit(stmt)
            if name in collector.global_names:
                return None
            for bnode in collector.binding_nodes.get(name, ()):
                match (parent := parents.get(bnode)):
                    case ast.Assign(targets=[target], value=rhs) if target is bnode:
                        spans.append(ReceiverSpan.of(parsed.file_path, rhs))
                    case ast.AnnAssign(target=target, value=rhs) if target is bnode and rhs is not None:
                        spans.append(ReceiverSpan.of(parsed.file_path, rhs))
                    case ast.For(target=target) | ast.AsyncFor(target=target) | ast.AugAssign(target=target) if target is bnode:
                        spans.append(ReceiverSpan.of(parsed.file_path, bnode))
                    case ast.Tuple(elts=target_elts) if isinstance((assign_node := parents.get(parent)), ast.Assign) and len(assign_node.targets) == 1 and assign_node.targets[0] is parent and (match_pos := next((i for i, e in enumerate(target_elts) if e is bnode), None)) is not None:
                        match assign_node.value:
                            case ast.Tuple(elts=value_elts) if len(value_elts) == len(target_elts) and not any(isinstance(e, ast.Starred) for e in (*target_elts, *value_elts)):
                                spans.append(ReceiverSpan.of(parsed.file_path, value_elts[match_pos]))
                            case _:
                                spans.append(ReceiverSpan.of(parsed.file_path, bnode))
                    case _:
                        return None
        return tuple(dict.fromkeys(spans)) if spans else None
    def reaching(
        self,
        receivers: Sequence[TypedReceiver],
        *,
        prevalidate_use: Callable[[AnsweredUse], object] | None = None,
        allow_mypy: bool = True,
    ) -> list[tuple[TypedReceiver, ReceiverBinding]]:
        reached_t, undeclared, multi_undeclared, blocking_t = self.declared_reach(receivers)
        reached = list(reached_t)
        blocking_needs = list(blocking_t)
        untyped: list[ValueError] = []
        if undeclared or multi_undeclared:
            if blocking_needs:
                NeedsInput.refuse_all([NeedsInput(need, NeededInput.SOURCE_CHANGE) for need in blocking_needs])
            if not allow_mypy:
                raise MypyProofRequired.for_member(self.symbol, self.name, len(undeclared) + len(multi_undeclared))
            if reached and prevalidate_use is not None:
                for use in self.answered_uses(reached):
                    prevalidate_use(use)
            elif reached:
                self.answered_uses(reached)
            all_spans = [*undeclared, *(s for _, extra, _ in multi_undeclared for s in extra)]
            answers = self.snapshot.type_checker.receiver_types(tuple(dict.fromkeys(all_spans)))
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
                verdicts = list(initial_verdicts)
                for span in extra_spans:
                    try:
                        inferred = answers[span].require_inferred(f'{receiver.where}: for a binding of `{ast.unparse(receiver.expression)}`')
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
                        blocking_needs.append(f'{receiver.where} reads `{ast.unparse(receiver.expression)}`, whose bindings include both `{self.symbol}` and another type')
        NeedsInput.refuse_all([*untyped, *(NeedsInput(need, NeededInput.SOURCE_CHANGE) for need in blocking_needs)])
        refused: list[ValueError] = []
        for r, binding in reached:
            binding.verify_soundness(self, r, refused)
        NeedsInput.refuse_all(refused)
        return reached
    def _verify_receiver_soundness(self, receiver: TypedReceiver, refused: list[ValueError]) -> None:
        typing = self.snapshot.declared_receiver_typing
        classes = self.snapshot.compact_class_index.classes_by_symbol
        if not (path := ProbeOwnerResolver.of(receiver.parsed).owner(receiver.expression).path).steps:
            refused.extend(NeedsInput(f"{receiver.where} reads {self.name!r} through unchecked `cast({cast_root.annotation}, ...)`, whose value is not proved to be in `{self.symbol}`'s family", NeededInput.PROOF) for cast_root in path.root.cast_roots() if not (val_syms := cast_root.value.declared(typing).class_symbols()) or any(sym not in self.family for sym in val_syms))
        if (receiver_ident := ExpressionReference.decoded(receiver.expression).identifier) is not None and (local_reason := self._local_binding_violation(receiver.parsed, receiver.expression, receiver_ident)) is not None:
            refused.append(NeedsInput(f'{receiver.where} reads {self.name!r} on `{receiver_ident}`, which {local_reason}', NeededInput.PROOF))
        holder_fields: list[tuple[str, str]] = []
        for branch in path.branch_paths_with():
            if (root_syms := (current := branch.root.declared(typing)).class_symbols()) and all(sym in self.family for sym in root_syms):
                for holder_sym in branch.root.called_holder_symbols(typing):
                    if holder_sym in classes:
                        holder_fields.extend(self._holder_family_fields(holder_sym))
            for step in branch.steps:
                if (next_syms := (next_type := step.applied(current, typing)).class_symbols()) and all(sym in self.family for sym in next_syms):
                    step.collect_holder_fields(current, classes, self._holder_family_fields, holder_fields)
                current = next_type
        refused.extend(NeedsInput(f'{receiver.where} reads {self.name!r} through `{hs}.{fn}`, which {violation}', NeededInput.PROOF) for hs, fn in dict.fromkeys(holder_fields) if (violation := self.snapshot.retained_operation_derivation(('answered_method_holder_field_violation', self.symbol, hs, fn), lambda hs=hs, fn=fn: self._compute_holder_field_violation(hs, fn))) is not None)
    def _holder_family_fields(self, holder_symbol: str) -> tuple[tuple[str, str], ...]:
        typing = self.snapshot.declared_receiver_typing
        if (mro := self.snapshot.compact_class_index.declared_mro_authority.resolve(holder_symbol).mro_type) is None:
            return ()
        receiver_instance = DeclaredInstance((holder_symbol,))
        seen_names: set[str] = set()
        found: list[tuple[str, str]] = []
        for decl in mro.declarations:
            for member in decl.direct_member_declarations:
                if member.name in seen_names:
                    continue
                seen_names.add(member.name)
                if (member_syms := typing.member_read(holder_symbol, member.name, receiver_instance).class_symbols()) and all(sym in self.family for sym in member_syms):
                    found.append((holder_symbol, member.name))
        return tuple(found)
    def _local_binding_violation(self, parsed: ParsedModule, read: ast.expr, name: str) -> str | None:
        node_index = parsed.fact(ModuleNodeIndex)
        parents = node_index.parents
        if not isinstance((fn := node_index.scope_of(read)), _FUNC_NODES):
            return None
        for default in _parameter_defaults_for_name(fn.args, name):
            if (reason := self._value_outside_family_reason(parsed, default, parents, unchecked=_is_unchecked_by_mypy(parsed, default, node_index))) is not None:
                return reason
        scope = ScopeBindingCollector()
        for stmt in fn.body:
            scope.visit(stmt)
        for bound_node in scope.binding_nodes.get(name, ()):
            if isinstance((ann_assign := parents.get(bound_node)), ast.AnnAssign) and ann_assign.target is bound_node and (rhs := ann_assign.value) is not None and (reason := self._value_outside_family_reason(parsed, rhs, parents, unchecked=_is_unchecked_by_mypy(parsed, rhs, node_index))) is not None:
                return reason
        return None
    def _value_outside_family_reason(self, parsed: ParsedModule, expression: ast.expr, parents: Mapping[ast.AST, ast.AST], *, unchecked: bool) -> str | None:
        if ast.unparse(expression) == 'None':
            return None
        if (direct_sym := self.class_symbol(parsed.file_path, expression, parents)) is not None:
            return None if direct_sym in self.family else f"{parsed.file_path}:{expression.lineno} populates with `{direct_sym}` (outside `{self.symbol}`'s family)"
        outside = ProbeOwnerResolver.of(parsed).owner(expression).path.declared(self.snapshot.declared_receiver_typing).outside_family_symbols(self.family)
        if outside is None:
            return f"{parsed.file_path}:{expression.lineno} populates in unchecked code with `{ast.unparse(expression)}` (not proved to be in `{self.symbol}`'s family)" if unchecked else None
        return f"{parsed.file_path}:{expression.lineno} populates with `{', '.join(outside)}` (outside `{self.symbol}`'s family)" if outside and (unchecked or not any(self.may_be_family(sym) for sym in outside)) else None
    def _compute_holder_field_violation(self, holder_symbol: str, field_name: str) -> str | None:
        typing = self.snapshot.declared_receiver_typing
        if not (field_syms := typing.member_read(holder_symbol, field_name, DeclaredInstance((holder_symbol,))).class_symbols()) or not all(sym in self.family for sym in field_syms):
            return None
        compact = self.snapshot.compact_class_index
        classes = compact.classes_by_symbol
        holder_family = frozenset((holder_symbol, *compact.descendant_symbols(holder_symbol)))
        slots_by_sub: dict[str, tuple[int | None, str]] = {}
        for sub_sym in holder_family:
            if (slot := _constructor_field_slot(self.snapshot, sub_sym, field_name)) is not None:
                slots_by_sub[sub_sym] = slot
            if (sub_decl := classes.get(sub_sym)) is None:
                continue
            sub_parsed = self.snapshot.parsed_module_for_source_path(sub_decl.file_path)
            sub_index = sub_parsed.fact(ModuleNodeIndex)
            for default_expr in _class_field_default_values(self.snapshot, sub_decl.file_path, sub_decl.qualname, field_name):
                if (reason := self._value_outside_family_reason(sub_parsed, default_expr, sub_index.parents, unchecked=_is_unchecked_by_mypy(sub_parsed, default_expr, sub_index))) is not None:
                    return reason
        short_names = frozenset(classes[sym].simple_name for sym in holder_family if sym in classes)
        field_mutated = self._attribute_name_is_mutated(field_name)
        proof = self.snapshot.module_binding_proof
        for parsed in self.snapshot.parsed_modules:
            source = parsed.source
            has_holder = any(n in source for n in short_names)
            has_replace = 'replace' in source and field_name in source
            has_write = field_mutated and field_name in source
            if not (has_holder or has_replace or has_write):
                continue
            node_index = parsed.fact(ModuleNodeIndex)
            parents = node_index.parents
            if has_holder or has_replace:
                for _idx, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call):
                    if has_holder:
                        witness = proof.reference_or_builtin_witness_at(parsed, ExpressionReference.decoded(call.func).referenced, line=call.lineno)
                        target_sym = witness.qualified_name if witness is not None and witness.qualified_name in holder_family else None
                        if target_sym is None and (direct_cls := self.class_symbol(parsed.file_path, call.func, parents)) in holder_family:
                            target_sym = direct_cls
                        if target_sym is not None and target_sym in slots_by_sub:
                            pos_idx, kw_name = slots_by_sub[target_sym]
                            unchecked = _is_in_annotated_metadata(parsed, call, parents, proof) or _is_unchecked_by_mypy(parsed, call, node_index)
                            keywords = CallKeywords.of(call.keywords)
                            arg = keywords.by_name.get(kw_name)
                            if arg is None and pos_idx is not None:
                                if any(isinstance(a, ast.Starred) for a in call.args[:pos_idx + 1]):
                                    if unchecked:
                                        return f'{parsed.file_path}:{call.lineno} passes unpacked arguments in unchecked code to `{target_sym}`'
                                    continue
                                if pos_idx < len(call.args):
                                    arg = call.args[pos_idx]
                            if arg is None:
                                if unchecked and keywords.splats:
                                    return f'{parsed.file_path}:{call.lineno} passes unpacked keywords in unchecked code to `{target_sym}`'
                                continue
                            if (reason := self._value_outside_family_reason(parsed, arg, parents, unchecked=unchecked)) is not None:
                                return reason
                    if has_replace and call.args and ExpressionReference.decoded(call.func).attribute_chain in _REPLACE_FUNCTIONS and (replaced_arg := CallKeywords.of(call.keywords).by_name.get(field_name)) is not None and any(sym in holder_family for sym in ProbeOwnerResolver.of(parsed).owner(call.args[0]).resolved(typing).class_symbols()):
                        if (reason := self._value_outside_family_reason(parsed, replaced_arg, parents, unchecked=_is_in_annotated_metadata(parsed, call, parents, proof) or _is_unchecked_by_mypy(parsed, call, node_index))) is not None:
                            return reason
            if has_write:
                write_pairs = [*((assign, target, assign.value) for _i, assign in parsed.syntax_index.indexed_nodes_of_type(ast.Assign) for target in assign.targets), *((ann, ann.target, ann.value) for _i, ann in parsed.syntax_index.indexed_nodes_of_type(ast.AnnAssign) if ann.value is not None)]
                for stmt, target, rhs in write_pairs:
                    if isinstance(target, ast.Attribute) and target.attr == field_name and any(sym in holder_family for sym in ProbeOwnerResolver.of(parsed).owner(target.value).resolved(typing).class_symbols()):
                        if (reason := self._value_outside_family_reason(parsed, rhs, parents, unchecked=_is_unchecked_by_mypy(parsed, stmt, node_index))) is not None:
                            return reason
        return None
    def inferred_answers(self, inferred: InferredReceiverType, receiver: TypedReceiver) -> bool:
        member = receiver.member_name(self.name)
        inferred.require_classes(f'{receiver.where} reads {member!r}')
        return self.answers(inferred.classes, receiver.where, non_nominal=not inferred.instances and not inferred.families, member_name=member)
    def declared_reach(self, receivers: Sequence[TypedReceiver]) -> tuple[tuple[tuple[TypedReceiver, ReceiverBinding], ...], dict[ReceiverSpan, TypedReceiver], tuple[tuple[TypedReceiver, tuple[ReceiverSpan, ...], tuple[bool, ...]], ...], tuple[str, ...]]:
        snapshot, typing = self.snapshot, self.snapshot.declared_receiver_typing
        owner_cache = snapshot.retained_operation_derivation(('answered_method_probe_owner_cache',), dict)
        call_spans_cache = snapshot.retained_operation_derivation(('answered_method_closed_call_spans_cache',), dict)
        def _cached_owner(parsed: ParsedModule, expr: ast.expr):
            key = (parsed.file_path, id(expr))
            if key not in owner_cache:
                owner_cache[key] = ProbeOwnerResolver.of(parsed).owner(expr).resolved(typing)
            return owner_cache[key]
        def _cached_call_spans(parsed: ParsedModule, expr: ast.Name):
            key = (parsed.file_path, id(expr))
            if key not in call_spans_cache:
                call_spans_cache[key] = closed_parameter_call_argument_spans(snapshot, parsed, expr)
            return call_spans_cache[key]
        reached: list[tuple[TypedReceiver, ReceiverBinding]] = []
        undeclared: dict[ReceiverSpan, TypedReceiver] = {}
        multi_undeclared: list[tuple[TypedReceiver, tuple[ReceiverSpan, ...], tuple[bool, ...]]] = []
        blocking_needs: list[str] = []
        def _queue_multi_or_fail(receiver: TypedReceiver) -> bool:
            if not isinstance(receiver.expression, ast.Name) or self._receiver_is_bound_once(receiver.parsed, receiver.expression):
                return False
            if (multi_spans := self._multi_bound_value_spans(receiver.parsed, receiver.expression, receiver.expression.id)) is None:
                raise NeedsInput(f'{receiver.where} reads `{receiver.expression.id}`, which its scope binds more than once, so no one type holds every value it has', NeededInput.PROOF)
            multi_undeclared.append((receiver, multi_spans, ()))
            return True
        for receiver in receivers:
            parents = receiver.parsed.fact(ModuleNodeIndex).parents
            if _rebound(receiver.expression, parents):
                rebound_owner = _cached_owner(receiver.parsed, receiver.expression)
                rebound_symbols = () if rebound_owner.type_checker_spans() else rebound_owner.class_symbols()
                rebound_initial = (True,) if rebound_symbols and all(s in self.family for s in rebound_symbols) else (False,) if rebound_symbols and not any(self.may_be_family(s) for s in rebound_symbols) else None
                if rebound_initial is not None and (multi_spans := self._multi_bound_value_spans(receiver.parsed, receiver.expression, ast.unparse(receiver.expression))):
                    multi_undeclared.append((receiver, multi_spans, rebound_initial))
                    continue
                raise NeedsInput(f'{receiver.where} needs a receiver type proof for `{ast.unparse(receiver.expression)}`: its function rebinds it, so cannot prove whether it is `{self.symbol}`', NeededInput.PROOF)
            if isinstance(receiver.expression, ast.Name) and (receiver.expression.id in _MODULE_BUILTIN_DUNDERS and (not self._attribute_name_is_mutated(receiver.expression.id)) and _is_unshadowed_in_enclosing_scopes(receiver.parsed, receiver.expression, include_module=True)):
                continue
            if (bound := self.bound_class(receiver.expression, receiver.parsed.file_path, _enclosing_class(snapshot, receiver.parsed.file_path, receiver.anchor, parents), _name_scopes(receiver.anchor, parents))) is not None:
                bound.record_if_reaching(reached, receiver)
                continue
            if (spans := (owner := _cached_owner(receiver.parsed, receiver.expression)).type_checker_spans()):
                if _queue_multi_or_fail(receiver):
                    continue
                if isinstance(receiver.expression, ast.Name) and (call_spans := _cached_call_spans(receiver.parsed, receiver.expression)) is not None:
                    multi_undeclared.append((receiver, call_spans, ()))
                    continue
                undeclared[spans[0]] = receiver
            elif (symbols := owner.class_symbols()) and all(s in self.family for s in symbols):
                reached.append((receiver, ReceiverBinding(self.symbol)))
            elif symbols and not any(self.may_be_family(s) for s in symbols):
                continue
            elif not symbols:
                try:
                    self.answers(symbols, receiver.where, member_name=receiver.member_name(self.name))
                except NeedsInput as missing:
                    blocking_needs.append(str(missing))
            elif not _queue_multi_or_fail(receiver):
                undeclared[ReceiverSpan.of(receiver.parsed.file_path, receiver.expression)] = receiver
        return (tuple(reached), undeclared, tuple(multi_undeclared), tuple(blocking_needs))
    def _field_literal_names(self, source: tuple[str, str]) -> frozenset[str] | None:
        cache = self.snapshot.retained_operation_derivation(('answered_method_field_literal_names',), dict)
        if source not in cache:
            cache[source] = _compute_field_literal_names(self.snapshot, source[0], source[1])
        return cache[source]
    def attribute_may_spell(self, attribute: str) -> bool:
        if attribute not in self._attribute_verdicts:
            self._attribute_verdicts[attribute] = _attribute_may_spell(self, attribute)
        return self._attribute_verdicts[attribute]
    @cached_property
    def _attribute_verdicts(self) -> dict[str, bool]:
        return {}
    @cached_property
    def is_dataclass_field(self) -> bool:
        classes = self.snapshot.compact_class_index.classes_by_symbol
        return any(self.name in (classes[sym].own_dataclass_field_names or ()) for sym in self.lineage if sym in classes)
    @cached_property
    def spelled_in_strings(self) -> tuple[str, ...]:
        return self.string_spelling(self.name)
    def string_spelling(self, name: str) -> tuple[str, ...]:
        if name.isidentifier():
            def _build_index() -> dict[str, tuple[str, ...]]:
                tok_re = re.compile(r'[A-Za-z0-9_]+')
                buckets: dict[str, list[str]] = {}
                for parsed in self.snapshot.parsed_modules:
                    entries = parsed.fact(_module_non_docstring_strings_fact_derive)
                    fp = parsed.file_path
                    for lineno, text in entries:
                        loc = f'{fp}:{lineno}'
                        for tok in set(tok_re.findall(text)):
                            buckets.setdefault(tok, []).append(loc)
                return {k: tuple(v) for k, v in buckets.items()}
            return self.snapshot.retained_operation_derivation(('answered_method_string_spelling_index',), _build_index).get(name, ())
        def _build() -> tuple[str, ...]:
            word = re.compile(f'(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])')
            found: list[str] = []
            for parsed in self.snapshot.parsed_modules:
                if name not in parsed.source:
                    continue
                entries = parsed.fact(_module_non_docstring_strings_fact_derive)
                found.extend(f'{parsed.file_path}:{lineno}' for lineno, text in entries if name in text and word.search(text))
            return tuple(found)
        return self.snapshot.retained_operation_derivation(('answered_method_string_spelling', name), _build)
    def lookups_reaching_family(self, *, allow_mypy: bool = True) -> tuple[str, ...]:
        found: list[str] = []
        receivers: list[TypedReceiver] = []
        unbounded: list[TypedReceiver] = []
        namespaces: list[TypedReceiver] = []
        unbounded_namespaces: list[TypedReceiver] = []
        passed_name_sites: list[tuple[TypedReceiver, _LookupNames]] = []
        lookup_index = _snapshot_dynamic_lookup_index(self.snapshot)
        reachable_paths = self._family_reachable_file_paths
        entries = lookup_index if reachable_paths is None else tuple(e for e in lookup_index if e.file_path in reachable_paths)
        total_entries = len(entries)
        last_progress = monotonic()
        for idx, entry in enumerate(entries, start=1):
            if (now := monotonic()) - last_progress >= 1.0:
                CodemodProgress.phase(f'reflective lookup for {self.name!r}: scanning {idx}/{total_entries} ({entry.file_path})')
                last_progress = now
            sites = entry.fact
            found.extend(sites.unconditional_wheres)
            found.extend(recv.where for recv, names in sites.field_lookups if names.reaches(self))
            for recv, names in self.namespace_reads(sites):
                if not names.reaches(self):
                    continue
                if not names.spells(self):
                    unbounded_namespaces.append(recv)
                elif isinstance(recv.expression, ast.Call):
                    found.append(recv.where)
                else:
                    namespaces.append(recv)
            if (closed_hits := entry.closed_receivers_by_name.get(self.name)):
                receivers.extend(closed_hits)
            for recv, names in entry.other_receivers:
                if isinstance(names, (_PassedName, _FieldNames, _AttributeName)):
                    passed_name_sites.append((recv, names))
                else:
                    names.collect_receiver(self, recv, receivers, unbounded)
        if passed_name_sites:
            CodemodProgress.phase(f'reflective lookup for {self.name!r}: filtering {len(passed_name_sites)} deferred lookup site(s)')
            d_reached, d_undeclared, d_multi, _ = self.declared_reach([recv for recv, _ in passed_name_sites])
            possibly_family_ids = {*(id(r) for r, _ in d_reached), *(id(r) for r in d_undeclared.values()), *(id(r) for r, _, _ in d_multi)}
            for recv, names in passed_name_sites:
                if id(recv) in possibly_family_ids:
                    names.collect_receiver(self, recv, receivers, unbounded)
        if receivers:
            CodemodProgress.phase(f'reflective lookup for {self.name!r}: typing {len(receivers)} lookup receiver(s)')
        try:
            found.extend(r.where for r, _ in self.reaching(receivers, allow_mypy=allow_mypy))
        except MypyProofRequired:
            raise
        except ValueError as error:
            found.append(str(error))
        if namespaces:
            CodemodProgress.phase(f'reflective lookup for {self.name!r}: typing {len(namespaces)} namespace receiver(s)')
        try:
            found.extend(owner.where for r, binding in self.reaching(namespaces, allow_mypy=allow_mypy) for owner in binding.namespace_owners(r))
        except MypyProofRequired:
            raise
        except ValueError as error:
            found.append(str(error))
        if unbounded or unbounded_namespaces:
            CodemodProgress.phase(f'reflective lookup for {self.name!r}: checking {len(unbounded)} unbounded lookup(s) and {len(unbounded_namespaces)} namespace read(s)')
        return (*found, *self._unbounded_lookups_on_family(unbounded, unbounded_namespaces))
    def _reachable_lookup_modules(self) -> tuple[ParsedModule, ...]:
        return tuple(self.snapshot.parsed_modules) if (reachable_paths := self._family_reachable_file_paths) is None else tuple(p for p in self.snapshot.parsed_modules if p.file_path in reachable_paths)
    def collect_enumerated_lookup(self, receiver: TypedReceiver, unbounded: list[TypedReceiver]) -> None:
        unbounded.append(receiver)
    def namespace_reads(self, sites: _DynamicAttributeLookupFact) -> tuple[tuple[TypedReceiver, _LookupNames], ...]:
        return sites.namespaces
    def _unbounded_lookups_on_family(self, lookups: Sequence[TypedReceiver], namespaces: Sequence[TypedReceiver]) -> tuple[str, ...]:
        blocking: list[str] = []
        unresolved: list[str] = []
        for is_ns, items in ((False, lookups), (True, namespaces)):
            if not items:
                continue
            try:
                d_reached = self.declared_reach(items)[0]
                reached_by_id: dict[int, list[tuple[TypedReceiver, ReceiverBinding]]] = {}
                for r, b in d_reached:
                    reached_by_id.setdefault(id(r), []).append((r, b))
                for item in items:
                    hits = reached_by_id.get(id(item), ())
                    if (any(b.namespace_owners(r) for r, b in hits) if is_ns else bool(hits)):
                        blocking.append(item.where)
                    else:
                        unresolved.append(item.where)
                continue
            except ValueError:
                pass
            for item in items:
                try:
                    d_reached = self.declared_reach((item,))[0]
                    if (any(b.namespace_owners(r) for r, b in d_reached) if is_ns else bool(d_reached)):
                        blocking.append(item.where)
                        continue
                except ValueError:
                    pass
                unresolved.append(item.where)
        if unresolved:
            shown = ', '.join(unresolved[:12]) + (f' and {len(unresolved) - 12} more' if len(unresolved) > 12 else '')
            CodemodProgress.phase(f'dynamic lookups not bounded, not blocking ({len(unresolved)}): {shown}')
        return tuple(blocking)


def _field_name_source_read_by(module: ParsedModule, names: Sequence[ast.expr], node_index: ModuleNodeIndex) -> _LookupNames:
    chain = ExpressionReference.decoded(names[0]).attribute_chain if len(names) == 1 else None
    method = None if chain is None or len(chain) != 2 else node_index.scope_of(names[0])
    owner = None if method is None else node_index.scope_of(method)
    if not isinstance(owner, ast.ClassDef) or node_index.scope_of(owner) is not None or chain is None or _first_parameter(method) != chain[0]:
        return _OpenNames()
    return _FieldNames((f'{module.module_name}.{owner.name}', chain[1]))


@dataclass(frozen=True, kw_only=True)
class _LookupNames(ABC):
    def reaches(self, method: AnsweredMethod) -> bool:
        if self._fn_reaches is not None: return self._fn_reaches(self, method)
        raise NotImplementedError
    _state: tuple[object, ...] = ()
    _fn_reaches: object = None
    _fn_spells: object = None
    def spells(self, method: AnsweredMethod) -> bool: return self._fn_spells(self, method) if self._fn_spells is not None else self.reaches(method)
    def collect_receiver(self, method: AnsweredMethod, receiver: TypedReceiver, receivers: list[TypedReceiver], unbounded: list[TypedReceiver]) -> None:
        if self.spells(method):
            receivers.append(receiver)
        elif self.reaches(method):
            unbounded.append(receiver)
    def judged_without_receiver(self, site: tuple[TypedReceiver, _LookupNames]) -> tuple[TypedReceiver, _LookupNames] | None:
        return site
    @staticmethod
    def of(module: ParsedModule, names: Sequence[ast.expr], node_index: ModuleNodeIndex) -> _LookupNames:
        if (closed := _closed_literal_attr_names(names, node_index.parents)) is not None:
            return _ClosedNames(closed)
        if len(names) == 1 and (origin := _name_origin_of(module, node_index, names[0])) is not None:
            return origin
        return _field_name_source_read_by(module, names, node_index).or_attribute(names)
    def or_attribute(self, names: Sequence[ast.expr]) -> _LookupNames:
        return self
    def collect_followed_enumeration(self, method: AnsweredMethod, where: str, followed: list[str]) -> None:
        return None


class _ClassQualnameWalk(_LookupNames):
    _NON_TYPE_ANNOTATION_NAMES: ClassVar[frozenset[str]] = frozenset({'str', 'int', 'float', 'bool', 'bytes', 'bytearray', 'complex', 'tuple', 'list', 'dict', 'set', 'frozenset', 'Path', 'PurePath', 'Decimal', 'UUID', 'datetime', 'date', 'time', 'timedelta', 'Literal', 'None'})
    _ALLOWED_ANNOTATION_TOKENS: ClassVar[frozenset[str]] = _NON_TYPE_ANNOTATION_NAMES | frozenset({'ClassVar', 'Final', 'Optional', 'Annotated', 'Required', 'NotRequired', 'Union'})
    @classmethod
    def matches_call(cls, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool:
        if (call_match := re.fullmatch('getattr\\(([A-Za-z_]\\w*),\\s*([A-Za-z_]\\w*)\\)', (call_src := ast.unparse(call)))) is None:
            return False
        var_name, part_name = call_match.group(1), call_match.group(2)
        if (assign := parents.get(call)) is None or not re.fullmatch(f'{var_name}(?:\\s*:\\s*[^=]+)?\\s*=\\s*{re.escape(call_src)}', ast.unparse(assign)) or (loop := parents.get(assign)) is None:
            return False
        loop_src = ast.unparse(loop)
        if not re.fullmatch(f"""for\\s+{part_name}\\s+in\\s+.+\\.split\\(\\s*['\\"]\\.['\\"]\\s*\\):""", loop_src.splitlines()[0].strip()) or len(re.findall(f'\\b{var_name}\\b', loop_src)) != 2 or (parent := parents.get(loop)) is None or loop not in (siblings := list(ast.iter_child_nodes(parent))):
            return False
        loop_idx = siblings.index(loop)
        seeded = False
        for stmt in reversed(siblings[:loop_idx]):
            if (init_match := re.fullmatch(f'{var_name}(?:\\s*:\\s*[^=]+)?\\s*=\\s*(.+)', ast.unparse(stmt), flags=re.DOTALL)) is not None:
                seeded = bool(re.match('^(?:[A-Za-z_]\\w*\\.)*import_module\\(', init_match.group(1).strip()))
                break
        if not seeded:
            return False
        for nxt in siblings[loop_idx + 1:]:
            nxt_src = ast.unparse(nxt)
            lines = nxt_src.splitlines()
            if lines and lines[0].strip() == f'if not isinstance({var_name}, type):' and not any(l.startswith('else:') for l in lines[1:]) and any(l.strip().startswith('raise') for l in lines[1:]):
                return True
            if re.search(f'\\b{var_name}\\b', nxt_src):
                return False
        return False
    def reaches(self, method: AnsweredMethod) -> bool:
        if (src := ast.unparse(method.method).lstrip()).startswith(('def ', 'async def ', '@')):
            return False
        if (ann_match := re.match(f'^{re.escape(method.name)}\\s*:\\s*([^=\\n]+)(?:=\\s*(.+))?$', src, flags=re.DOTALL)) is not None:
            text = ann_match.group(1).strip()
            return not ('(' not in text and ')' not in text and bool(tokens := [t.rsplit('.', 1)[-1] for t in re.findall('[A-Za-z_][A-Za-z0-9_.]*', text)]) and all(t in self._ALLOWED_ANNOTATION_TOKENS for t in tokens) and any(t in self._NON_TYPE_ANNOTATION_NAMES for t in tokens))
        if (assign_match := re.match(f'^{re.escape(method.name)}\\s*=\\s*(.+)$', src, flags=re.DOTALL)) is not None:
            try:
                ast.literal_eval(assign_match.group(1).strip())
                return False
            except (ValueError, SyntaxError):
                return True
        return True


class _OpenNames(_LookupNames):
    def spells(self, method): return False
    def or_attribute(self, names): return _AttributeName(names[0].attr) if len(names) == 1 and isinstance(names[0], ast.Attribute) else self
    def judged_without_receiver(self, site): return None
    def reaches(self, method): return True
@dataclass(frozen=True)
class _ClosedNames(_LookupNames):
    names: frozenset[str]
    def reaches(self, method): return method.name in self.names
@dataclass(frozen=True)
class _FieldNames(_LookupNames):
    source: tuple[str, str]
    def reaches(self, method): return method.attribute_may_spell(self.source[1]) if (given := method._field_literal_names(self.source)) is None else method.name in given
    def spells(self, method): return (given := method._field_literal_names(self.source)) is not None and method.name in given
@dataclass(frozen=True)
class _PassedName(_LookupNames):
    file_path: str
    expression: ast.expr
    def reaches(self, method): return (given := self._given(method)) is None or method.name in given
    def spells(self, method): return (given := self._given(method)) is not None and method.name in given
    def _given(self, method): return method.snapshot.derived((_PassedName, self.file_path, self.expression.lineno, self.expression.col_offset), lambda: passed_parameter_literals(method.snapshot, method.snapshot.parsed_module_for_source_path(self.file_path), self.expression))
@dataclass(frozen=True)
class _AttributeName(_LookupNames):
    attribute: str
    def spells(self, method): return False
    def reaches(self, method): return method.attribute_may_spell(self.attribute)
def __constantname_reaches(self, method): return any(((val := bound_constant_string(method.snapshot, self._state[0], e)) is None or val == method.name for e in self._state[1]))
def _ConstantName(file_path: str, expressions: tuple[ast.expr, ...]) -> _LookupNames: return _LookupNames(_state=(file_path, expressions), _fn_reaches=__constantname_reaches, _fn_spells=lambda self, method: any((bound_constant_string(method.snapshot, self._state[0], e) == method.name for e in self._state[1])))
class _DeclaredFieldName(_LookupNames):
    def reaches(self, method): return method.is_dataclass_field
class _EnumeratedFieldName(_DeclaredFieldName):
    def collect_receiver(self, method, receiver, receivers, unbounded): return method.collect_enumerated_lookup(receiver, unbounded) if self.reaches(method) else None
    def collect_followed_enumeration(self, method: AnsweredMethod, where: str, followed: list[str]) -> None:
        if self.reaches(method): followed.append(where)
class _ParsedStringName(_LookupNames):
    def reaches(self, method): return bool(method.spelled_in_strings)


def _function_returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Return]:
    found: list[ast.Return] = []
    pending: list[ast.AST] = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return):
            found.append(node)
        if not isinstance(node, _NESTED_SCOPES):
            pending.extend(ast.iter_child_nodes(node))
    return found


def _module_non_docstring_strings_fact_derive(module: ParsedModule) -> tuple[tuple[int, str], ...]:
    index = module.fact(ModuleNodeIndex)
    items = tuple((c.lineno, s) for c in index.string_constants if (s := CompactValueExpression.project(c).constant_string) and not _is_docstring(c, index.parents))
    return (items)


@dataclass(frozen=True, slots=True)
class _SnapshotDynamicLookupEntry:
    file_path: str
    fact: _DynamicAttributeLookupFact
    closed_receivers_by_name: Mapping[str, tuple[TypedReceiver, ...]]
    other_receivers: tuple[tuple[TypedReceiver, _LookupNames], ...]


def _snapshot_dynamic_lookup_index(snapshot: CodemodSourceSnapshot) -> tuple[_SnapshotDynamicLookupEntry, ...]:
    def _build() -> tuple[_SnapshotDynamicLookupEntry, ...]:
        entries: list[_SnapshotDynamicLookupEntry] = []
        for parsed in snapshot.parsed_modules:
            sites = parsed.fact(_DynamicAttributeLookupFact)
            if not (sites.unconditional_wheres or sites.namespaces or sites.receivers or sites.field_lookups):
                continue
            closed_by_name: dict[str, list[TypedReceiver]] = {}
            other: list[tuple[TypedReceiver, _LookupNames]] = []
            for recv, names in sites.receivers:
                if isinstance(names, _ClosedNames):
                    for nm in names.names:
                        closed_by_name.setdefault(nm, []).append(recv)
                else:
                    other.append((recv, names))
            entries.append(_SnapshotDynamicLookupEntry(
                file_path=parsed.file_path,
                fact=sites,
                closed_receivers_by_name={k: tuple(v) for k, v in closed_by_name.items()},
                other_receivers=tuple(other),
            ))
        return (tuple(entries))
    return snapshot.retained_operation_derivation(('answered_method_dynamic_lookup_index',), _build)


@dataclass(frozen=True, slots=True)
class _SnapshotAttributeSpellFacts:
    unbounded: bool
    literal_names: frozenset[str]
    joined_patterns: tuple[re.Pattern[str], ...]
    unvalued_field_sources: tuple[tuple[str, str], ...]
    dynamic_setattr_unbounded: bool
    dynamic_setattr_literals: frozenset[str]
    dynamic_setattr_patterns: tuple[re.Pattern[str], ...]


def _record_value_spell_expr(value: ast.expr, literals: set[str], patterns: list[re.Pattern[str]]) -> bool:
    if (lits := CompactValueExpression.project(value).constant_strings):
        literals.update(lits)
        return False
    if not isinstance(value, ast.JoinedStr):
        return True
    pattern = ''.join('.*' if isinstance(p, ast.FormattedValue) else ''.join(map(re.escape, CompactValueExpression.project(p).constant_strings)) for p in value.values)
    patterns.append(re.compile(pattern, re.DOTALL))
    return False


def _snapshot_attribute_spell_facts(snapshot: CodemodSourceSnapshot, attribute: str) -> _SnapshotAttributeSpellFacts:
    def _build() -> _SnapshotAttributeSpellFacts:
        unbounded = False
        literals: set[str] = set()
        patterns: list[re.Pattern[str]] = []
        unvalued: list[tuple[str, str]] = []
        dyn_unbounded = False
        dyn_literals: set[str] = set()
        dyn_patterns: list[re.Pattern[str]] = []
        for parsed in snapshot.parsed_modules:
            if attribute not in parsed.source and 'setattr' not in parsed.source:
                continue
            syntax = parsed.syntax_index
            if attribute in parsed.source:
                for _idx, cls_node in syntax.indexed_nodes_of_type(ast.ClassDef):
                    for stmt in cls_node.body:
                        if (assign := AssignmentStatement.decoded(stmt)) is not None and assign.single_name == attribute:
                            if assign.values:
                                for v in assign.values:
                                    if _record_value_spell_expr(v, literals, patterns):
                                        unbounded = True
                            else:
                                unvalued.append((f'{parsed.module_name}.{cls_node.name}', attribute))
                parents = parsed.fact(ModuleNodeIndex).parents
                for fn in (*(f for _i, f in syntax.indexed_nodes_of_type(ast.FunctionDef)), *(f for _i, f in syntax.indexed_nodes_of_type(ast.AsyncFunctionDef))):
                    if fn.name == attribute and isinstance(parents.get(fn), ast.ClassDef):
                        for ret in _function_returns(fn):
                            for val in ast.iter_child_nodes(ret):
                                if _record_value_spell_expr(cast(ast.expr, val), literals, patterns):
                                    unbounded = True
                for assign_node in (*(n for _i, n in syntax.indexed_nodes_of_type(ast.Assign)), *(n for _i, n in syntax.indexed_nodes_of_type(ast.AnnAssign)), *(n for _i, n in syntax.indexed_nodes_of_type(ast.AugAssign))):
                    if (assign := AssignmentStatement.decoded(assign_node)) is not None and any(isinstance(t, ast.Attribute) and t.attr == attribute for t in assign.targets):
                        for v in assign.values:
                            if _record_value_spell_expr(v, literals, patterns):
                                unbounded = True
            if 'setattr' in parsed.source:
                for _idx, call_node in syntax.indexed_nodes_of_type(ast.Call):
                    call = ExpressionReference.decoded(call_node)
                    if call.callee.attribute_chain == ('setattr',) and len(call.arguments) == 3:
                        names = CompactValueExpression.project(call.arguments[1]).constant_strings
                        if names:
                            if attribute in names and _record_value_spell_expr(call.arguments[2], literals, patterns):
                                unbounded = True
                        elif _record_value_spell_expr(call.arguments[2], dyn_literals, dyn_patterns):
                            dyn_unbounded = True
        return _SnapshotAttributeSpellFacts(
            unbounded=unbounded,
            literal_names=frozenset(literals),
            joined_patterns=tuple(patterns),
            unvalued_field_sources=tuple(unvalued),
            dynamic_setattr_unbounded=dyn_unbounded,
            dynamic_setattr_literals=frozenset(dyn_literals),
            dynamic_setattr_patterns=tuple(dyn_patterns),
        )
    return snapshot.retained_operation_derivation(('answered_method_attribute_spell_facts', attribute), _build)


def _attribute_may_spell(method: AnsweredMethod, attribute: str) -> bool:
    facts = _snapshot_attribute_spell_facts(method.snapshot, attribute)
    if facts.unbounded or method.name in facts.literal_names:
        return True
    if any(p.fullmatch(method.name) is not None for p in facts.joined_patterns):
        return True
    for src in facts.unvalued_field_sources:
        if (given := method._field_literal_names(src)) is None or method.name in given:
            return True
    if (facts.dynamic_setattr_unbounded or method.name in facts.dynamic_setattr_literals or any(p.fullmatch(method.name) is not None for p in facts.dynamic_setattr_patterns)) and bool(method.string_spelling(attribute)):
        return True
    return False


def _param_slot_of(function: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> tuple[str, int | None] | None:
    for idx, arg in enumerate((*function.args.posonlyargs, *function.args.args)):
        if arg.arg == name:
            return (name, idx)
    return (name, None) if any(arg.arg == name for arg in function.args.kwonlyargs) else None


def passed_parameter_literals(snapshot: CodemodSourceSnapshot, parsed: ParsedModule, value: ast.expr, hop: int=0) -> tuple[str, ...] | None:
    name = ExpressionReference.decoded(value).identifier
    index = parsed.fact(ModuleNodeIndex)
    function = index.scope_of(value)
    if name is None or not isinstance(function, _FUNC_NODES) or hop > HOPS or (slot := _param_slot_of(function, name)) is None or name in _rebound_names(function) or (callers := _callers(snapshot, parsed, index, function)) is None:
        return None
    collected: list[str] = []
    for given in (_default(function, name), *(_passed_parameter_given(snapshot, mod, call, slot, bound, hop) for mod, call, bound in callers)):
        if given is None:
            return None
        collected.extend(given)
    return tuple(collected)


def _callers(snapshot: CodemodSourceSnapshot, parsed: ParsedModule, index: ModuleNodeIndex, function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[tuple[ParsedModule, ast.Call, int], ...] | None:
    owner = index.scope_of(function)
    if isinstance(owner, ast.ClassDef):
        bound = 0 if any(ExpressionReference.decoded(dec).attribute_chain == ('staticmethod',) for dec in function.decorator_list) else 1
        return None if (calls := _method_calls(snapshot, parsed, owner, function)) is None else tuple((m, c, bound) for m, c in calls)
    if owner is not None:
        return None
    qualified = f'{parsed.module_name}.{function.name}'
    proof = snapshot.module_binding_proof
    return tuple((mod, call, 0) for mod in snapshot.parsed_modules if function.name in mod.source for _i, call in mod.syntax_index.indexed_nodes_of_type(ast.Call) if (w := proof.reference_or_builtin_witness_at(mod, ExpressionReference.decoded(call.func).referenced, line=call.lineno)) is not None and w.qualified_name == qualified)


def _passed_parameter_given(snapshot: CodemodSourceSnapshot, module: ParsedModule, call: ast.Call, slot: tuple[str, int | None], bound: int, hop: int) -> tuple[str, ...] | None:
    if any(isinstance(a, ast.Starred) for a in call.args) or CallKeywords.of(call.keywords).splats:
        return None
    slot_name, pos_idx = slot
    kw_vals = tuple(v for k, v in CallKeywords.of(call.keywords).by_name.items() if k == slot_name)
    passed_vals = kw_vals or (tuple(call.args[start:start + 1]) if pos_idx is not None and (start := pos_idx - bound) >= 0 else ())
    collected: list[str] = []
    for passed in passed_vals:
        if (given := (CompactValueExpression.project(passed).constant_strings or passed_parameter_literals(snapshot, module, passed, hop + 1))) is None:
            return None
        collected.extend(given)
    return tuple(collected)


def _default(function: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> tuple[str, ...] | None:
    args = function.args
    positional = (*args.posonlyargs, *args.args)
    defaults = [d for a, d in (*zip(positional[len(positional) - len(args.defaults):], args.defaults), *zip(args.kwonlyargs, args.kw_defaults)) if a.arg == name and d is not None]
    literals = tuple(lit for d in defaults for lit in CompactValueExpression.project(d).constant_strings)
    return None if len(literals) != len(defaults) else literals


def _method_calls(snapshot: CodemodSourceSnapshot, parsed: ParsedModule, owner_class: ast.ClassDef, function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[tuple[ParsedModule, ast.Call], ...] | None:
    qualnames = [idx.qualname for idx in snapshot.compact_class_index.classes_by_symbol.values() if idx.file_path == parsed.file_path and idx.line == owner_class.lineno]
    if len(qualnames) != 1:
        return None
    target = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(parsed.file_path, qualnames[0]))
    try:
        uses = AnsweredMethod(snapshot, target, function).answering_calls()
    except ValueError:
        return None
    return tuple((snapshot.parsed_module_for_source_path(u.file_path), u.call) for u in uses if isinstance(u, MethodCall))


def _rebound_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    scope = ScopeBindingCollector()
    for stmt in function.body:
        scope.visit(stmt)
    return frozenset(scope.bound_names)


@dataclass(frozen=True)
class FieldWalk:
    lookups: tuple[ast.AST, ...]
    escapes: tuple[ast.AST, ...]
    FIELD_CALLS: ClassVar[frozenset[tuple[str, ...]]] = frozenset({('fields',), ('dataclasses', 'fields')})
    @property
    def closed(self) -> bool:
        return not self.escapes
    @classmethod
    def of(cls, call: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> FieldWalk | None:
        reference = ExpressionReference.decoded(call)
        loop = LoopIteration.decoded(parents.get(call))
        match reference.arguments:
            case [enumerated] if reference.callee.attribute_chain in cls.FIELD_CALLS and not reference.keywords.entries:
                inner_ref = ExpressionReference.decoded(enumerated)
                receiver = inner_ref.arguments[0] if len(inner_ref.arguments) == 1 and inner_ref.callee.attribute_chain == ('type',) and not inner_ref.keywords.entries else enumerated
            case _:
                return None
        if loop is None or loop.iterable is not call or (bound := ExpressionReference.decoded(loop.target).identifier) is None:
            return None
        recv_dump = ast.dump(receiver)
        uses = [n for root in loop.region(parents) for n in ast.walk(root) if n is not loop.target and ExpressionReference.decoded(n).identifier == bound and not ((attr := parents.get(n)) is not None and (ch := ExpressionReference.decoded(attr).attribute_chain) is not None and len(ch) == 2 and ch[1] != 'name')]
        found = [(u, cls._own_lookup(u, bound, recv_dump, parents)) for u in uses]
        return None if not (lookups := tuple(lk for _u, lk in found if lk is not None)) else cls(lookups, tuple(u for u, lk in found if lk is None))
    @staticmethod
    def _own_lookup(use: ast.AST, bound: str, receiver: str, parents: Mapping[ast.AST, ast.AST]) -> ast.AST | None:
        if (attribute := parents.get(use)) is None or ExpressionReference.decoded(attribute).attribute_chain != (bound, 'name'):
            return None
        lookup = parents.get(attribute)
        match (call := ExpressionReference.decoded(lookup)).arguments:
            case [owner, name, *_] if name is attribute and ast.dump(owner) == receiver and module_lookup_callee(call.callee.referenced) in OBJECT_LOOKUPS:
                return lookup
        return None


def _namespace_site_of(module: ParsedModule, node: ast.AST, node_index: ModuleNodeIndex) -> tuple[TypedReceiver, _LookupNames] | None:
    if (found := _namespace_lookup(node)) is None:
        return None
    owner, key = found
    return (TypedReceiver(module, owner, node, f'{module.file_path}:{cast(ast.expr, node).lineno}', None), _LookupNames.of(module, (key,), node_index))


@dataclass(frozen=True)
class _DynamicAttributeLookupFact(ParsedModuleFact):
    unconditional_wheres: tuple[str, ...]
    namespaces: tuple[tuple[TypedReceiver, _LookupNames], ...]
    receivers: tuple[tuple[TypedReceiver, _LookupNames], ...]
    field_lookups: tuple[tuple[TypedReceiver, _LookupNames], ...] = ()
    @classmethod
    def derive(cls, module: ParsedModule) -> _DynamicAttributeLookupFact:
        if not any(tok in module.source for tok in (*LOOKUPS, '__dict__', 'vars')):
            return cls((), (), (), ())
        syntax_index = module.syntax_index
        node_index = module.fact(ModuleNodeIndex)
        namespaces = [site for _i, sub in syntax_index.indexed_nodes_of_type(ast.Subscript) if (site := _namespace_site_of(module, sub, node_index)) is not None]
        receivers: list[tuple[TypedReceiver, _LookupNames]] = []
        field_lookups: list[tuple[TypedReceiver, _LookupNames]] = []
        alias_targets: dict[str, set[str]] = {'builtins': {'builtins'}, 'operator': {'operator'}}
        for stmt in module.module.body:
            if isinstance(stmt, ast.Import):
                proj = ImportBoundNameProjection(stmt)
                for alias in stmt.names:
                    if (target := alias_targets.get(alias.name)) is not None:
                        target.add(proj.alias_bound_name(alias))
        b_aliases, op_aliases = frozenset(alias_targets['builtins']), frozenset(alias_targets['operator'])
        walks = [w for cand in node_index.calls if (w := FieldWalk.of(cand, node_index.parents)) is not None]
        field_walk_lookups = frozenset(lk for w in walks if w.closed for lk in w.lookups)
        enumerating_lookups = frozenset(lk for w in walks if not w.closed for lk in w.lookups)
        for _i, call in syntax_index.indexed_nodes_of_type(ast.Call):
            if (site := _namespace_site_of(module, call, node_index)) is not None:
                namespaces.append(site)
                continue
            if (callee_name := module_lookup_callee(call.func, builtins_aliases=b_aliases, operator_aliases=op_aliases)) is None or not (names := name_arguments_for_callee(call, callee_name)) or all(isinstance(n, ast.Constant) for n in names) or call in field_walk_lookups:
                continue
            where = f'{module.file_path}:{call.lineno}'
            lookup_names = _EnumeratedFieldName() if call in enumerating_lookups else _ClassQualnameWalk() if callee_name == 'getattr' and _ClassQualnameWalk.matches_call(call, node_index.parents) else _LookupNames.of(module, names, node_index)
            if callee_name in NAME_LOOKUPS:
                if isinstance((parent := node_index.parents.get(call)), ast.Call) and parent.func is call and len(parent.args) == 1 and not isinstance(parent.args[0], ast.Starred) and not parent.keywords:
                    receivers.append((TypedReceiver(module, parent.args[0], parent, where, None), lookup_names))
                elif (judged := lookup_names.judged_without_receiver((TypedReceiver(module, call, call, where, None), lookup_names))) is not None:
                    field_lookups.append(judged)
                else:
                    return cls((where,), (), ())
            else:
                receivers.extend((TypedReceiver(module, r, call, where, None), lookup_names) for r in _literal_loop_values(call.args[0], node_index.parents) or (call.args[0],))
        return cls((), tuple(namespaces), tuple(receivers), tuple(field_lookups))


def bound_constant_string(snapshot: CodemodSourceSnapshot, file_path: str, expression: ast.expr) -> str | None:
    parsed = snapshot.parsed_module_for_source_path(file_path)
    if (chain := ExpressionReference.decoded(expression).attribute_chain) is None:
        return None
    if (witness := snapshot.module_binding_proof.reference_or_builtin_witness_at(parsed, ast.copy_location(ast.Name(id=chain[0], ctx=ast.Load()), expression), line=expression.lineno)) is None:
        return _bound_string(parsed.module.body, chain[0]) if len(chain) == 1 else None
    if len(chain) == 1:
        module_name, _, constant = witness.qualified_name.rpartition('.')
        return None if (owner := next((m for m in snapshot.parsed_modules if m.module_name == module_name), None)) is None else _bound_string(owner.module.body, constant)
    return None if (decl := snapshot.compact_class_index.classes_by_symbol.get(witness.qualified_name)) is None else _bound_string(ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(decl.file_path, decl.qualname)).node.body, chain[1])


def _bound_string(body: Sequence[ast.stmt], name: str) -> str | None:
    bindings = [a for stmt in body if (a := AssignmentStatement.decoded(stmt)) is not None and a.single_name == name]
    strings = tuple(s for b in bindings for v in b.values for s in CompactValueExpression.project(v).constant_strings)
    return strings[0] if len(bindings) == 1 and len(strings) == 1 else None


def _is_docstring(constant: ast.Constant, parents: Mapping[ast.AST, ast.AST]) -> bool:
    stmt = parents.get(constant)
    return (owner := next(ast_within((parents.get(stmt) if stmt is not None else None,), StatementBlock), None)) is not None and bool(owner.body) and owner.body[0] is stmt


def _first_parameter(scope: ast.AST | None) -> str | None:
    if not isinstance(scope, _FUNC_NODES):
        return None
    pos = (*scope.args.posonlyargs, *scope.args.args)
    return pos[0].arg if pos else None


def _compute_field_literal_names(snapshot: CodemodSourceSnapshot, class_symbol: str, field_name: str) -> frozenset[str] | None:
    family_index = snapshot.compact_class_index
    compact = family_index.classes_by_symbol
    if (indexed := compact.get(class_symbol)) is None or (own_fields := indexed.own_dataclass_field_names) is None or field_name not in own_fields:
        return None
    if any((anc := compact.get(a)) is not None and anc.own_dataclass_field_names for a in family_index.ancestor_symbols(class_symbol)):
        return None
    position = sum(1 for d in indexed.dataclass_declaration.fields[:[f.name for f in indexed.dataclass_declaration.fields].index(field_name)] if d.binds_by_position(class_symbol))
    family = frozenset((class_symbol, *family_index.descendant_symbols(class_symbol)))
    if (default := ClassFieldDefaults(snapshot, indexed.file_path, indexed.qualname).by_field.get(field_name)) is None:
        collected: set[str] = set()
    elif (literal := CompactValueExpression.project(default).constant_string) is None:
        return None
    else:
        collected = {literal}
    proof = snapshot.module_binding_proof
    family_short_names = frozenset(s.rsplit('.', 1)[-1] for s in family)
    declaring_paths = frozenset(compact[s].file_path for s in family if s in compact)
    lineage = family | {anc for sym in family for anc in family_index.ancestor_symbols(sym)}
    for parsed in snapshot.parsed_modules:
        source, has_star = parsed.source, parsed.has_star_import
        may_construct = has_star or parsed.file_path in declaring_paths or any(s in source for s in family_short_names)
        if not may_construct and not (has_star or (field_name in source and 'replace' in source)):
            continue
        candidate_callees: frozenset[str] = frozenset()
        if may_construct and not has_star:
            cands = set(family_short_names)
            for _lvl, _rm, pairs in parsed.fact(_ModuleSymbolAccessFact).from_imports:
                cands.update(b for o, b in pairs if o in family_short_names)
            for stmt in parsed.module.body:
                if (assign := AssignmentStatement.decoded(stmt)) is not None and any(ExpressionReference.decoded(v).terminal_name in cands for v in assign.values):
                    cands.update(ch[0] for t in assign.targets if len((ch := ExpressionReference.decoded(t).attribute_chain or ())) == 1)
            candidate_callees = frozenset(cands)
        for _idx, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call):
            keywords = CallKeywords.of(call.keywords)
            named = keywords.by_name.get(field_name)
            if not has_star and named is None and ExpressionReference.decoded(call.func).terminal_name not in candidate_callees:
                continue
            if (witness := proof.reference_or_builtin_witness_at(parsed, ExpressionReference.decoded(call.func).referenced, line=call.lineno)) is None or witness.qualified_name not in family:
                if named is not None:
                    func = ExpressionReference.decoded(call.func)
                    if func.attribute_chain in _REPLACE_FUNCTIONS:
                        if not call.args:
                            return None
                        span = ReceiverSpan.of(parsed.file_path, call.args[0])
                        inferred_cls = snapshot.type_checker.receiver_types((span,))[span].inferred_instance_classes()
                        if not inferred_cls or any(s in lineage or s == 'builtins.object' for s in inferred_cls):
                            return None
                    elif func.terminal_name == 'replace' and any('replace' in compact[s].member_binding_names for s in family if s in compact):
                        return None
                continue
            values = (named,) if named is not None else tuple(call.args[position:position + 1])
            if any(isinstance(a, ast.Starred) for a in call.args[:position + 1]) or (not values and keywords.splats):
                return None
            for val in values:
                if (given := ((lit,) if (lit := CompactValueExpression.project(val).constant_string) is not None else passed_parameter_literals(snapshot, parsed, val))) is None:
                    return None
                collected.update(given)
    return frozenset(collected)


def _module_single_bound_names_fact_derive(module: ParsedModule) -> frozenset[str]:
    collector = ScopeBindingCollector()
    for stmt in module.module.body:
        collector.visit(stmt)
    globals_written = frozenset(n for node in ast.walk(module.module) if isinstance(node, ast.Global) for n in node.names)
    return (frozenset(n for n, bs in collector.binding_nodes.items() if len(bs) == 1 and n not in globals_written))


def _module_mutated_attributes_fact_derive(module) -> frozenset[str]:
    return (frozenset((n.attr for n in ast.walk(module.module) if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del)))))


@dataclass(frozen=True)
class ReceiverBinding:
    symbol: str
    describes: ClassVar[str] = 'on an instance'
    def verify_soundness(self, method: AnsweredMethod, receiver: TypedReceiver, refused: list[ValueError]) -> None:
        method._verify_receiver_soundness(receiver, refused)
    def namespace_owners(self, receiver: TypedReceiver) -> tuple[TypedReceiver, ...]:
        return ()
    def names(self, symbol: str) -> bool:
        return False
    def require_instance_member(self, where: str) -> None:
        """An instance receiver can reach a constructor-owned member."""


@dataclass(frozen=True)
class ClassBinding(ReceiverBinding):
    def namespace_owners(self, receiver: TypedReceiver) -> tuple[TypedReceiver, ...]:
        return (receiver,)
    def require_instance_member(self, where: str) -> None:
        raise NeedsInput(f'{where} accesses a constructor-owned instance member on a class; its class namespace behavior needs proof', NeededInput.PROOF)
    def reaches_family(self) -> bool:
        return True
    def record_if_reaching(self, reached: list[tuple[TypedReceiver, ReceiverBinding]], receiver: TypedReceiver) -> None:
        reached.append((receiver, self))


@dataclass(frozen=True)
class OutsideScan(ClassBinding):
    def reaches_family(self): return False

    def record_if_reaching(self, reached, receiver): return None
@dataclass(frozen=True)
class OtherClass(ClassBinding):
    def reaches_family(self): return False

    def record_if_reaching(self, reached, receiver): return None
@dataclass(frozen=True)
class OtherModule(ClassBinding):
    def reaches_family(self): return False

    def record_if_reaching(self, reached, receiver): return None


@dataclass(frozen=True)
class NamedClass(ClassBinding):
    describes: ClassVar[str] = 'on a class named outright'
    def verify_soundness(self, method: AnsweredMethod, receiver: TypedReceiver, refused: list[ValueError]) -> None:
        """A literal named class binding resolves to exactly that class object."""
    def names(self, symbol: str) -> bool:
        return self.symbol == symbol


def _class_body_bound_names(snapshot: CodemodSourceSnapshot, symbol: str) -> frozenset[str]:
    decl = snapshot.compact_class_index.classes_by_symbol[symbol]
    scope: ast.Module | ast.ClassDef = snapshot.module_nodes_by_file_path[decl.file_path]
    for part in decl.qualname.split('.'):
        found = next((s for s in scope.body if isinstance(s, ast.ClassDef) and s.name == part), None)
        if found is None:
            return frozenset()
        scope = found
    return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(scope.body)


@dataclass(frozen=True)
class NameBinding:
    def class_binding(self, moved, file_path, scope, resolving):
        if self._fn_class_binding is not None: return self._fn_class_binding(self, moved, file_path, scope, resolving)
        return None
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_class_binding: object = None


def _importedname_class_binding(self, moved: AnsweredMethod, file_path: str, scope: ast.AST, resolving: frozenset[tuple[str, str, tuple[ast.AST, ...]]]) -> ClassBinding | None:
    graph = moved.snapshot.module_import_graph
    if (source_file := graph.source_file_for_path(file_path)) is None:
        return None
    module = source_file.module_path_identity.resolve_import_from_module(imported_module=self._state[0].module, level=self._state[0].level)
    if module is None or (provider := graph.unique_source_file_for_module_name(module)) is None:
        return OutsideScan(str(module))
    declared = moved.named_class(provider.file_path, self._state[1].name, (moved.snapshot.module_nodes_by_file_path[provider.file_path],), resolving)
    submodule = f'{module}.{self._state[1].name}'
    return OtherModule(submodule) if declared is None and graph.unique_source_file_for_module_name(submodule) is not None else declared
def ImportedName(statement: ast.ImportFrom, alias: ast.alias) -> NameBinding: return NameBinding(_state=(statement, alias), _fn_class_binding=_importedname_class_binding)
def _importedmodule_class_binding(self, moved, file_path, scope, resolving): return OtherModule(self._state[0].name)
def ImportedModule(alias: ast.alias) -> NameBinding: return NameBinding(_state=(alias,), _fn_class_binding=_importedmodule_class_binding)
@dataclass(frozen=True)
class DeclaredClass(NameBinding):
    node: ast.ClassDef
    def class_binding(self, moved, file_path, scope, resolving): return moved.declared_class(file_path, self.node.name) if isinstance(scope, ast.Module) else None
@dataclass(frozen=True)
class AliasBinding(NameBinding):
    value: ast.Name
    def class_binding(self, moved, file_path, scope, resolving): return moved.named_class(file_path, self.value.id, (scope,), resolving)


def _scope_nodes(scope: ast.AST) -> list[ast.AST]:
    found: list[ast.AST] = []
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        found.append(node)
        if not isinstance(node, _NESTED_SCOPES):
            pending.extend(ast.iter_child_nodes(node))
    return found


def _scope_bindings_map(scope: ast.AST) -> dict[str, NameBinding]:
    all_nodes = _scope_nodes(scope)
    assigned_values: dict[int, ast.Name] = {}
    for node in all_nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.value, ast.Name):
            assigned_values.setdefault(id(node.targets[0]), node.value)
    bindings: dict[str, NameBinding] = {}
    for node in all_nodes:
        match node:
            case ast.ImportFrom():
                proj = ImportBoundNameProjection(node)
                for alias in node.names:
                    if (bn := proj.alias_bound_name(alias)) is not None:
                        bindings[bn] = ImportedName(node, alias)
            case ast.Import():
                proj = ImportBoundNameProjection(node)
                for alias in node.names:
                    if (bn := proj.alias_bound_name(alias)) is not None:
                        bindings[bn] = ImportedModule(alias)
            case ast.ClassDef(name=cls_name):
                bindings[cls_name] = DeclaredClass(node)
            case ast.FunctionDef(name=fn_name) | ast.AsyncFunctionDef(name=fn_name):
                bindings[fn_name] = NameBinding()
            case ast.Name(id=var_name, ctx=ast.Store()):
                assigned = assigned_values.get(id(node))
                bindings[var_name] = NameBinding() if assigned is None or assigned.id == var_name else AliasBinding(assigned)
            case ast.arg(arg=arg_name):
                bindings[arg_name] = NameBinding()
    return bindings


def _enclosing_literal_loop(expression: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.For, tuple[ast.expr, ...]] | None:
    if not isinstance(expression, ast.Name):
        return None
    loop = parents.get(expression)
    while loop is not None and not isinstance(loop, ast.For):
        loop = parents.get(loop)
    if loop is None or not isinstance(loop.iter, (ast.Tuple, ast.List, ast.Set)):
        return None
    iter_elts = loop.iter.elts
    match loop.target:
        case ast.Name(id=name) if name == expression.id:
            return (loop, tuple(iter_elts))
        case ast.Tuple(elts=targets):
            if (pos := next((i for i, t in enumerate(targets) if isinstance(t, ast.Name) and t.id == expression.id), None)) is None:
                return None
            if not all(isinstance(e, (ast.Tuple, ast.List)) and len(e.elts) == len(targets) for e in iter_elts):
                return None
            return (loop, tuple(cast(ast.Tuple | ast.List, e).elts[pos] for e in iter_elts))
    return None


def _literal_loop_values(expression: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.expr, ...] | None:
    return None if (found := _enclosing_literal_loop(expression, parents)) is None else found[1]


def _name_origin_of(module: ParsedModule, node_index: ModuleNodeIndex, expression: ast.expr) -> _LookupNames | None:
    if _name_origin_field_name(node_index, expression, 0):
        return _DeclaredFieldName()
    if not _name_origin_raw_parameter(node_index, expression) and _name_origin_from_strings(node_index, expression, 0):
        return _ParsedStringName()
    if (constants := _name_origin_constants(node_index, expression, 0)) is not None:
        return _ConstantName(module.file_path, constants)
    return _PassedName(module.file_path, expression) if _name_origin_raw_parameter(node_index, expression) else None


def _name_origin_constants(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> tuple[ast.expr, ...] | None:
    if depth > 4 or (chain := ExpressionReference.decoded(expression).attribute_chain) is None or len(chain) > 2 or _name_origin_parameter_annotation(node_index, expression, chain[0]) is not None:
        return None
    if (values := _name_origin_bindings(node_index, expression, chain[0])) == ():
        return (expression,)
    if values is None or len(chain) != 1:
        return None
    found: list[ast.expr] = []
    for val in values:
        if (constants := _name_origin_constants(node_index, val, depth + 1)) is None:
            return None
        found.extend(constants)
    return tuple(found)


def _name_origin_decoded_mapping(node_index: ModuleNodeIndex, expression: ast.expr) -> bool:
    name = ExpressionReference.decoded(expression).identifier
    return (ann := (None if name is None else _name_origin_parameter_annotation(node_index, expression, name))) is not None and ann.partition('[')[0].rpartition('.')[2] in MAPPING_TYPES


def _name_origin_raw_parameter(node_index: ModuleNodeIndex, expression: ast.expr) -> bool:
    if (name := ExpressionReference.decoded(expression).identifier) is None:
        return False
    if _name_origin_parameter_annotation(node_index, expression, name) is not None:
        return True
    return bool((values := _name_origin_bindings(node_index, expression, name))) and any(_name_origin_raw_parameter(node_index, v) for v in values)


def _name_origin_bindings(node_index: ModuleNodeIndex, read: ast.expr, name: str) -> tuple[ast.expr, ...] | None:
    scope = node_index.scope_of(read)
    for _ in range(8):
        if scope is None:
            return ()
        values: list[ast.expr] = []
        valid = True
        for node in ast.walk(scope):
            if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)):
                continue
            target: ast.AST = node
            for _lvl in range(8):
                if not isinstance((p := node_index.parents.get(target)), (ast.Tuple, ast.List, ast.Starred)):
                    break
                target = p
            holder = node_index.parents.get(target)
            if (loop := LoopIteration.decoded(holder)) is not None and loop.target is target:
                values.append(loop.iterable)
            elif (assign := AssignmentStatement.decoded(holder)) is not None and assign.values:
                values.extend(assign.values)
            else:
                valid = False
                break
        found = tuple(values) if valid else None
        if found != () or isinstance(scope, _FUNC_NODES):
            return found
        scope = node_index.scope_of(scope)
    return None


def _name_origin_parameter_annotation(node_index: ModuleNodeIndex, read: ast.expr, name: str) -> str | None:
    fn = node_index.scope_of(read)
    if not isinstance(fn, _FUNC_NODES):
        return None
    return next((''.join(ast.unparse(c) for c in ast.iter_child_nodes(arg)) for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs) if arg.arg == name), None)


def _name_origin_from_strings(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    if depth > 8:
        return False
    if CompactValueExpression.project(expression).constant_strings or (ref := ExpressionReference.decoded(expression)).attribute_chain in STRING_SOURCES:
        return True
    if isinstance(expression, ast.JoinedStr):
        return all(_name_origin_from_strings(node_index, p.value, depth + 1) for p in expression.values if isinstance(p, ast.FormattedValue))
    if isinstance(expression, ast.Subscript):
        return _name_origin_decoded_mapping(node_index, expression.value) or _name_origin_from_strings(node_index, expression.value, depth + 1)
    if (callee := ref.callee).attribute_chain in STRING_SOURCES:
        return all(_name_origin_from_strings(node_index, a, depth + 1) for a in ref.arguments[:1])
    if callee.referenced is not expression:
        return isinstance(callee.referenced, ast.Attribute) and ((callee.referenced.attr == 'get' and _name_origin_decoded_mapping(node_index, callee.referenced.value)) or (callee.referenced.attr in STRING_METHODS and _name_origin_from_strings(node_index, callee.referenced.value, depth + 1)))
    if isinstance(expression, ast.Attribute):
        return expression.attr in {'attr', 'id'} and _name_origin_parsed_node(node_index, expression.value, depth + 1)
    if (name := ref.identifier) is None:
        return False
    if (ann := _name_origin_parameter_annotation(node_index, expression, name)) is not None:
        return ann in STRING_TYPES
    return bool((values := _name_origin_bindings(node_index, expression, name))) and all(_name_origin_from_strings(node_index, v, depth + 1) for v in values)


def _name_origin_parsed_node(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    if (name := ExpressionReference.decoded(expression).identifier) is None or not (values := _name_origin_bindings(node_index, expression, name)):
        return False
    return all((walk := ExpressionReference.decoded(v)).callee.attribute_chain == ('ast', 'walk') and len(walk.arguments) == 1 and (parse := ExpressionReference.decoded(walk.arguments[0])).callee.attribute_chain == ('ast', 'parse') and bool(parse.arguments) and _name_origin_from_strings(node_index, parse.arguments[0], depth + 1) for v in values)


def _name_origin_field_name(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    if depth > 4:
        return False
    if isinstance(expression, ast.Attribute):
        name = ExpressionReference.decoded(expression.value).identifier
        values = None if name is None or expression.attr != 'name' else _name_origin_bindings(node_index, expression.value, name)
        return bool(values) and all(ExpressionReference.decoded(v).callee.attribute_chain in FieldWalk.FIELD_CALLS for v in values)
    name = ExpressionReference.decoded(expression).identifier
    return bool((values := (None if name is None else _name_origin_bindings(node_index, expression, name)))) and all(_name_origin_field_names_collection(node_index, v, depth + 1) for v in values)


def _name_origin_field_names_collection(node_index: ModuleNodeIndex, expression: ast.expr, depth: int) -> bool:
    if (ref := ExpressionReference.decoded(expression)).callee.attribute_chain in COLLECTIONS:
        return len(ref.arguments) == 1 and _name_origin_field_names_collection(node_index, ref.arguments[0], depth)
    if (coll := next(ast_within((expression,), ElementComprehension), None)) is not None:
        return _name_origin_field_name(node_index, coll.elt, depth + 1)
    return bool((values := (None if (name := ref.identifier) is None else _name_origin_bindings(node_index, expression, name)))) and all(_name_origin_field_names_collection(node_index, v, depth + 1) for v in values)


def _closed_literal_attr_names(names: Sequence[ast.expr], parents: Mapping[ast.AST, ast.AST]) -> frozenset[str] | None:
    collected: set[str] = set()
    for expr in names:
        match expr:
            case ast.Constant(value=str() as value):
                collected.add(value)
            case ast.Name(id=target_name):
                if (found := _enclosing_literal_loop(expr, parents)) is None or not found[1] or target_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(found[0].body):
                    return None
                for item in found[1]:
                    if not (isinstance(item, ast.Constant) and isinstance(item.value, str)):
                        return None
                    collected.add(item.value)
            case _:
                return None
    return frozenset(collected)


def _rebound(expression: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> bool:
    if not isinstance(expression, ast.Name):
        return False
    fn = _enclosing_node(expression, parents, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
    if fn is None or expression.id not in {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}:
        return False
    return any(isinstance(n, ast.Name) and n.id == expression.id and isinstance(n.ctx, ast.Store) for n in _scope_nodes(fn))


def _name_scopes(node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
    scopes: list[ast.AST] = []
    current, direct = parents.get(node), True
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
    positional = (*arguments.posonlyargs, *arguments.args)
    found = [d for p, d in zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults) if p.arg == name]
    found.extend(kd for p, kd in zip(arguments.kwonlyargs, arguments.kw_defaults) if p.arg == name and kd is not None)
    return tuple(found)


def _is_in_annotated_metadata(parsed: ParsedModule, node: ast.AST, parents: Mapping[ast.AST, ast.AST], proof: RepositoryModuleBindingProof) -> bool:
    prev, current = node, parents.get(node)
    while current is not None:
        if isinstance(current, ast.Tuple) and len(current.elts) >= 2 and prev is not current.elts[0] and isinstance((outer := parents.get(current)), ast.Subscript) and outer.slice is current:
            if (w := proof.reference_or_builtin_witness_at(parsed, ExpressionReference.decoded(outer.value).referenced, line=outer.lineno)) is not None and w.qualified_name in _ANNOTATED_QUALIFIED:
                return True
        prev, current = current, parents.get(current)
    return False


def _is_unchecked_by_mypy(parsed: ParsedModule, node: ast.expr | ast.stmt, node_index: ModuleNodeIndex) -> bool:
    lines = parsed.source.splitlines()
    if 1 <= node.lineno <= len(lines) and _TYPE_IGNORE_RE.search(lines[node.lineno - 1]) is not None:
        return True
    if not isinstance((fn := node_index.scope_of(node)), _FUNC_NODES) or declared_annotations(fn):
        return False
    return not any(declared_annotations(arg) for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, *variadic_parameters(fn.args)))


def _class_field_default_values(snapshot: CodemodSourceSnapshot, file_path: str, qualname: str, field_name: str) -> tuple[ast.expr, ...]:
    values: list[ast.expr] = []
    for stmt in ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(file_path, qualname)).node.body:
        if (assign := AssignmentStatement.decoded(stmt)) is None or not assign.values or assign.single_name != field_name:
            continue
        decoded = ExpressionReference.decoded((assigned := assign.values[0]))
        if decoded.callee.attribute_chain in {('field',), ('dataclasses', 'field')}:
            kw = decoded.keywords.by_name
            values.extend(kw[k] for k in ('default', 'default_factory') if k in kw)
        else:
            values.append(assigned)
    return tuple(values)


def _constructor_field_slot(snapshot: CodemodSourceSnapshot, class_symbol: str, field_name: str) -> tuple[int | None, str] | None:
    if (mro := snapshot.compact_class_index.declared_mro_authority.resolve(class_symbol).mro_type) is None:
        return None
    for decl in mro.declarations:
        if decl.dataclass_declaration.fields:
            break
        if '__init__' in decl.direct_declared_member_names:
            body = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(decl.file_path, decl.qualname)).node.body
            if (init_fn := next((s for s in body if isinstance(s, _FUNC_NODES) and s.name == '__init__'), None)) is None:
                return None
            for idx, param in enumerate((*init_fn.args.posonlyargs, *init_fn.args.args)[1:]):
                if param.arg == field_name:
                    return (idx, field_name)
            return (None, field_name) if any(p.arg == field_name for p in init_fn.args.kwonlyargs) else None
    ordered: list[tuple[str, DataclassInitBinding]] = []
    positions: dict[str, int] = {}
    for decl in reversed(mro.declarations):
        for fdecl in decl.dataclass_declaration.fields:
            if fdecl.role.init_parameter is True:
                if fdecl.name in positions:
                    ordered[positions[fdecl.name]] = (fdecl.name, fdecl.binding)
                else:
                    positions[fdecl.name] = len(ordered)
                    ordered.append((fdecl.name, fdecl.binding))
    if field_name not in positions:
        return None
    pos = positions[field_name]
    return (sum(1 for _, fb in ordered[:pos] if fb is DataclassInitBinding.POSITIONAL), field_name) if ordered[pos][1] is DataclassInitBinding.POSITIONAL else (None, field_name)


def _enclosing_class(snapshot: CodemodSourceSnapshot, file_path: str, node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> str | None:
    names: list[str] = []
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, ast.ClassDef):
            names.append(cur.name)
        cur = parents.get(cur)
    return None if not names else snapshot.compact_class_index.symbol_for(file_path=file_path, qualname='.'.join(reversed(names)))


@dataclass(frozen=True)
class TypedReceiver:
    parsed: ParsedModule
    expression: ast.expr
    anchor: ast.AST
    where: str
    site: MethodReference | None
    def member_name(self, default): return default if self.site is None else self.site.attribute.attr
    def may_pass_keyword(self, name): return self.site is None or self.site.may_pass_keyword(name)
    def may_bind_signatures(self, signatures): return self.site is None or self.site.may_bind_signatures(signatures)


@dataclass(frozen=True)
class MethodReference:
    file_path: str
    attribute: ast.Attribute
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_may_pass_keyword: object = None
    _fn_require_parameter_invocation: object = None
    _fn_may_bind_signatures: object = None
    _fn_answer: object = None
    @staticmethod
    def at_attribute(file_path: str, attribute: ast.Attribute, parent: ast.AST | None) -> MethodReference:
        return CalledMethodReference(file_path, attribute, parent) if isinstance(parent, ast.Call) and parent.func is attribute else MethodReference(file_path, attribute)
    @property
    def where(self) -> str:
        return f'{self.file_path}:{self.attribute.lineno}'
    def may_pass_keyword(self, name: str) -> bool: return self._fn_may_pass_keyword(self, name) if self._fn_may_pass_keyword is not None else True
    def may_bind_signatures(self, signatures: tuple[CompactFunctionSignature, ...]) -> bool: return self._fn_may_bind_signatures(self, signatures) if self._fn_may_bind_signatures is not None else True
    def require_parameter_invocation(self, where: str) -> ast.Call:
        if self._fn_require_parameter_invocation is not None: return self._fn_require_parameter_invocation(self, where)
        raise NeedsInput(f'{where} needs original super invocation binding', NeededInput.PROOF)
    def answer(self, owner: AnsweredMethod, binding: ReceiverBinding) -> AnsweredUse:
        if self._fn_answer is not None: return self._fn_answer(self, owner, binding)
        raise ValueError(f'{self.where} uses {owner.name!r} other than by calling it')


def _calledmethodreference_may_pass_keyword(self, name: str) -> bool: return bool((kw := CallKeywords.of(self._state[0].keywords)).splats) or name in kw.names
def _calledmethodreference_may_bind_signatures(self, signatures: tuple[CompactFunctionSignature, ...]) -> bool:
    if not signatures:
        return True
    arguments = CompactCallArguments.from_call(self._state[0], lambda v: v)
    if any(a.is_unpacked for a in arguments.positional) or any(k.is_unpacked for k in arguments.keywords):
        return True
    return any(sig.without_leading_parameters(rc).bind(arguments.positional, arguments.keywords).is_exact for sig in signatures for rc in (0, 1))
def _calledmethodreference_answer(self, owner: AnsweredMethod, binding: ReceiverBinding) -> AnsweredUse:
    owner.admits(binding, self.where)
    return MethodCall(self.file_path, self.attribute, self._state[0])
def CalledMethodReference(file_path, attribute, call: ast.Call) -> MethodReference: return MethodReference(file_path=file_path, attribute=attribute, _state=(call,), _fn_may_pass_keyword=_calledmethodreference_may_pass_keyword, _fn_require_parameter_invocation=lambda self, where: self._state[0], _fn_may_bind_signatures=_calledmethodreference_may_bind_signatures, _fn_answer=_calledmethodreference_answer)
@dataclass(frozen=True)
class AnsweredUse:
    file_path: str
    attribute: ast.Attribute
    node = AliasProperty[ast.expr]('attribute')
    @property
    def where(self): return f'{self.file_path}:{self.node.lineno}'
@dataclass(frozen=True)
class MethodCall(AnsweredUse):
    call: ast.Call
    node = AliasProperty[ast.expr]('call')


@dataclass(frozen=True, kw_only=True)
class FamilySuperReads(AnsweredMethod):
    def bound_class(self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...]) -> ClassBinding | None:
        return ClassBinding(self.symbol) if ExpressionReference.decoded(receiver).callee.attribute_chain == ('super',) else super().bound_class(receiver, file_path, enclosing, scopes)
    _state: tuple[object, ...] = ()
    _fn_references: object = None
    def super_read(self, receiver: TypedReceiver) -> TypedReceiver:
        return receiver
    def references(self) -> list[TypedReceiver]: return self._fn_references(self) if self._fn_references is not None else super().references()


@dataclass(frozen=True)
class MroResolvedMember(FamilySuperReads):
    member_name: str
    name = AliasProperty[str]('member_name')
    def namespace_reads(self, sites: _DynamicAttributeLookupFact) -> tuple[tuple[TypedReceiver, _LookupNames], ...]:
        return ()
    def resolving_reads(self) -> tuple[str, ...]:
        try:
            reached = self.reaching(self.references())
        except ValueError as unproved:
            return (str(unproved),)
        return (reached[0][0].where,) if reached else self.lookups_reaching_family()
    def own_namespace_reads(self) -> tuple[str, ...]:
        found: list[str] = []
        for parsed in self.snapshot.parsed_modules:
            if self.member_name not in parsed.source:
                continue
            index = parsed.fact(ModuleNodeIndex)
            found.extend(f'{parsed.file_path}:{c.lineno}' for c in index.string_constants if c.value == self.member_name and not _is_docstring(c, index.parents))
            found.extend(recv.where for recv, names in parsed.fact(_DynamicAttributeLookupFact).namespaces if names.reaches(self))
        return tuple(dict.fromkeys(found))


@dataclass(frozen=True)
class AnsweredProperty(AnsweredMethod):
    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
        if not isinstance(site.attribute.ctx, ast.Load):
            raise ValueError(f'{site.where} assigns or deletes the property {self.name!r}')
        self.admits(binding, site.where)
        return AnsweredUse(site.file_path, site.attribute)


def _answeredfield_name(self) -> str:
    assert isinstance(self.method, ast.AnnAssign) and isinstance(self.method.target, ast.Name)
    return self.method.target.id
def _answeredfield_answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
    if isinstance(site.attribute.ctx, ast.Del):
        raise ValueError(f'{site.where} deletes the field {self.name!r}')
    self.admits(binding, site.where)
    return AnsweredUse(site.file_path, site.attribute)
def AnsweredField(*args, **kwargs) -> AnsweredMethod: return AnsweredMethod(*args, _fn_name=_answeredfield_name, _fn_answer=_answeredfield_answer, **kwargs)
def attribute_lookup_callee_name(func: ast.expr) -> str | None:
    match func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def module_lookup_callee(func: ast.expr, *, builtins_aliases: frozenset[str]=frozenset({'builtins'}), operator_aliases: frozenset[str]=frozenset({'operator'})) -> str | None:
    match func:
        case ast.Name(id=name) if name in LOOKUPS:
            return name
        case ast.Attribute(value=ast.Name(id=owner), attr=name) if (name in OBJECT_LOOKUPS and owner in builtins_aliases) or (name in NAME_LOOKUPS and owner in operator_aliases):
            return name
    return None


def name_arguments_for_callee(call: ast.Call, callee: str | None) -> list[ast.expr]:
    return call.args[1:2] if callee in OBJECT_LOOKUPS else call.args[:1] if callee == 'methodcaller' else list(call.args) if callee in NAME_LOOKUPS else []


def name_arguments(call: ast.Call) -> list[ast.expr]:
    return name_arguments_for_callee(call, module_lookup_callee(call.func))


def _namespace_lookup(node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
    def _owner_of(expr: ast.expr) -> ast.expr | None:
        match expr:
            case ast.Attribute(value=owner, attr='__dict__') | ast.Call(func=ast.Name(id='vars'), args=[owner]):
                return owner
        return None
    match node:
        case ast.Subscript(value=value, slice=key) | ast.Call(func=ast.Attribute(value=value, attr='get'), args=[key, *_]) if not isinstance(key, ast.Constant):
            return None if (owner := _owner_of(value)) is None else (owner, key)
    return None


def _call_argument_for_parameter(call: ast.Call, positional_index: int, param_name: str, default_expr: ast.expr | None) -> ast.expr | None:
    if any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords):
        return None
    for kw in call.keywords:
        if kw.arg == param_name:
            return kw.value
    return call.args[positional_index] if positional_index < len(call.args) else default_expr


def _module_local_dispatch_base(parsed: ParsedModule, owner_cls: ast.ClassDef) -> ast.ClassDef | None:
    top_classes = {s.name: s for s in parsed.module.body if isinstance(s, ast.ClassDef)}
    for base_expr in owner_cls.bases:
        if isinstance(base_expr, ast.Name) and (base_cls := top_classes.get(base_expr.id)) is not None and any((isinstance(i, ast.AnnAssign) and isinstance(i.target, ast.Name) and i.target.id == '__registry__') or (isinstance(i, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__registry__' for t in i.targets)) for i in base_cls.body):
            return base_cls
    return None


@dataclass(frozen=True)
class _ModuleMethodCallIndexFact(ParsedModuleFact):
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
                    if isinstance((p := parents.get(node)), ast.Call) and p.func is node:
                        calls_by_attr.setdefault(attr_name, []).append(p)
                    else:
                        non_call_attrs.add(attr_name)
                case ast.Constant(value=str() as const_name) if isinstance((p := parents.get(node)), ast.Call) and isinstance(p.func, ast.Name) and p.func.id in ('getattr', 'hasattr', 'setattr'):
                    non_call_attrs.add(const_name)
                case ast.Assign(targets=[ast.Name(id=var_name)], value=ast.Call(func=ast.Attribute(value=ast.Attribute(value=ast.Name(id=base_name), attr='__registry__'), attr='get'))):
                    dispatch_vars_by_base.setdefault(base_name, set()).add(var_name)
        return cls({k: tuple(v) for k, v in calls_by_attr.items()}, frozenset(non_call_attrs), {k: frozenset(v) for k, v in dispatch_vars_by_base.items()})


def _closed_method_calls_for_name(snapshot: CodemodSourceSnapshot, method_name: str) -> tuple[tuple[str, ast.Call], ...] | None:
    def _build() -> tuple[tuple[str, ast.Call], ...] | None:
        entries: list[tuple[str, ast.Call]] = []
        for mod in snapshot.parsed_modules:
            if method_name not in mod.source:
                continue
            if method_name in (fact := mod.fact(_ModuleMethodCallIndexFact)).non_call_attrs:
                return None
            entries.extend((mod.file_path, call) for call in fact.calls_by_attr.get(method_name, ()))
        return tuple(entries)
    return snapshot.retained_operation_derivation((_ModuleMethodCallIndexFact, 'closed_method_calls_for_name', method_name), _build)


def closed_parameter_call_argument_spans(snapshot: CodemodSourceSnapshot, parsed: ParsedModule, name_node: ast.Name) -> tuple[ReceiverSpan, ...] | None:
    node_index = parsed.fact(ModuleNodeIndex)
    parents = node_index.parents
    fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    cur: ast.AST | None = parents.get(name_node)
    while cur is not None:
        if isinstance(cur, _FUNC_NODES):
            fn = cur
            break
        if isinstance(cur, (ast.ClassDef, ast.Lambda)):
            return None
        cur = parents.get(cur)
    if fn is None or not node_index.bound_once(name_node):
        return None
    full_pos = (*fn.args.posonlyargs, *fn.args.args)
    if (raw_idx := next((i for i, a in enumerate(full_pos) if a.arg == name_node.id), None)) is None or full_pos[raw_idx].annotation is not None:
        return None
    first_default_idx = len(full_pos) - len(fn.args.defaults)
    default_expr = fn.args.defaults[raw_idx - first_default_idx] if raw_idx >= first_default_idx else None
    container = _enclosing_node(fn, parents, (*_FUNC_NODES, ast.ClassDef, ast.Module))
    if isinstance(container, _FUNC_NODES):
        spans: list[ReceiverSpan] = []
        pending: list[ast.AST] = [s for s in container.body if s is not fn]
        while pending:
            if (item := pending.pop()) is fn:
                continue
            if isinstance(item, ast.Name) and item.id == fn.name and isinstance(item.ctx, ast.Load):
                if not isinstance((p := parents.get(item)), ast.Call) or p.func is not item or (arg_expr := _call_argument_for_parameter(p, raw_idx, name_node.id, default_expr)) is None:
                    return None
                spans.append(ReceiverSpan.of(parsed.file_path, arg_expr))
                continue
            pending.extend(ast.iter_child_nodes(item))
        return tuple(dict.fromkeys(spans)) if spans else None
    if not isinstance(container, ast.ClassDef) or (fn.name.startswith('__') and fn.name.endswith('__')):
        return None
    is_static = any(isinstance(d, ast.Name) and d.id == 'staticmethod' for d in fn.decorator_list)
    if any(isinstance(d, ast.Name) and d.id in ('property', 'abstractmethod') for d in fn.decorator_list) or (not is_static and raw_idx == 0):
        return None
    call_arg_idx = raw_idx if is_static else raw_idx - 1
    if (dispatch_base := _module_local_dispatch_base(parsed, container)) is not None:
        base_name, owner_name = dispatch_base.name, container.name
        mod_fact = parsed.fact(_ModuleMethodCallIndexFact)
        if (dispatch_vars := mod_fact.dispatch_vars_by_base.get(base_name, frozenset())) and all(m.file_path == parsed.file_path or (base_name not in m.source and owner_name not in m.source) for m in snapshot.parsed_modules):
            allowed = dispatch_vars | {base_name, owner_name}
            local_spans: list[ReceiverSpan] = []
            for call in mod_fact.calls_by_attr.get(fn.name, ()):
                if not isinstance(call.func, ast.Attribute) or not ((isinstance((r := call.func.value), ast.Call) and isinstance(r.func, ast.Name) and r.func.id in allowed) or (isinstance(r, ast.Name) and r.id in allowed)):
                    continue
                if (arg_expr := _call_argument_for_parameter(call, call_arg_idx, name_node.id, default_expr)) is None:
                    return None
                local_spans.append(ReceiverSpan.of(parsed.file_path, arg_expr))
            if local_spans:
                return tuple(dict.fromkeys(local_spans))
    if not (closed_entries := _closed_method_calls_for_name(snapshot, fn.name)):
        return None
    global_spans: list[ReceiverSpan] = []
    for mod_fp, call in closed_entries:
        if (arg_expr := _call_argument_for_parameter(call, call_arg_idx, name_node.id, default_expr)) is None:
            return None
        global_spans.append(ReceiverSpan.of(mod_fp, arg_expr))
    return tuple(dict.fromkeys(global_spans)) if global_spans else None


def dynamic_access(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and any(isinstance(a, ast.Constant) and a.value == name for a in name_arguments(node))


def _snapshot_import_adjacency(snapshot: CodemodSourceSnapshot) -> tuple[Mapping[str, frozenset[str]], Mapping[str, frozenset[str]], Mapping[str, ParsedModule], Mapping[str, ParsedModule], Mapping[str, str]]:
    def _build() -> tuple[Mapping[str, frozenset[str]], Mapping[str, frozenset[str]], Mapping[str, ParsedModule], Mapping[str, ParsedModule], Mapping[str, str]]:
        graph = snapshot.module_import_graph
        parsed_by_module = {m.module_name: m for m in snapshot.parsed_modules}
        parsed_by_file = {m.file_path: m for m in snapshot.parsed_modules}
        module_by_file = {m.file_path: m.module_name for m in snapshot.parsed_modules}
        top_level_edges = graph.import_edges_by_module
        imports_sets: dict[str, set[str]] = {n: set() for n in parsed_by_module}
        importers_sets: dict[str, set[str]] = {n: set() for n in parsed_by_module}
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
                    edges.update(c for a in stmt.names if a.name != '*' and (c := f'{resolved}.{a.name}') in parsed_by_module)
            edges.discard(parsed.module_name)
            for target in edges:
                if target in parsed_by_module:
                    imports_sets[parsed.module_name].add(target)
                    importers_sets[target].add(parsed.module_name)
        return ({k: frozenset(v) for k, v in imports_sets.items()}, {k: frozenset(v) for k, v in importers_sets.items()}, parsed_by_module, parsed_by_file, module_by_file)
    return snapshot.retained_operation_derivation(('answered_method_import_adjacency',), _build)


@dataclass(frozen=True)
class _ModuleSymbolAccessFact(ParsedModuleFact):
    import_targets: tuple[str, ...]
    from_imports: tuple[tuple[int, str | None, tuple[tuple[str, str], ...]], ...]
    referenced_names: frozenset[str]
    non_base_referenced_names: frozenset[str]
    has_module_globals_call: bool
    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleSymbolAccessFact:
        syntax = module.syntax_index
        import_targets = tuple(a.name for _i, s in syntax.indexed_nodes_of_type(ast.Import) for a in s.names)
        from_imports = tuple((s.level, s.module, tuple((a.name, a.asname or a.name) for a in s.names)) for _i, s in syntax.indexed_nodes_of_type(ast.ImportFrom))
        base_node_ids = {id(b) for _i, c in syntax.indexed_nodes_of_type(ast.ClassDef) for b in c.bases}
        referenced_names: set[str] = set()
        non_base_referenced_names: set[str] = set()
        for _i, n in syntax.indexed_nodes_of_type(ast.Name):
            referenced_names.add(n.id)
            if id(n) not in base_node_ids:
                non_base_referenced_names.add(n.id)
        has_globals = any(not c.args and not c.keywords and isinstance(c.func, ast.Name) and c.func.id in ('globals', 'vars') for _i, c in syntax.indexed_nodes_of_type(ast.Call))
        return cls(import_targets, from_imports, frozenset(referenced_names), frozenset(non_base_referenced_names), has_globals)


def _declaring_module_produces_family(parsed: ParsedModule, *, family_class_names: frozenset[str], ancestor_class_names: frozenset[str]) -> bool:
    tracked = family_class_names | ancestor_class_names
    syntax = parsed.syntax_index
    parents = syntax.parent_index
    base_node_ids = {id(b) for _i, c in syntax.indexed_nodes_of_type(ast.ClassDef) for b in c.bases}
    for _i, node in syntax.indexed_nodes_of_type(ast.Name):
        in_fam, in_anc = node.id in family_class_names, node.id in ancestor_class_names
        if (not in_fam and not in_anc) or (in_anc and not in_fam and id(node) in base_node_ids):
            continue
        cursor = parents.get(node)
        enclosing_tracked = False
        while cursor is not None:
            if isinstance(cursor, ast.ClassDef):
                if (in_fam and cursor.name in family_class_names) or (in_anc and not in_fam and cursor.name in tracked):
                    enclosing_tracked = True
                    break
            cursor = parents.get(cursor)
        if not enclosing_tracked:
            return True
    return False


def _transitive_module_closure(seeds: set[str], adjacency: Mapping[str, frozenset[str]]) -> set[str]:
    visited, stack = set(seeds), list(seeds)
    while stack:
        for neighbor in adjacency.get(stack.pop(), ()):
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    return visited


def _enclosing_node(node: ast.AST, parents: Mapping[ast.AST, ast.AST], types: tuple[type[ast.AST], ...]):
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, types):
            return cur
        cur = parents.get(cur)
    return None


def _is_return_annotation_node(node: ast.AST, fn: ast.FunctionDef | ast.AsyncFunctionDef, parents: Mapping[ast.AST, ast.AST]) -> bool:
    if (returns := fn.returns) is None:
        return False
    cur: ast.AST | None = node
    while cur is not None and cur is not fn:
        if cur is returns:
            return True
        cur = parents.get(cur)
    return False


def _is_param_or_local_annotation(node: ast.AST, fn: ast.FunctionDef | ast.AsyncFunctionDef, parents: Mapping[ast.AST, ast.AST]) -> bool:
    cur: ast.AST | None = node
    while cur is not None and cur is not fn:
        if (parent := parents.get(cur)) is None:
            return False
        if (isinstance(parent, ast.AnnAssign) and parent.annotation is cur) or parent is fn.args or parents.get(parent) is fn.args:
            return True
        cur = parent
    return False


def _annotated_param_name(node: ast.AST, fn: ast.FunctionDef | ast.AsyncFunctionDef, parents: Mapping[ast.AST, ast.AST]) -> str | None:
    by_ann = {a.annotation: a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs) if a.annotation}
    cur: ast.AST | None = node
    while cur is not None and cur is not fn:
        if cur in by_ann:
            return by_ann[cur]
        cur = parents.get(cur)
    return None


def _local_var_assigned_from_family_call(name_node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> str | None:
    if not isinstance((call := parents.get(name_node)), ast.Call) or call.func is not name_node:
        return None
    stmt = parents.get(call)
    return None if stmt is None or (assign := AssignmentStatement.decoded(stmt)) is None or assign.value is not call else assign.single_name


def _same_module_call_forwarding_param(read: ast.AST, parents: Mapping[ast.AST, ast.AST], allowed_methods: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef], module_funcs: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef]) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str] | None:
    if (parent := parents.get(read)) is None:
        return None
    call = parent if isinstance(parent, ast.Call) else None
    kw_name: str | None = None
    if call is None:
        if not isinstance((gp := parents.get(parent)), ast.Call) or (kw_name := next((k for k, v in CallKeywords.of(gp.keywords).by_name.items() if v is read), None)) is None:
            return None
        call = gp
    match ExpressionReference.decoded(call.func).attribute_chain or ():
        case ['self', method_name] if method_name in allowed_methods:
            target_fn, is_method = allowed_methods[method_name], True
        case [func_name] if func_name in module_funcs:
            target_fn, is_method = module_funcs[func_name], False
        case _:
            return None
    if kw_name is not None:
        return (target_fn, kw_name) if kw_name in {a.arg for a in (*target_fn.args.args, *target_fn.args.kwonlyargs)} else None
    if any(isinstance(a, ast.Starred) for a in call.args) or (pos_idx := next((i for i, a in enumerate(call.args) if a is read), None)) is None:
        return None
    pos_params = (*target_fn.args.posonlyargs, *target_fn.args.args)
    param_idx = pos_idx + (1 if is_method else 0)
    return (target_fn, pos_params[param_idx].arg) if param_idx < len(pos_params) else None


def _method_may_escape_self(fn: ast.FunctionDef | ast.AsyncFunctionDef, parents: Mapping[ast.AST, ast.AST]) -> bool:
    if fn.decorator_list or not (params := (fn.args.posonlyargs or fn.args.args)):
        return True
    self_name = params[0].arg
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                continue
            if node.id in {'locals', 'vars', 'globals', 'eval', 'exec'}:
                return True
            if node.id == self_name and not (isinstance((p := parents.get(node)), ast.Attribute) and p.value is node):
                return True
    return False
