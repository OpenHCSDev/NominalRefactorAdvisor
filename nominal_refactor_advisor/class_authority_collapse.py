"""Repository proof for collapsing one redundant class authority."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import builtins
from dataclasses import dataclass, field

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_families.parsed_index import (
    ClassFamilyIndex,
    IndexedClass,
    ModuleClassReferenceResolver,
)
from nominal_refactor_advisor.class_index import (
    ClassBodyModuleScope,
    ClassBodyNormalForm,
    ModuleNominalBindingSnapshot,
    module_star_import_origins,
)
from nominal_refactor_advisor.class_method_facets import (
    ClassMethodPromotionSafetyProfile,
)
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.lexical_bindings import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ImportBoundNameProjection,
)
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

_NESTED_METHOD_SCOPES = (
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.DictComp,
    ast.FunctionDef,
    ast.GeneratorExp,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
)


@dataclass(frozen=True)
class ClassBehaviorProofContext:
    """Class-local proof inputs derived once for all behavior comparisons."""

    owner: IndexedClass
    class_bound_names: frozenset[str]
    source_lines: tuple[str, ...]
    scope: ClassBodyModuleScope

    binding_snapshot = AliasProperty[ModuleNominalBindingSnapshot]('scope.declaration')

    @classmethod
    def from_declaration(
        cls,
        parsed_module: ParsedModule,
        owner: IndexedClass,
    ) -> ClassBehaviorProofContext:
        return cls(
            owner=owner,
            class_bound_names=LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                owner.node.body
            ),
            source_lines=tuple(parsed_module.source.splitlines(keepends=True)),
            scope=ClassBodyModuleScope.for_lines(parsed_module, (owner.line,))[
                owner.line
            ],
        )


@dataclass(frozen=True)
class ClassMethodBehaviorAuthority:
    """One method's class-body normal form, admitted only when it is fully bound
    and its behavior does not depend on which class owns it."""

    digest: str
    normal_form: ClassBodyNormalForm = field(compare=False)

    @classmethod
    def from_declaration(
        cls,
        context: ClassBehaviorProofContext,
        method: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> ClassMethodBehaviorAuthority:
        safety_profile = ClassMethodPromotionSafetyProfile.from_method(
            method,
            context.binding_snapshot,
            context.class_bound_names,
            source_lines=context.source_lines,
        )
        if safety_profile.hazards:
            raise ValueError(
                f"Method {context.owner.qualname}.{method.name} has "
                "ownership-sensitive "
                f"behavior: {tuple(hazard.value for hazard in safety_profile.hazards)!r}"
            )
        cls._require_flat_lexical_scope(method)
        normal_form = ClassBodyNormalForm.of_method(
            method, context.scope, context.class_bound_names
        )
        unbound = (
            *normal_form.unresolved_names,
            *(deferred.name for deferred in normal_form.deferred_names),
        )
        if unbound:
            raise ValueError(
                f"Method {context.owner.qualname}.{method.name} has unresolved global "
                f"binding {unbound[0]!r}"
            )
        return cls(normal_form.digest, normal_form)

    @staticmethod
    def _require_flat_lexical_scope(
        method: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        for node in ast.walk(method):
            if node is method:
                continue
            if isinstance(node, _NESTED_METHOD_SCOPES):
                raise ValueError(f"Method {method.name!r} has a nested lexical scope")
            if isinstance(node, (ast.Global, ast.Import, ast.ImportFrom, ast.Nonlocal)):
                raise ValueError(
                    f"Method {method.name!r} mutates its lexical binding surface"
                )


ObsoleteClassAuthorityImport = declare_record('ObsoleteClassAuthorityImport', [('module_name', 'str'), ('imported_name', 'str')])


@dataclass(frozen=True)
class ClassBaseBehaviorAuthority:
    """One neutral base expression and its exact lexical declaration."""

    syntax: str
    qualified_name: str

    @classmethod
    def from_declaration(
        cls,
        context: ClassBehaviorProofContext,
    ) -> tuple[ClassBaseBehaviorAuthority, ...]:
        authorities: list[ClassBaseBehaviorAuthority] = []
        for base in context.owner.node.bases:
            parts = ExpressionReference.decoded(base).attribute_chain
            if parts is None:
                raise ValueError(
                    f"Class authority {context.owner.qualname!r} has parameterized or "
                    "computed base mechanics"
                )
            binding = context.binding_snapshot.binding_for(parts[0])
            if binding is not None:
                qualified_name = ".".join((binding.qualified_name, *parts[1:]))
            elif context.binding_snapshot.resolves_unshadowed_builtin(parts[0]):
                qualified_name = ".".join(
                    (f"{builtins.__name__}.{parts[0]}", *parts[1:])
                )
            else:
                raise ValueError(
                    f"Class authority {context.owner.qualname!r} has unresolved base "
                    f"binding {parts[0]!r}"
                )
            authorities.append(
                cls(
                    syntax=ast.dump(base, include_attributes=False),
                    qualified_name=qualified_name,
                )
            )
        return tuple(authorities)


@dataclass(frozen=True)
class ClassAuthorityCollapseProofContext:
    """Closed repository facts shared by class-authority collapse variants."""

    modules_by_path: dict[str, ParsedModule]
    class_index: ClassFamilyIndex
    displaced: IndexedClass
    replacement: IndexedClass
    direct_children: tuple[IndexedClass, ...]

    @classmethod
    def require(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        class_index: ClassFamilyIndex,
        *,
        displaced_symbol: str,
        replacement_symbol: str,
    ) -> ClassAuthorityCollapseProofContext:
        displaced = cls.required_class(class_index, displaced_symbol)
        replacement = cls.required_class(class_index, replacement_symbol)
        if displaced_symbol == replacement_symbol:
            raise ValueError("Class-authority collapse requires distinct classes")
        if "." in displaced.qualname or "." in replacement.qualname:
            raise ValueError("Class-authority collapse requires top-level classes")
        modules_by_path = {module.file_path: module for module in parsed_modules}
        if len(modules_by_path) != len(parsed_modules):
            raise ValueError("Class-authority proof requires unique source modules")
        direct_children = tuple(
            cls.required_class(class_index, child_symbol)
            for child_symbol in class_index.children_by_symbol.get(
                displaced_symbol,
                (),
            )
        )
        if not direct_children:
            raise ValueError("Displaced class authority has no direct children")
        context = cls(
            modules_by_path=modules_by_path,
            class_index=class_index,
            displaced=displaced,
            replacement=replacement,
            direct_children=direct_children,
        )
        context.require_closed_local_children()
        context.require_reference_closure()
        return context

    @staticmethod
    def required_class(
        class_index: ClassFamilyIndex,
        symbol: str,
    ) -> IndexedClass:
        indexed_class = class_index.class_for(symbol)
        if indexed_class is None:
            raise ValueError(f"Class authority {symbol!r} is unavailable")
        return indexed_class

    def required_module(self, indexed_class: IndexedClass) -> ParsedModule:
        parsed_module = self.modules_by_path.get(indexed_class.file_path)
        if parsed_module is None:
            raise ValueError(
                f"Source module {indexed_class.file_path!r} is unavailable"
            )
        return parsed_module

    def require_closed_local_children(self) -> None:
        for child in self.direct_children:
            if child.file_path != self.displaced.file_path or "." in child.qualname:
                raise ValueError(
                    "Class-authority collapse requires a local top-level child cohort"
                )
            if child.node.keywords:
                raise ValueError(
                    f"Direct child {child.qualname!r} has class-creation semantics"
                )

    def require_reference_closure(self) -> None:
        displaced = self.displaced
        resolvers_by_path = {
            file_path: ModuleClassReferenceResolver(module, self.class_index)
            for file_path, module in self.modules_by_path.items()
        }
        allowed_reference_node_ids: set[int] = set()
        for child in self.direct_children:
            resolver = resolvers_by_path[child.file_path]
            matching_bases = tuple(
                base
                for base in child.node.bases
                if resolver.symbol_for_reference(base) == displaced.symbol
            )
            if len(matching_bases) != 1:
                raise ValueError(
                    f"Direct child {child.qualname!r} does not expose one exact "
                    "displaced base reference"
                )
            allowed_reference_node_ids.update(
                id(node)
                for node in ast.walk(matching_bases[0])
                if resolver.symbol_for_reference(node) == displaced.symbol
            )

        target_strings = frozenset(
            (displaced.simple_name, displaced.qualname, displaced.symbol)
        )
        candidate_tokens: set[str] = {displaced.simple_name}
        sample_resolver = next(iter(resolvers_by_path.values()), None)
        if (
            sample_resolver is not None
            and sample_resolver.reference_resolution.import_aliases_by_module_name
        ):
            for mod_aliases in (
                sample_resolver.reference_resolution.import_aliases_by_module_name.values()
            ):
                for alias_name, alias_target in mod_aliases.items():
                    if alias_target == displaced.symbol or alias_target.endswith(
                        f".{displaced.simple_name}"
                    ):
                        candidate_tokens.add(alias_name)
        candidate_token_tuple = tuple(candidate_tokens)

        for parsed_module in self.modules_by_path.values():
            resolver = resolvers_by_path[parsed_module.file_path]
            if any(
                resolver.symbol_for_reference(ast.Name(id=local_name, ctx=ast.Load()))
                == displaced.symbol
                for local_name in resolver.import_aliases
            ):
                raise ValueError(
                    f"Class authority {displaced.qualname!r} has an imported "
                    "repository reference"
                )
            if any(
                origin.module_name == displaced.module_name
                for origin in module_star_import_origins(parsed_module)
            ):
                raise ValueError(
                    f"Class authority {displaced.qualname!r} has an open star-import "
                    "boundary"
                )
            source = parsed_module.source
            if (
                not any(token in source for token in candidate_token_tuple)
                and not resolver.reference_resolution.has_inner_scope_imports
                and "\\x" not in source
                and "\\u" not in source
                and "\\N{" not in source
            ):
                continue
            for node in ast.walk(parsed_module.module):
                if (
                    isinstance(node, (ast.Attribute, ast.Call, ast.Name, ast.Subscript))
                    and resolver.symbol_for_reference(node) == displaced.symbol
                    and id(node) not in allowed_reference_node_ids
                ):
                    raise ValueError(
                        f"Class authority {displaced.qualname!r} has a non-base "
                        "repository reference"
                    )
                if isinstance(node, ast.Constant):
                    if isinstance(node.value, str) and node.value in target_strings:
                        raise ValueError(
                            f"Class authority {displaced.qualname!r} has a string "
                            "repository reference"
                        )

    def obsolete_imports(self) -> tuple[ObsoleteClassAuthorityImport, ...]:
        parsed_module = self.required_module(self.displaced)
        displaced = self.displaced
        displaced_nodes = tuple(ast.walk(displaced.node))
        displaced_node_ids = {id(node) for node in displaced_nodes}
        displaced_loaded_names = frozenset(
            node.id
            for node in displaced_nodes
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )
        remaining_loaded_names = frozenset(
            node.id
            for node in ast.walk(parsed_module.module)
            if id(node) not in displaced_node_ids
            and isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
        )
        deleted_only_names = displaced_loaded_names - remaining_loaded_names
        local_names_by_import: dict[tuple[str, str], list[str]] = {}
        for statement in parsed_module.module.body:
            if isinstance(statement, ast.Import):
                bound_names = set(ImportBoundNameProjection(statement).names())
                if bound_names & deleted_only_names:
                    raise ValueError(
                        "Class-authority collapse cannot clean an obsolete module "
                        "import"
                    )
                continue
            if not isinstance(statement, ast.ImportFrom):
                continue
            module_name = f"{'.' * statement.level}{statement.module or ''}"
            for alias in statement.names:
                if alias.name == "*":
                    continue
                local_names_by_import.setdefault((module_name, alias.name), []).append(
                    ImportBoundNameProjection(statement).alias_bound_name(alias)
                )
        obsolete: list[ObsoleteClassAuthorityImport] = []
        for (module_name, imported_name), local_names in local_names_by_import.items():
            removed_local_names = deleted_only_names.intersection(local_names)
            if not removed_local_names:
                continue
            if len(removed_local_names) != len(local_names):
                raise ValueError(
                    "Class-authority collapse cannot partially clean a shared "
                    "import binding"
                )
            obsolete.append(ObsoleteClassAuthorityImport(module_name, imported_name))
        return tuple(obsolete)


@dataclass(frozen=True)
class RedundantClassAuthorityCollapseProof:
    """Closed repository proof for merging unrelated equivalent authorities."""

    obsolete_imports: tuple[ObsoleteClassAuthorityImport, ...]

    @classmethod
    def require(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        class_index: ClassFamilyIndex,
        *,
        displaced_symbol: str,
        replacement_symbol: str,
    ) -> RedundantClassAuthorityCollapseProof:
        context = ClassAuthorityCollapseProofContext.require(
            parsed_modules,
            class_index,
            displaced_symbol=displaced_symbol,
            replacement_symbol=replacement_symbol,
        )
        displaced = context.displaced
        replacement = context.replacement
        related_symbols = frozenset(
            (
                *class_index.ancestor_symbols(displaced_symbol),
                *class_index.descendant_symbols(displaced_symbol),
            )
        )
        if replacement_symbol in related_symbols:
            raise ValueError(
                "Replacement and displaced class authorities are already related"
            )
        displaced_module = context.required_module(displaced)
        replacement_module = context.required_module(replacement)
        cls._require_standalone_authority(displaced)
        cls._require_standalone_authority(replacement)
        displaced_context = ClassBehaviorProofContext.from_declaration(
            displaced_module,
            displaced,
        )
        replacement_context = ClassBehaviorProofContext.from_declaration(
            replacement_module,
            replacement,
        )
        if ClassBaseBehaviorAuthority.from_declaration(
            displaced_context
        ) != ClassBaseBehaviorAuthority.from_declaration(replacement_context):
            raise ValueError("Class authorities do not have equivalent base mechanics")
        cls._require_equivalent_methods(
            displaced_context,
            replacement_context,
        )
        return cls(obsolete_imports=context.obsolete_imports())

    @staticmethod
    def _require_standalone_authority(indexed_class: IndexedClass) -> None:
        node = indexed_class.node
        if len(indexed_class.declared_base_names) != len(node.bases) or any(
            ClassSymbolResolutionAuthority.establishes_nominal_family(base_name)
            for base_name in indexed_class.declared_base_names
        ):
            raise ValueError(
                f"Class authority {indexed_class.qualname!r} is not standalone"
            )
        if node.decorator_list or node.keywords:
            raise ValueError(
                f"Class authority {indexed_class.qualname!r} has class-creation "
                "semantics"
            )
        unsupported_statements = tuple(
            statement
            for statement in node.body
            if not isinstance(
                statement,
                (ast.AsyncFunctionDef, ast.Expr, ast.FunctionDef, ast.Pass),
            )
            or (
                isinstance(statement, ast.Expr)
                and not (
                    isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)
                )
            )
        )
        if unsupported_statements:
            raise ValueError(
                f"Class authority {indexed_class.qualname!r} has non-method state"
            )

    @classmethod
    def _require_equivalent_methods(
        cls,
        displaced_context: ClassBehaviorProofContext,
        replacement_context: ClassBehaviorProofContext,
    ) -> None:
        displaced = displaced_context.owner
        replacement = replacement_context.owner
        displaced_methods = cls._methods_by_name(displaced)
        replacement_methods = cls._methods_by_name(replacement)
        if displaced_methods.keys() != replacement_methods.keys():
            raise ValueError("Class authorities do not declare the same method set")
        for method_name in displaced_methods:
            displaced_behavior = ClassMethodBehaviorAuthority.from_declaration(
                displaced_context,
                displaced_methods[method_name],
            )
            replacement_behavior = ClassMethodBehaviorAuthority.from_declaration(
                replacement_context,
                replacement_methods[method_name],
            )
            if displaced_behavior != replacement_behavior:
                raise ValueError(
                    f"Class method {method_name!r} does not have equivalent behavior"
                )

    @staticmethod
    def _methods_by_name(
        indexed_class: IndexedClass,
    ) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        methods = tuple(
            statement
            for statement in FunctionDefinition.within(indexed_class.node.body)
        )
        methods_by_name = {method.name: method for method in methods}
        if len(methods_by_name) != len(methods):
            raise ValueError(
                f"Class authority {indexed_class.qualname!r} rebinds a method"
            )
        return methods_by_name


@dataclass(frozen=True)
class IntermediateClassAuthorityCollapseProof:
    """Closed proof for deleting a behavior-free direct intermediary."""

    obsolete_imports: tuple[ObsoleteClassAuthorityImport, ...]

    @classmethod
    def require(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        class_index: ClassFamilyIndex,
        *,
        displaced_symbol: str,
        replacement_symbol: str,
    ) -> IntermediateClassAuthorityCollapseProof:
        context = ClassAuthorityCollapseProofContext.require(
            parsed_modules,
            class_index,
            displaced_symbol=displaced_symbol,
            replacement_symbol=replacement_symbol,
        )
        displaced = context.displaced
        replacement = context.replacement
        if displaced.file_path != replacement.file_path:
            raise ValueError(
                "Intermediate class-authority collapse requires one source module"
            )
        if replacement_symbol not in displaced.resolved_base_symbols:
            raise ValueError(
                "Intermediate class-authority replacement must be a direct ancestor"
            )
        if tuple(displaced.resolved_base_symbols) != (replacement_symbol,):
            raise ValueError(
                "Intermediate class authority has additional nominal base mechanics"
            )
        if displaced.node.decorator_list or displaced.node.keywords:
            raise ValueError(
                f"Intermediate class authority {displaced.qualname!r} has "
                "class-creation semantics"
            )
        executable_statements = tuple(
            statement
            for statement in displaced.node.body
            if not isinstance(statement, ast.Pass)
            and not (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            )
        )
        if executable_statements:
            raise ValueError(
                f"Intermediate class authority {displaced.qualname!r} still owns "
                "behavior or state"
            )
        displaced_context = ClassBehaviorProofContext.from_declaration(
            context.required_module(displaced),
            displaced,
        )
        base_authorities = ClassBaseBehaviorAuthority.from_declaration(
            displaced_context
        )
        permitted_base_symbols = frozenset(
            (replacement_symbol, "abc.ABC", "builtins.object")
        )
        unsupported_bases = tuple(
            authority.qualified_name
            for authority in base_authorities
            if authority.qualified_name not in permitted_base_symbols
        )
        if unsupported_bases:
            raise ValueError(
                "Intermediate class authority has non-neutral external bases "
                f"{unsupported_bases!r}"
            )
        return cls(obsolete_imports=context.obsolete_imports())
