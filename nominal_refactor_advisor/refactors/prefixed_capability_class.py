"""Detect and rename consumer-prefixed capability classes (`<Prefix><Core>` -> `<Core>`).

Purely repo-agnostic: uses CamelCase tokenization, the resolved inheritance graph,
and declared member bindings/AST bodies with zero project-specific vocabulary.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import (
    FindingMetrics,
    MappingMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.binding_rename import (
    RenameTopLevelDeclarationAuthorityOperation,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    ComposeExistingClassesOperation,
    CreateMixinOperation,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept

_CAMEL_TOKEN_PATTERN = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z][a-z\d]*|\d+")
_MIN_GENERIC_SUFFIX_COUNT = 5
_MIN_CORE_LENGTH = 4
_MIN_SIBLING_CORE_LENGTH = 6
_MIN_SIBLING_SHARED_MEMBERS = 2
_MIN_SIBLING_OVERLAP_RATIO = 0.75
_MAX_SUFFIX_BUCKET_SIZE = 25


def split_camel_tokens(name: str) -> tuple[str, ...]:
    """Split a public CamelCase class name into ordered word/version tokens."""

    if not name or name.startswith("_"):
        return ()
    return tuple(_CAMEL_TOKEN_PATTERN.findall(name))


def _is_top_level_public_non_enum(indexed: CompactIndexedClass) -> bool:
    return (
        "." not in indexed.qualname
        and not indexed.simple_name.startswith("_")
        and not indexed.enum_declaration.identity_reasons
    )


def _is_standalone_capability_root(indexed: CompactIndexedClass) -> bool:
    if indexed.is_abstract or indexed.abstract_method_names:
        return False
    if indexed.is_registration_authority or indexed.resolved_base_symbols:
        return False
    return bool(indexed.body_declarations)


class _PrefixMentionVisitor(ast.NodeVisitor):
    """AST visitor checking whether non-docstring nodes inside one class mention a prefix."""

    def __init__(self, self_name: str, prefix_lower: str) -> None:
        self.self_name = self_name
        self.prefix_lower = prefix_lower
        self.found = False

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and self.prefix_lower in node.value.lower():
            self.found = True

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self.self_name and self.prefix_lower in node.id.lower():
            self.found = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.prefix_lower in node.attr.lower():
            self.found = True
            return
        self.generic_visit(node)


class _TopLevelClassLookup(ast.NodeVisitor):
    """Locate one top-level class definition by name and start line."""

    def __init__(self, name: str, line: int) -> None:
        self.name = name
        self.line = line
        self._found: ast.ClassDef | None = None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name == self.name and node.lineno == self.line:
            self._found = node

    def find_in(self, module_ast: ast.Module) -> ast.ClassDef | None:
        for stmt in module_ast.body:
            self.visit(stmt)
            if self._found is not None:
                return self._found
        return None


def _docstring_statement(stmt: ast.stmt) -> bool:
    return (
        type(stmt) is ast.Expr
        and type(stmt.value) is ast.Constant
        and isinstance(stmt.value.value, str)
    )


def _body_mentions_prefix_ast(
    indexed: CompactIndexedClass,
    prefix_lower: str,
    parsed_module: ast.Module | None,
) -> bool:
    """Check whether a class's declared members or non-docstring AST reference `prefix_lower`."""

    for decl in indexed.body_declarations:
        if prefix_lower in decl.name.lower():
            return True
        for bound_name, bound_target in decl.bindings:
            if bound_name == indexed.simple_name:
                continue
            target_leaf = bound_target.rpartition(".")[2].lower()
            if prefix_lower in bound_name.lower() or prefix_lower in target_leaf:
                return True
    for member in indexed.direct_member_declarations:
        expression = member.expression or ""
        if prefix_lower in member.name.lower() or prefix_lower in expression.lower():
            return True
    module_ast = parsed_module
    if module_ast is None:
        try:
            source = Path(indexed.file_path).read_text(encoding="utf-8")
            module_ast = ast.parse(source, filename=indexed.file_path)
        except (OSError, SyntaxError):
            return True
    class_node = _TopLevelClassLookup(indexed.simple_name, indexed.line).find_in(
        module_ast
    )
    if class_node is None:
        return True
    visitor = _PrefixMentionVisitor(indexed.simple_name, prefix_lower)
    for stmt in class_node.body:
        if _docstring_statement(stmt):
            continue
        visitor.visit(stmt)
        if visitor.found:
            return True
    return False


class PrefixedCapabilityClassCandidate(ABC):
    """One under-abstracted class carrying a consumer or sibling prefix."""

    @property
    @abstractmethod
    def sort_key(self) -> tuple[str, int, str]:
        raise NotImplementedError

    @property
    @abstractmethod
    def evidence(self) -> tuple[SourceLocation, ...]:
        raise NotImplementedError

    @abstractmethod
    def summary(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def metrics(self) -> FindingMetrics:
        raise NotImplementedError

    @abstractmethod
    def synthesize_recipe(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
        synthesizer: PrefixedCapabilityClassFindingRecipeSynthesizer,
    ) -> FindingRecipeEvaluation:
        raise NotImplementedError


@dataclass(frozen=True)
class PrefixedStandaloneCapabilityCandidate(PrefixedCapabilityClassCandidate):
    """A standalone capability class `<Prefix><Core>` with zero prefix dependencies serving other families."""

    indexed: CompactIndexedClass
    prefix: str
    core_name: str
    prefix_descendant_count: int
    non_prefix_descendant_count: int
    distinct_family_names: tuple[str, ...]
    prefix_witness_names: tuple[str, ...]

    @property
    def sort_key(self) -> tuple[str, int, str]:
        return (self.indexed.file_path, self.indexed.line, self.indexed.qualname)

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(
                self.indexed.file_path,
                self.indexed.line,
                self.indexed.qualname,
            ),
        )

    def summary(self) -> str:
        families = ", ".join(self.distinct_family_names[:4])
        witnesses = ", ".join(self.prefix_witness_names[:3])
        return (
            f"Capability class `{self.indexed.qualname}` glues concrete prefix `{self.prefix}` "
            f"(witnessed by {witnesses}) onto `{self.core_name}` with zero `{self.prefix}`-specific "
            f"references while serving {self.non_prefix_descendant_count} non-`{self.prefix}` "
            f"subclass(es) across families ({families}); rename to `{self.core_name}`."
        )

    def metrics(self) -> FindingMetrics:
        return MappingMetrics.from_field_names(
            mapping_site_count=self.prefix_descendant_count + self.non_prefix_descendant_count,
            mapping_name=self.core_name,
            field_names=self.distinct_family_names,
        )

    def synthesize_recipe(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
        synthesizer: PrefixedCapabilityClassFindingRecipeSynthesizer,
    ) -> FindingRecipeEvaluation:
        operation = RenameTopLevelDeclarationAuthorityOperation(
            target=source_rewrite_target(self.indexed),
            new_name=self.core_name,
            rationale=(
                f"Rename consumer-prefixed capability class `{self.indexed.qualname}` "
                f"to `{self.core_name}` across all repository consumers with zero "
                "compatibility alias."
            ),
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"`{self.indexed.qualname}` has zero `{self.prefix}` dependencies and serves "
                    f"multiple hierarchies; renaming to `{self.core_name}` removes the flattened "
                    "consumer prefix."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return synthesizer.stopped_evaluation(error)
        return synthesizer.executable_evaluation(recipe)


@dataclass(frozen=True)
class RepeatedSuffixedSiblingCandidate(PrefixedCapabilityClassCandidate):
    """Sibling prefixed classes `<PrefixA><Core>`, `<PrefixB><Core>` repeating identical members."""

    members: tuple[CompactIndexedClass, ...]
    core_name: str
    shared_member_names: tuple[str, ...]

    @property
    def sort_key(self) -> tuple[str, int, str]:
        lead = self.members[0]
        return (lead.file_path, lead.line, lead.qualname)

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            SourceLocation(member.file_path, member.line, member.qualname)
            for member in self.members
        )

    def summary(self) -> str:
        names = ", ".join(f"`{member.qualname}`" for member in self.members)
        shared = ", ".join(self.shared_member_names[:5])
        return (
            f"Prefixed sibling classes {names} repeat suffix `{self.core_name}` and "
            f"{len(self.shared_member_names)} identical member declaration(s) ({shared}) "
            f"instead of deriving from one unprefixed `{self.core_name}` base."
        )

    def metrics(self) -> FindingMetrics:
        return MappingMetrics.from_field_names(
            mapping_site_count=len(self.members),
            mapping_name=self.core_name,
            field_names=self.shared_member_names,
        )

    def synthesize_recipe(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
        synthesizer: PrefixedCapabilityClassFindingRecipeSynthesizer,
    ) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        lead = self.members[0]
        composers = tuple(source_rewrite_target(member) for member in self.members)
        existing_core = index.classes_by_symbol.get(f"{lead.module_name}.{self.core_name}")
        operation: RepositorySourceReprovedOperation
        if existing_core is not None:
            operation = ComposeExistingClassesOperation(
                target=source_rewrite_target(lead),
                owners=(source_rewrite_target(existing_core),),
                composers=composers[1:],
                rationale=(
                    f"Compose existing `{self.core_name}` base across prefixed siblings "
                    + ", ".join(f"`{member.qualname}`" for member in self.members)
                    + "."
                ),
            )
        else:
            operation = CreateMixinOperation(
                target=source_rewrite_target(lead),
                member_names=self.shared_member_names,
                mixin_name=self.core_name,
                docstring=f"Shared `{self.core_name}` declarations.",
                composers=composers,
                rationale=(
                    f"Extract shared `{self.core_name}` base from prefixed siblings "
                    + ", ".join(f"`{member.qualname}`" for member in self.members)
                    + "."
                ),
            )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Factor shared `{self.core_name}` members from prefixed siblings "
                    "into one unprefixed base (Paper 1 Theorem 4.8)."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return synthesizer.stopped_evaluation(error)
        return synthesizer.executable_evaluation(recipe)


_PrefixStructuralIndex = declare_record('_PrefixStructuralIndex', [('last_token_counts', 'Counter[str]'), ('compound_prefix_counts', 'Counter[str]'), ('prefix_family_witnesses', 'dict[str, set[str]]'), ('module_core_suffixes', 'dict[tuple[str, tuple[str, ...]], set[str]]'), ('repo_core_suffixes', 'dict[tuple[str, ...], set[str]]')])


def _prefix_structural_maps(
    class_index: CompactClassFamilyIndex,
) -> _PrefixStructuralIndex:
    classes = class_index.classes_by_symbol
    last_token_counts: Counter[str] = Counter()
    compound_prefix_counts: Counter[str] = Counter()
    prefix_family_witnesses: dict[str, set[str]] = defaultdict(set)
    module_core_suffixes: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
    repo_core_suffixes: dict[tuple[str, ...], set[str]] = defaultdict(set)
    valid_children_by_base: dict[str, tuple[tuple[str, str], ...]] = {}
    base_tokens_cache: dict[str, tuple[str, ...]] = {}
    for symbol, indexed in classes.items():
        if "." in indexed.qualname or indexed.simple_name.startswith("_"):
            continue
        tokens = split_camel_tokens(indexed.simple_name)
        if len(tokens) < 2:
            continue
        last_token_counts[tokens[-1]] += 1
        for end in range(2, len(tokens)):
            compound_prefix_counts["".join(tokens[:end])] += 1
        for split_idx in range(1, len(tokens)):
            core_tokens = tokens[split_idx:]
            module_core_suffixes[(indexed.module_name, core_tokens)].add(symbol)
            repo_core_suffixes[core_tokens].add(symbol)
        if not indexed.resolved_base_symbols or indexed.is_abstract:
            continue
        for base_symbol in indexed.resolved_base_symbols:
            base_class = classes.get(base_symbol)
            if base_class is None:
                continue
            valid_children = valid_children_by_base.get(base_symbol)
            if valid_children is None:
                valid_children = tuple(
                    (sibling, classes[sibling].simple_name)
                    for sibling in class_index.children_by_symbol.get(base_symbol, ())
                    if sibling in classes
                )
                valid_children_by_base[base_symbol] = valid_children
            if len(valid_children) < 2:
                continue
            base_name = base_class.simple_name
            base_tokens = base_tokens_cache.get(base_symbol)
            if base_tokens is None:
                base_tokens = split_camel_tokens(base_name)
                base_tokens_cache[base_symbol] = base_tokens
            for split_idx in range(1, len(tokens)):
                prefix = "".join(tokens[:split_idx])
                tail = tokens[split_idx:]
                if base_name.startswith(prefix):
                    continue
                tail_matches_base = (
                    (len(tail) <= len(base_tokens) and base_tokens[-len(tail) :] == tail)
                    or indexed.simple_name.endswith(base_name)
                )
                if tail_matches_base and any(
                    sibling != symbol and not sibling_name.startswith(prefix)
                    for sibling, sibling_name in valid_children
                ):
                    prefix_family_witnesses[prefix].add(symbol)
    return _PrefixStructuralIndex(
        last_token_counts=last_token_counts,
        compound_prefix_counts=compound_prefix_counts,
        prefix_family_witnesses=prefix_family_witnesses,
        module_core_suffixes=module_core_suffixes,
        repo_core_suffixes=repo_core_suffixes,
    )


def _standalone_candidate_for(
    symbol: str,
    class_index: CompactClassFamilyIndex,
    structural: _PrefixStructuralIndex,
    parsed_modules_by_path: dict[str, ast.Module] | None = None,
) -> PrefixedStandaloneCapabilityCandidate | None:
    classes = class_index.classes_by_symbol
    indexed = classes.get(symbol)
    if indexed is None or not _is_top_level_public_non_enum(indexed):
        return None
    if not _is_standalone_capability_root(indexed):
        return None
    direct_subclasses = tuple(
        sub
        for sub in class_index.children_by_symbol.get(symbol, ())
        if sub in classes
        and not PythonSourcePathPolicy.crosses_test_to_production_boundary(
            classes[sub].file_path, indexed.file_path
        )
    )
    all_descendants = tuple(
        desc
        for desc in class_index.descendant_symbols(symbol)
        if desc in classes
        and not PythonSourcePathPolicy.crosses_test_to_production_boundary(
            classes[desc].file_path, indexed.file_path
        )
    )
    if len(all_descendants) < 2:
        return None
    tokens = split_camel_tokens(indexed.simple_name)
    if len(tokens) < 2:
        return None
    for split_idx in range(len(tokens) - 1, 0, -1):
        prefix = "".join(tokens[:split_idx])
        core_tokens = tokens[split_idx:]
        core_name = "".join(core_tokens)
        if len(core_name) < _MIN_CORE_LENGTH or not core_name[0].isupper():
            continue
        if (
            len(core_tokens) == 1
            and structural.last_token_counts.get(core_name, 0)
            >= _MIN_GENERIC_SUFFIX_COUNT
        ):
            continue
        if (
            len(tokens) > split_idx + 1
            and structural.compound_prefix_counts.get("".join(tokens[: split_idx + 1]), 0)
            >= 2
        ):
            continue
        if f"{indexed.module_name}.{core_name}" in classes:
            continue
        # Contrasting `<OtherPrefix><Core>` siblings in the same module (or multiple
        # across the repository) prove `<Prefix>` is a semantic discriminator rather
        # than a redundant consumer prefix.
        same_module_contrasts = {
            other
            for other in structural.module_core_suffixes.get(
                (indexed.module_name, core_tokens), set()
            )
            if other != symbol
            and not PythonSourcePathPolicy.crosses_test_to_production_boundary(
                classes[other].file_path, indexed.file_path
            )
        }
        if same_module_contrasts:
            continue
        repo_contrasts = {
            other
            for other in structural.repo_core_suffixes.get(core_tokens, set())
            if other != symbol
            and not PythonSourcePathPolicy.crosses_test_to_production_boundary(
                classes[other].file_path, indexed.file_path
            )
        }
        if len(repo_contrasts) >= 2:
            continue
        witnesses = {
            other
            for other in structural.prefix_family_witnesses.get(prefix, set())
            if other != symbol
            and other not in all_descendants
            and not PythonSourcePathPolicy.crosses_test_to_production_boundary(
                classes[other].file_path, indexed.file_path
            )
        }
        if not witnesses:
            continue
        prefix_descs = tuple(
            desc
            for desc in all_descendants
            if classes[desc].simple_name.startswith(prefix)
        )
        non_prefix_descs = tuple(
            desc
            for desc in all_descendants
            if not classes[desc].simple_name.startswith(prefix)
        )
        if (
            len(prefix_descs) < 1
            or len(non_prefix_descs) < 2
            or len(non_prefix_descs) <= len(prefix_descs)
        ):
            continue
        other_bases = {
            base_sym
            for sub in direct_subclasses
            for base_sym in classes[sub].resolved_base_symbols
            if base_sym != symbol and base_sym in classes
        }
        distinct_families = tuple(
            sorted(
                base_sym
                for base_sym in other_bases
                if not (set(class_index.ancestor_symbols(base_sym)) & other_bases)
                and not classes[base_sym].simple_name.startswith(prefix)
            )
        )
        if len(distinct_families) < 2:
            continue
        parsed_mod = (
            None
            if parsed_modules_by_path is None
            else parsed_modules_by_path.get(indexed.file_path)
        )
        if _body_mentions_prefix_ast(indexed, prefix.lower(), parsed_mod):
            continue
        return PrefixedStandaloneCapabilityCandidate(
            indexed=indexed,
            prefix=prefix,
            core_name=core_name,
            prefix_descendant_count=len(prefix_descs),
            non_prefix_descendant_count=len(non_prefix_descs),
            distinct_family_names=tuple(
                classes[fam].simple_name for fam in distinct_families
            ),
            prefix_witness_names=tuple(
                sorted(classes[w].simple_name for w in witnesses)[:5]
            ),
        )
    return None


def _repeated_suffixed_sibling_candidates(
    class_index: CompactClassFamilyIndex,
    last_token_counts: Counter[str],
    target_symbols: frozenset[str] | None = None,
) -> tuple[RepeatedSuffixedSiblingCandidate, ...]:
    classes = class_index.classes_by_symbol
    target_core_names: set[str] | None = None
    if target_symbols is not None:
        target_core_names = set()
        for symbol in target_symbols:
            indexed = classes.get(symbol)
            if indexed is None or not _is_top_level_public_non_enum(indexed):
                continue
            if len(indexed.body_declarations) < _MIN_SIBLING_SHARED_MEMBERS:
                continue
            tokens = split_camel_tokens(indexed.simple_name)
            if len(tokens) < 2:
                continue
            for split_idx in range(1, len(tokens)):
                core_tokens = tokens[split_idx:]
                core_name = "".join(core_tokens)
                if len(core_name) < _MIN_SIBLING_CORE_LENGTH or not core_name[0].isupper():
                    continue
                if (
                    len(core_tokens) == 1
                    and last_token_counts.get(core_name, 0) >= _MIN_GENERIC_SUFFIX_COUNT
                ):
                    continue
                target_core_names.add(core_name)
        if not target_core_names:
            return ()

    suffix_groups: dict[str, list[str]] = defaultdict(list)
    for symbol, indexed in sorted(classes.items()):
        if not _is_top_level_public_non_enum(indexed):
            continue
        if len(indexed.body_declarations) < _MIN_SIBLING_SHARED_MEMBERS:
            continue
        tokens = split_camel_tokens(indexed.simple_name)
        if len(tokens) < 2:
            continue
        for split_idx in range(1, len(tokens)):
            core_tokens = tokens[split_idx:]
            core_name = "".join(core_tokens)
            if target_core_names is not None and core_name not in target_core_names:
                continue
            if len(core_name) < _MIN_SIBLING_CORE_LENGTH or not core_name[0].isupper():
                continue
            if (
                len(core_tokens) == 1
                and last_token_counts.get(core_name, 0) >= _MIN_GENERIC_SUFFIX_COUNT
            ):
                continue
            suffix_groups[core_name].append(symbol)

    emitted_pairs: set[tuple[str, str]] = set()
    candidates: list[RepeatedSuffixedSiblingCandidate] = []
    for core_name, symbols in sorted(
        suffix_groups.items(), key=lambda item: (-len(item[0]), item[0])
    ):
        if len(symbols) < 2 or len(symbols) > _MAX_SUFFIX_BUCKET_SIZE:
            continue
        if target_symbols is not None and not any(
            sym in target_symbols for sym in symbols
        ):
            continue
        for left_idx in range(len(symbols)):
            left_sym = symbols[left_idx]
            left_cls = classes[left_sym]
            left_decls = {
                (decl.name, decl.kind, decl.digest)
                for decl in left_cls.body_declarations
            }
            for right_idx in range(left_idx + 1, len(symbols)):
                right_sym = symbols[right_idx]
                if target_symbols is not None and not target_symbols.intersection(
                    (left_sym, right_sym)
                ):
                    continue
                pair = (
                    (left_sym, right_sym)
                    if left_sym < right_sym
                    else (right_sym, left_sym)
                )
                if pair in emitted_pairs:
                    continue
                if left_sym in class_index.ancestor_symbols(
                    right_sym
                ) or right_sym in class_index.ancestor_symbols(left_sym):
                    continue
                right_cls = classes[right_sym]
                if left_cls.simple_name == right_cls.simple_name:
                    continue
                if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                    left_cls.file_path, right_cls.file_path
                ) or PythonSourcePathPolicy.crosses_test_to_production_boundary(
                    right_cls.file_path, left_cls.file_path
                ):
                    continue
                right_decls = {
                    (decl.name, decl.kind, decl.digest)
                    for decl in right_cls.body_declarations
                }
                shared = left_decls & right_decls
                if (
                    len(shared) < _MIN_SIBLING_SHARED_MEMBERS
                    or len(shared) / max(len(left_decls), len(right_decls))
                    < _MIN_SIBLING_OVERLAP_RATIO
                ):
                    continue
                emitted_pairs.add(pair)
                members = tuple(
                    sorted(
                        (left_cls, right_cls),
                        key=lambda cls: (cls.file_path, cls.line, cls.qualname),
                    )
                )
                candidates.append(
                    RepeatedSuffixedSiblingCandidate(
                        members=members,
                        core_name=core_name,
                        shared_member_names=tuple(sorted({name for name, _, _ in shared})),
                    )
                )
    return tuple(candidates)


def prefixed_capability_candidates(
    class_index: CompactClassFamilyIndex,
    parsed_modules_by_path: dict[str, ast.Module] | None = None,
    *,
    target_symbols: frozenset[str] | None = None,
) -> tuple[PrefixedCapabilityClassCandidate, ...]:
    """Collect all repo-agnostic prefixed-capability and repeated-suffixed-sibling candidates."""

    structural = _prefix_structural_maps(class_index)
    candidate_symbols = (
        sorted(class_index.classes_by_symbol)
        if target_symbols is None
        else sorted(target_symbols & class_index.classes_by_symbol.keys())
    )
    standalone = tuple(
        candidate
        for symbol in candidate_symbols
        if (
            candidate := _standalone_candidate_for(
                symbol,
                class_index,
                structural,
                parsed_modules_by_path,
            )
        )
        is not None
    )
    siblings = _repeated_suffixed_sibling_candidates(
        class_index, structural.last_token_counts, target_symbols=target_symbols
    )
    return tuple(sorted((*standalone, *siblings), key=lambda item: item.sort_key))


class PrefixedCapabilityClassFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Synthesize a proved rename for a consumer-prefixed capability class."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "renaming a prefixed capability class requires source context",
                (NeededInput.PROOF,),
            )
        return self._evaluate_with_context(finding, finding.evidence, context)

    def _evaluate_with_context(
        self,
        finding: RefactorFinding,
        evidence_items: tuple[SourceLocation, ...],
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        if not evidence_items:
            return self.rejected_evaluation(
                "renaming a prefixed capability class requires its class witness",
                (NeededInput.PROOF,),
            )
        evidence = evidence_items[0]
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        symbol = index.symbol_for(file_path=evidence.file_path, qualname=evidence.symbol)
        if symbol is None:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        parsed_by_path = {
            mod.file_path: mod.module for mod in snapshot.parsed_modules
        }
        structural = _prefix_structural_maps(index)
        standalone = _standalone_candidate_for(
            symbol,
            index,
            structural,
            parsed_by_path,
        )
        if standalone is not None:
            return standalone.synthesize_recipe(finding, context, self)
        for sibling in _repeated_suffixed_sibling_candidates(
            index, structural.last_token_counts
        ):
            if sibling.members[0].symbol == symbol:
                return sibling.synthesize_recipe(finding, context, self)
        return self.rejected_evaluation(
            f"`{evidence.symbol}` no longer matches a prefixed capability class candidate",
            (NeededInput.PROOF,),
        )


__all__ = (
    "PrefixedCapabilityClassCandidate",
    "PrefixedCapabilityClassFindingRecipeSynthesizer",
    "PrefixedStandaloneCapabilityCandidate",
    "RepeatedSuffixedSiblingCandidate",
    "prefixed_capability_candidates",
    "split_camel_tokens",
)
