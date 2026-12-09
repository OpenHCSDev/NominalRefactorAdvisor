"""Merge two twin classes into one.

Two classes of one module with the same bases in the same order, the same
decorators and class keywords, and the same own declarations (docstrings
aside) are one class written twice (paper1 Theorem 4.7: a copy is outside
supply). The class kept is the one more of the repository reads, the earlier
one on a tie, unless the caller names it. The other is deleted: its subclasses
rebase onto the kept class, and every read, import and export string of it
reads the kept class (the redirect proof `RedirectEmptySubclassOperation`
uses).

After the merge an `isinstance` or `issubclass` test against either class
answers for both; that is the point of the merge. A use whose answer depends
on the two staying distinct objects refuses, naming its site, and nothing is
written (Theorem 4.8: merge only when every answer agrees in every reachable
state): `type(x) is C`, a class used as a key, a read of the class's name, a
class created through registration (its own or an ancestor's
`__init_subclass__`, metaclass, class keywords, or any decorator but
`dataclass`, `final` and `total_ordering`), a pickling protocol or a pickling
import in a module that reads it, a stored record that can hold it, and a
string, comment or test spelling the deleted name.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule, statements_without_docstring
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.class_overlap import ClassOverlapMetrics
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanDeletion
from nominal_refactor_advisor.declaration_authority_rename import (
    DeclarationAuthorityRenameProof,
    DeclarationRedirectProof,
)
from nominal_refactor_advisor.false_distinction_observations import (
    MentioningSiblingTests,
    SiblingTestModules,
)
from nominal_refactor_advisor.foreign_family import (
    AttributeAccess,
    ClassDefinition,
    ImportFromStatement,
    ImportStatement,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import (
    ClassOverlapFindingRecipeSynthesizer,
    ClassReferenceSite,
    ClassReferenceSites,
)
from nominal_refactor_advisor.refactors.false_distinctions import ClassRedirectOperationABC
from nominal_refactor_advisor.stored_records import StoredRecords

IDENTITY_FREE_DECORATORS = frozenset(
    (
        "dataclass",
        "dataclasses.dataclass",
        "final",
        "typing.final",
        "total_ordering",
        "functools.total_ordering",
    )
)
"""Decorators that build the class from its body alone and register it nowhere."""

PICKLING_MODULES = frozenset(("pickle", "copyreg", "shelve", "dill", "cloudpickle", "joblib"))
"""Modules that write an instance's class by its qualified name."""

PICKLING_PROTOCOL = frozenset(
    (
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
    )
)

NAME_READS = frozenset(("__name__", "__qualname__", "__module__"))


@dataclass(frozen=True)
class TwinClasses:
    """Two top-level class statements of one module, compared as one class written twice."""

    kept: ClassDefinition
    dropped: ClassDefinition

    @staticmethod
    def dumps(nodes: list[ast.expr] | list[ast.keyword]) -> tuple[str, ...]:
        return tuple(ast.dump(node) for node in nodes)

    def differences(self) -> Iterator[str]:
        """Why the two are not twins: each header part or own declaration that differs."""

        kept, dropped = self.kept, self.dropped
        for part, kept_nodes, dropped_nodes in (
            ("bases", kept.bases, dropped.bases),
            ("class keywords", kept.keywords, dropped.keywords),
            ("decorators", kept.decorator_list, dropped.decorator_list),
        ):
            if self.dumps(kept_nodes) != self.dumps(dropped_nodes):
                yield (
                    f"`{kept.name}` (line {kept.lineno}) and `{dropped.name}` "
                    f"(line {dropped.lineno}) differ in their {part}"
                )
        kept_body = statements_without_docstring(kept.body)
        dropped_body = statements_without_docstring(dropped.body)
        kept_declarations = self.declarations(kept_body)
        dropped_declarations = self.declarations(dropped_body)
        if kept_declarations != dropped_declarations:
            differing = sorted(
                {name for name, _ in set(kept_declarations) ^ set(dropped_declarations)}
            ) or ["their order"]
            yield (
                f"`{kept.name}` and `{dropped.name}` declare different members: "
                + ", ".join(f"`{name}`" for name in differing)
            )

    @staticmethod
    def declarations(body: list[ast.stmt]) -> tuple[tuple[str, str], ...]:
        """The body's statements as (bound names, normal form): in order, or
        sorted when each statement binds names no other one does, so that
        declaring the same members in another order still matches."""

        named = tuple(
            (",".join(ModuleSymbolTable.bound_names_for_statement(statement)), ast.dump(statement))
            for statement in body
        )
        names = [name for name, _ in named]
        if all(names) and len(set(names)) == len(names):
            return tuple(sorted(named))
        return named

    def header_refusals(self) -> Iterator[str]:
        """A decorator that may register the class by its identity."""

        for decorator in self.kept.decorator_list:
            spelled = ast.unparse(decorator).partition("(")[0]
            if spelled not in IDENTITY_FREE_DECORATORS:
                yield (
                    f"line {decorator.lineno}: decorator `{spelled}` runs once per class "
                    "and may record each by identity"
                )


@dataclass(frozen=True)
class TwinIdentityUses:
    """Every use in the repository that tells the twins apart by more than a
    subclass test, read off one source state."""

    snapshot: CodemodSourceSnapshot
    kept_symbol: str
    dropped_symbol: str
    proof: DeclarationAuthorityRenameProof

    @property
    def index(self) -> CompactClassFamilyIndex:
        return self.snapshot.compact_class_index

    @property
    def symbols(self) -> frozenset[str]:
        return frozenset((self.kept_symbol, self.dropped_symbol))

    def refusals(self) -> Iterator[str]:
        yield from self.declared_identity()
        yield from self.read_identity()
        yield from self.name_reads()
        yield from self.rebased_orders()
        yield from self.pickling()

    def declared_identity(self) -> Iterator[str]:
        """Class creation that records each class: its own registration, metaclass
        or keywords, or a registering ancestor; and a pickling protocol."""

        for symbol in self.symbols:
            indexed = self.index.class_for(symbol)
            if indexed is None:
                continue
            for reason in indexed.declared_identity_reasons:
                yield f"{indexed.file_path}:{indexed.line} `{indexed.qualname}`: {reason}"
            for ancestor_symbol in (symbol, *self.index.ancestor_symbols(symbol)):
                ancestor = self.index.class_for(ancestor_symbol)
                if ancestor is None:
                    continue
                if ancestor_symbol != symbol and "__init_subclass__" in ancestor.method_names:
                    yield (
                        f"{ancestor.file_path}:{ancestor.line} `{ancestor.qualname}` declares "
                        "`__init_subclass__`, which runs once per class: merging changes what "
                        "it records"
                    )
                for method in sorted(PICKLING_PROTOCOL.intersection(ancestor.method_names)):
                    yield (
                        f"{ancestor.file_path}:{ancestor.line} `{ancestor.qualname}.{method}` "
                        "pickles instances by their class"
                    )

    def sites(self) -> tuple[ClassReferenceSite, ...]:
        return ClassReferenceSites(self.snapshot, self.symbols).sites

    def read_identity(self) -> Iterator[str]:
        """`type(x) is C` and a class used as a key; `isinstance` and class
        patterns answer for both twins once merged, as intended."""

        for site in self.sites():
            if site.role.tells_twins_apart(site.parent):
                yield (
                    f"{site.location} reads `{ast.unparse(site.node)}` as a {site.role.value} "
                    "that tells the twins apart (an exact-class test or a key)"
                )

    def name_reads(self) -> Iterator[str]:
        """`C.__name__`, `C.__qualname__`, `C.__module__`: the class's name as a value."""

        names = frozenset(symbol.rpartition(".")[2] for symbol in self.symbols)
        for parsed_module in self.snapshot.parsed_modules:
            if not any(name in parsed_module.source for name in names):
                continue
            resolver = self.snapshot.class_reference_resolver_for_module(
                parsed_module
            ).reference_resolution
            index = parsed_module.syntax_index
            for access in AttributeAccess.within(
                index.depth_first_nodes[position]
                for position in index.node_indices_by_type.get(ast.Attribute, ())
            ):
                if access.attr in NAME_READS and resolver.symbol_for_node(access.value) in self.symbols:
                    yield (
                        f"{parsed_module.file_path}:{access.value.lineno} reads "
                        f"`{ast.unparse(access.value)}.{access.attr}`: the class's name as a value"
                    )

    def rebased_orders(self) -> Iterator[str]:
        """A class listing the deleted twin as a base beside the kept one or a
        subclass of it: the rebase would repeat a base or break C3."""

        for site in self.sites():
            if not site.is_base or site.symbol != self.dropped_symbol:
                continue
            resolver = self.snapshot.class_reference_resolver_for_module(
                site.source.parsed_module
            ).reference_resolution
            ancestors = site.source.parsed_module.syntax_index.parent_index.ancestors(site.node)
            for header in tuple(ClassDefinition.within(ancestors))[:1]:
                resolved = (
                    (base, symbol)
                    for base in header.bases
                    if (symbol := resolver.symbol_for_node(base)) is not None
                )
                for base, symbol in resolved:
                    if self.repeats_kept(symbol):
                        yield (
                            f"{site.location} `{header.name}` lists `{ast.unparse(base)}` "
                            f"beside `{ast.unparse(site.node)}`: rebasing would repeat "
                            f"`{self.kept_symbol}` in its bases"
                        )

    def repeats_kept(self, base_symbol: str) -> bool:
        """Whether a base beside the deleted twin is the kept twin or below it."""

        return base_symbol != self.dropped_symbol and (
            base_symbol == self.kept_symbol
            or self.kept_symbol in self.index.ancestor_symbols(base_symbol)
        )

    def pickling(self) -> Iterator[str]:
        """A module reading the deleted twin that imports a pickler: an instance
        written there names the class a later read can no longer find."""

        for module_proof in self.proof.modules:
            yield from self.pickler_imports(module_proof.module)

    @staticmethod
    def pickler_imports(parsed_module: ParsedModule) -> Iterator[str]:
        nodes = parsed_module.syntax_index.depth_first_nodes
        for statement in ImportStatement.within(nodes):
            for alias in statement.names:
                if alias.name.partition(".")[0] in PICKLING_MODULES:
                    yield (
                        f"{parsed_module.file_path}:{statement.lineno} imports `{alias.name}`, "
                        "which writes instances by their class's qualified name"
                    )
        for from_statement in ImportFromStatement.within(nodes):
            module_name = from_statement.module or ""
            if from_statement.level == 0 and module_name.partition(".")[0] in PICKLING_MODULES:
                yield (
                    f"{parsed_module.file_path}:{from_statement.lineno} imports from "
                    f"`{module_name}`, which writes instances by their class's qualified name"
                )


@dataclass(frozen=True, kw_only=True)
class MergeTwinClassesOperation(ClassRedirectOperationABC):
    """Delete the target class, a twin of `kept` in its module, and point every
    read, subclass, import and export of it at `kept`."""

    kept: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    @classmethod
    def between(
        cls,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        first: str,
        second: str,
        *,
        keep: str = "",
        rationale: str = "",
    ) -> MergeTwinClassesOperation:
        """The merge of two classes of `file_path`, keeping `keep` when named, else
        the one more reads name, else the one declared first."""

        if first == second:
            raise NeedsInput("a merge needs two distinct classes", NeededInput.SOURCE_CHANGE)
        if keep and keep not in (first, second):
            raise NeedsInput(
                f"--keep `{keep}` is neither `{first}` nor `{second}`", NeededInput.OWNER_PICK
            )
        index = snapshot.compact_class_index
        found = {
            name: index.symbol_for(file_path=file_path, qualname=name) for name in (first, second)
        }
        symbols = {name: symbol for name, symbol in found.items() if symbol is not None}
        missing = [name for name in (first, second) if name not in symbols]
        if missing:
            raise NeedsInput(
                f"{file_path} declares no top-level class "
                + ", ".join(f"`{name}`" for name in missing),
                NeededInput.SOURCE_CHANGE,
            )
        if not keep:
            reads = Counter(
                site.symbol
                for site in ClassReferenceSites(snapshot, frozenset(symbols.values())).sites
            )
            lines = {
                name: indexed.line
                for name, symbol in symbols.items()
                if (indexed := index.class_for(symbol)) is not None
            }
            keep = min(
                (first, second),
                key=lambda name: (-reads[symbols[name]], lines.get(name, 0)),
            )
        dropped = second if keep == first else first
        return cls(
            target=SourceRewriteTarget.for_symbol(file_path, dropped),
            kept=keep,
            rationale=rationale,
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        module = snapshot.module_nodes_by_file_path[target.file_path]
        dropped = next(
            (
                statement
                for statement in ClassDefinition.within(
                    statement for statement in module.body if statement is node
                )
            ),
            None,
        )
        kept = next(
            (
                statement
                for statement in ClassDefinition.within(module.body)
                if statement.name == self.kept
            ),
            None,
        )
        if dropped is None or kept is None:
            raise NeedsInput(
                f"{target.file_path} needs `{target.qualname}` and `{self.kept}` as top-level "
                "classes; twins in two modules merge once one moves beside the other "
                "(`nra codemod move`/`extract`)",
                NeededInput.SOURCE_CHANGE,
            )
        twins = TwinClasses(kept=kept, dropped=dropped)
        differences = tuple(twins.differences())
        if differences:
            raise NeedsInput("not twins: " + "; ".join(differences), NeededInput.SOURCE_CHANGE)
        index = snapshot.compact_class_index
        kept_symbol = index.symbol_for(file_path=target.file_path, qualname=kept.name)
        dropped_symbol = index.symbol_for(file_path=target.file_path, qualname=dropped.name)
        if kept_symbol is None or dropped_symbol is None:
            raise NeedsInput(
                f"{target.file_path}: the class index holds no `{kept.name}` or `{dropped.name}`",
                NeededInput.PROOF,
            )
        StoredRecords.of(snapshot, target.file_path).require_unstored(
            frozenset((dropped_symbol, *index.ancestor_symbols(dropped_symbol))),
            f"`{dropped.name}`",
        )
        proof = DeclarationRedirectProof.require_redirect(
            snapshot.parsed_modules, target, node, bound_name=kept.name
        )
        tests = SiblingTestModules.beside(
            snapshot.module_set,
            test_filter=MentioningSiblingTests.for_names(frozenset((dropped.name,))),
        )
        refusals = (
            *(f"{target.file_path}:{refusal}" for refusal in twins.header_refusals()),
            *TwinIdentityUses(snapshot, kept_symbol, dropped_symbol, proof).refusals(),
            *self.test_refusals(tests, dropped.name),
        )
        if refusals:
            raise NeedsInput(
                f"`{kept.name}` and `{dropped.name}` are told apart: "
                + "; ".join(dict.fromkeys(refusals)),
                NeededInput.SOURCE_CHANGE,
            )
        rationale = self.rationale or (
            f"Merge `{dropped.name}` into its twin `{kept.name}`: same bases, "
            "decorators, keywords and members."
        )
        return (
            SourceSpanDeletion.for_statement(snapshot, target, rationale=rationale),
            *(
                edit
                for module_proof in proof.modules
                for edit in self.module_edits(module_proof, kept.name, rationale)
            ),
        )


class TwinClassMergeFindingRecipeSynthesizer(ClassOverlapFindingRecipeSynthesizer):
    """A duplicate class whose verdict ladder deletes and redirects merges the
    twins when no use tells them apart beyond a subclass test; any other verdict,
    or a merge that refuses, keeps the overlap's own recipe."""

    @staticmethod
    def preferred_operations(
        metrics: ClassOverlapMetrics, context: CodemodSelectorContext
    ) -> Iterator[RepositorySourceReprovedOperation]:
        snapshot = context.execution_snapshot()
        verdicts = snapshot.class_overlap_verdicts
        pair = frozenset((metrics.owner_symbol, *metrics.restating_symbols))
        merged = any(
            candidate.move.merges_twins
            and frozenset((candidate.owner.symbol, *candidate.restating_symbols)) == pair
            for candidate in verdicts.candidates_touching(pair)
        )
        twins = tuple(
            indexed
            for symbol in sorted(pair)
            if (indexed := verdicts.class_index.class_for(symbol)) is not None
        )
        for first, second in zip(twins[:1], twins[1:]):
            if not merged or first.file_path != second.file_path:
                continue
            try:
                operation = MergeTwinClassesOperation.between(
                    snapshot, first.file_path, first.qualname, second.qualname
                )
                operation.source_edits(context)
            except NeedsInput:
                continue
            yield operation


__all__ = (
    "MergeTwinClassesOperation",
    "TwinClassMergeFindingRecipeSynthesizer",
    "TwinClasses",
    "TwinIdentityUses",
)
