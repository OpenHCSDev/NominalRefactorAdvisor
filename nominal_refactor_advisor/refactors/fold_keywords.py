"""Fold a keyword bundle copied from one source at every construction into a factory."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cached_property
from typing import cast

from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceNodeSpan,
    SourceSpanEdit,
    SourceTextGeometry,
)
from nominal_refactor_advisor.foreign_family import AttributeAccess, Statement
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.refactors.field_defaults import ClassFieldDefaults
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import InferredReceiverType, ReceiverSpan


@dataclass(frozen=True)
class _Construction:
    """One call that constructs the class, with the keywords it copies from the source."""

    parsed: ParsedModule
    call: ast.Call
    copied: frozenset[str]

    @property
    def statement(self) -> ast.stmt:
        """The statement the construction is part of."""

        parents = self.parsed.fact(ModuleNodeIndex).parents
        ancestors: list[ast.AST] = [self.call]
        while (parent := parents.get(ancestors[-1])) is not None:
            ancestors.append(parent)
        statement = next(Statement.within(ancestors), None)
        if statement is None:
            raise ValueError(f"{self.where} is not inside a statement")
        return cast(ast.stmt, statement)

    @property
    def where(self) -> str:
        return f"{self.parsed.file_path}:{self.call.lineno}"

    def source_reads(self, source_name: str) -> tuple[ast.expr, ...]:
        """The `source.field` values of the copied keywords."""

        return tuple(
            keyword.value
            for keyword in CallKeywords.of(self.call.keywords).named
            if keyword.name in self.copied
        )

    def replacement(
        self, source: str, class_text: str, factory: str, source_name: str, bundle: frozenset[str]
    ) -> str:
        """`Class.factory(source)`, or `replace(Class.factory(source), rest...)`,
        each kept keyword spelled as the source spells it."""

        built = f"{class_text}.{factory}({source_name})"
        rest = [
            ast.get_source_segment(source, keyword.node) or keyword.source()
            for keyword in CallKeywords.of(self.call.keywords).entries
            if not keyword.names or keyword.names[0] not in bundle
        ]
        return built if not rest else f"replace({built}, {', '.join(rest)})"


@dataclass(frozen=True, kw_only=True)
class FoldKeywordBundleOperation(RepositorySourceReprovedOperation):
    """Every construction of the target class that copies the same `field=source.field`
    keywords from one source becomes `Class.from_<source>(source)`, with any other
    keywords applied through `dataclasses.replace`; the factory is declared once on
    the class.

    Proved before writing: the bundle (the fields every such construction copies) has
    at least two fields, at least two constructions share it, every construction's
    source has one type the checker names, the class is a dataclass whose other fields
    all have defaults, and the factory name is free on the class."""

    source_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    factory_name: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")

    @cached_property
    def factory(self) -> str:
        return self.factory_name or f"from_{self.source_name}"

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        symbol = target.required_symbol(snapshot)
        constructions = self._constructions(snapshot, symbol)
        bundle = frozenset.intersection(*(site.copied for site in constructions))
        if len(bundle) < 2:
            raise NeedsInput(
                f"Folding {symbol!r} needs at least two fields copied from `{self.source_name}` "
                f"at every construction that copies any; they share {sorted(bundle)}",
                NeededInput.SOURCE_CHANGE,
            )
        source_type = self._source_type(snapshot, constructions)
        self._require_defaults_and_free_name(snapshot, target, symbol, bundle)
        edits: list[NominalSourceEdit] = [
            self._factory_edit(snapshot, target, source_type, bundle),
            *self.required_import_mutations(
                target.file_path,
                import_source="from typing import Self",
                default_rationale="The factory returns `Self`.",
            ),
            *self._source_type_import(snapshot, target, source_type),
        ]
        for site in constructions:
            source = snapshot.sources_by_file_path[site.parsed.file_path]
            span = SourceTextGeometry(source).node_line_span(SourceNodeSpan(site.statement, Include))
            lines = source.splitlines(keepends=True)[span.start_line - 1 : span.end_line]
            text = "".join(lines)
            call_text = ast.get_source_segment(source, site.call)
            if call_text is None or text.count(call_text) != 1:
                raise NeedsInput(f"{site.where} needs its construction on lines of its own", NeededInput.SOURCE_CHANGE)
            replaced = text.replace(
                call_text,
                site.replacement(
                    source, ast.get_source_segment(source, site.call.func) or ast.unparse(site.call.func),
                    self.factory, self.source_name, bundle,
                ),
            )
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=site.parsed.file_path,
                    start_line=span.start_line,
                    end_line=span.end_line,
                    replacement_lines=tuple(replaced.splitlines(keepends=True)),
                    rationale=self.rationale_text(
                        f"Build {target.qualname!r} from `{self.source_name}` through `{self.factory}`."
                    ),
                )
            )
            if site.copied != bundle or len(CallKeywords.of(site.call.keywords).entries) != len(bundle):
                edits.extend(
                    self.required_import_mutations(
                        site.parsed.file_path,
                        import_source="from dataclasses import replace",
                        default_rationale="`replace` applies the keywords the bundle does not carry.",
                    )
                )
        return tuple(edits)

    def _constructions(self, snapshot: CodemodSourceSnapshot, symbol: str) -> tuple[_Construction, ...]:
        proof = snapshot.module_binding_proof
        found: list[_Construction] = []
        for parsed in snapshot.parsed_modules:
            for _index, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call):
                copied = frozenset(
                    keyword.name
                    for keyword in CallKeywords.of(call.keywords).named
                    if ExpressionReference.decoded(keyword.value).attribute_chain
                    == (self.source_name, keyword.name)
                )
                if not copied:
                    continue
                witness = proof.reference_or_builtin_witness_at(parsed, call.func, line=call.lineno)
                if witness is not None and witness.qualified_name == symbol:
                    found.append(_Construction(parsed, call, copied))
        if len(found) < 2:
            raise NeedsInput(
                f"Folding {symbol!r} needs at least two constructions copying fields from "
                f"`{self.source_name}`; found {len(found)}",
                NeededInput.SOURCE_CHANGE,
            )
        return tuple(found)

    def _source_type(self, snapshot: CodemodSourceSnapshot, constructions: tuple[_Construction, ...]) -> str:
        """The one class every construction's source is, as the type checker names it."""

        spans = {
            ReceiverSpan.of(site.parsed.file_path, read.value): site
            for site in constructions
            for read in AttributeAccess.within(site.source_reads(self.source_name))
        }
        answers = snapshot.type_checker.receiver_types(tuple(spans))
        classes = {
            answer.classes
            for answer in answers.values()
            if isinstance(answer, InferredReceiverType) and answer.instances
        }
        named = {one for answer in classes for one in answer} if len(answers) == len(spans) else set()
        if len(classes) != 1 or len(named) != 1:
            raise NeedsInput(
                f"Folding needs `{self.source_name}` to be one class at every construction; "
                f"the type checker gives {sorted(classes)}",
                NeededInput.PROOF,
            )
        return next(iter(classes))[0]

    def _require_defaults_and_free_name(
        self,
        snapshot: CodemodSourceSnapshot,
        target: ResolvedClassTarget,
        symbol: str,
        bundle: frozenset[str],
    ) -> None:
        indexed = snapshot.compact_class_index.classes_by_symbol.get(symbol)
        if indexed is None or not indexed.dataclass_declaration.fields:
            raise NeedsInput(f"Folding needs {symbol!r} to be a dataclass the index reads", NeededInput.PROOF)
        family = snapshot.required_class_family_index
        if self.factory in family.classes_by_symbol[symbol].member_binding_names:
            raise NeedsInput(f"Folding needs another factory name: {symbol!r} binds {self.factory!r}", NeededInput.SOURCE_CHANGE)
        declared = {
            field.name
            for ancestor in (symbol, *family.ancestor_symbols(symbol))
            if (compact := snapshot.compact_class_index.classes_by_symbol.get(ancestor)) is not None
            for field in compact.dataclass_declaration.fields
        }
        missing = sorted(bundle - declared)
        if missing:
            raise NeedsInput(
                f"Folding needs {', '.join(missing)} declared as fields of {symbol!r}",
                NeededInput.PROOF,
            )
        required = sorted(
            name
            for ancestor in (symbol, *family.ancestor_symbols(symbol))
            if (declaration := family.classes_by_symbol.get(ancestor)) is not None
            for name in ClassFieldDefaults(snapshot, declaration.file_path, declaration.qualname).without_default(
                frozenset(declared) - bundle
            )
        )
        if required:
            raise NeedsInput(
                f"Folding needs every field the bundle leaves out to have a default; "
                f"{', '.join(required)} of {symbol!r} have none",
                NeededInput.SOURCE_CHANGE,
            )

    def _source_type_import(
        self, snapshot: CodemodSourceSnapshot, target: ResolvedClassTarget, source_type: str
    ) -> tuple[NominalSourceEdit, ...]:
        module, _dot, name = source_type.rpartition(".")
        table = ModuleSymbolTable.indexed(snapshot, target.file_path)
        here = snapshot.module_import_graph.required_module_name_for_file_path(target.file_path)
        bound = table.import_sources_by_name.get(name, "").strip()
        if module == here or bound == f"from {module} import {name}":
            return ()
        if table.binding_statements(name) or name in table.import_sources_by_name:
            raise NeedsInput(
                f"Folding needs the name {name!r} free in {target.file_path!r} to annotate the factory",
                NeededInput.SOURCE_CHANGE,
            )
        return tuple(
            self.required_import_mutations(
                target.file_path,
                import_source=f"from {module} import {name}",
                default_rationale=f"The factory takes a `{name}`.",
            )
        )

    def _factory_edit(
        self,
        snapshot: CodemodSourceSnapshot,
        target: ResolvedClassTarget,
        source_type: str,
        bundle: frozenset[str],
    ) -> NominalSourceEdit:
        source = snapshot.sources_by_file_path[target.file_path]
        span = SourceTextGeometry(source).node_line_span(SourceNodeSpan(target.node, Include))
        last = source.splitlines(keepends=True)[span.end_line - 1]
        indent = " " * (target.node.col_offset + 4)
        type_name = source_type.rpartition(".")[2]
        arguments = ", ".join(f"{field}={self.source_name}.{field}" for field in sorted(bundle))
        method = (
            "\n",
            f"{indent}@classmethod\n",
            f"{indent}def {self.factory}(cls, {self.source_name}: {type_name}) -> Self:\n",
            f'{indent}    """The fields this record copies from `{self.source_name}`."""\n',
            "\n",
            f"{indent}    return cls({arguments})\n",
        )
        return SourceSpanEdit.from_replacement_lines(
            file_path=target.file_path,
            start_line=span.end_line,
            end_line=span.end_line,
            replacement_lines=(last if last.endswith("\n") else f"{last}\n", *method),
            rationale=self.rationale_text(
                f"Declare `{self.factory}` once: the fields every construction copied from `{self.source_name}`."
            ),
        )
