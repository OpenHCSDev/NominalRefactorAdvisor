"""Fold a keyword bundle copied from one source at every construction into a factory."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from collections.abc import Sequence
from typing import cast

from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.audit.family import snake_case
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
from nominal_refactor_advisor.refactors.type_test_dispatch import DispatchKind
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ReceiverSpan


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
        self,
        source: str,
        class_text: str,
        factory: str,
        source_name: str,
        bundle: frozenset[str],
        required: frozenset[str],
    ) -> str:
        """`Class.factory(source, required...)`, or `replace(Class.factory(...), rest...)`,
        each kept keyword spelled as the source spells it."""

        entries = CallKeywords.of(self.call.keywords).entries
        spelled = {
            keyword.names[0] if keyword.names else "": ast.get_source_segment(source, keyword.node) or keyword.source()
            for keyword in entries
        }
        arguments = (source_name, *(spelled[name] for name in sorted(required)))
        rest = [
            text for name, text in spelled.items() if name not in bundle and name not in required
        ]
        call_text = ast.get_source_segment(source, self.call) or ""
        if "\n" not in call_text:
            built = f"{class_text}.{factory}({', '.join(arguments)})"
            return built if not rest else f"replace({built}, {', '.join(rest)})"
        line = source.splitlines()[self.call.lineno - 1]
        base = line[: len(line) - len(line.lstrip())]
        if not rest:
            return _wrapped(f"{class_text}.{factory}", arguments, base)
        return _wrapped("replace", (_wrapped(f"{class_text}.{factory}", arguments, base + "    "), *rest), base)

    def passes(self) -> frozenset[str]:
        """The fields the construction names by keyword."""

        return frozenset(keyword.name for keyword in CallKeywords.of(self.call.keywords).named)


LINE_WIDTH = 88


def _wrapped(callee: str, arguments: Sequence[str], base: str, suffix: str = "") -> str:
    """`callee(arguments)suffix` on one line when it fits beside `base`; otherwise one
    argument per line under `base` indentation, then `)suffix`."""

    flat = f"{callee}({', '.join(arguments)}){suffix}"
    if "\n" not in flat and len(base) + len(flat) <= LINE_WIDTH:
        return flat
    inner = base + "    "
    return (
        f"{callee}(\n"
        + "".join(f"{inner}{argument},\n" for argument in arguments)
        + f"{base}){suffix}"
    )


@dataclass(frozen=True, kw_only=True)
class FoldKeywordBundleOperation(RepositorySourceReprovedOperation):
    """Every construction of the target class that copies at least two `field=source.field`
    keywords from a source of one class becomes `Class.from_<source>(source)`, with any other
    keywords applied through `dataclasses.replace`; the factory is declared once on
    the class.

    A construction copying one field has no bundle and stays as written. Proved before
    writing: every folded construction's source is one class the checker names (the
    class `source_type` picks when sources differ), the bundle (the fields they all
    copy) has at least two fields, at least two constructions share it, the class is a dataclass whose other fields
    are keyword-only at every folded construction, and the factory name is free on the class. Fields without a default become keyword parameters of the factory."""

    source_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    factory_name: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")
    source_type: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")

    def parameter(self, source_type: str) -> str:
        """The factory's parameter: the source's own name, or, for a receiver such as
        `self`, the snake-case name of its class."""

        if self.source_name in {kind.receiver for kind in DispatchKind.__subclasses__()}:
            return snake_case(source_type.rpartition(".")[2].lstrip("_"))
        return self.source_name

    def factory(self, source_type: str) -> str:
        return self.factory_name or f"from_{self.parameter(source_type)}"

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        symbol = target.required_symbol(snapshot)
        source_type, constructions = self._chosen_group(
            snapshot, self._constructions(snapshot, symbol), symbol
        )
        bundle = frozenset.intersection(*(site.copied for site in constructions))
        if len(bundle) < 2:
            raise NeedsInput(
                f"Folding {symbol!r} needs at least two fields copied from a `{source_type}` "
                f"`{self.source_name}` at every such construction; they share {sorted(bundle)}",
                NeededInput.SOURCE_CHANGE,
            )
        required = self._required_fields(snapshot, target, symbol, bundle, self.factory(source_type))
        refused: list[ValueError] = []
        for site in constructions:
            if site.call.args or CallKeywords.of(site.call.keywords).entries != CallKeywords.of(site.call.keywords).named:
                refused.append(
                    NeedsInput(
                        f"Folding needs {site.where} to pass {symbol!r} keywords only",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
                continue
            unpassed = sorted(frozenset(required) - site.passes())
            if unpassed:
                refused.append(
                    NeedsInput(
                        f"Folding needs {site.where} to pass {', '.join(unpassed)}, which {symbol!r} requires",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
                continue
            source = snapshot.sources_by_file_path[site.parsed.file_path]
            span = SourceTextGeometry(source).node_line_span(SourceNodeSpan(site.statement, Include))
            text = "".join(source.splitlines(keepends=True)[span.start_line - 1 : span.end_line])
            call_text = ast.get_source_segment(source, site.call)
            if call_text is None or text.count(call_text) != 1:
                refused.append(
                    NeedsInput(
                        f"{site.where} needs its construction on lines of its own",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        NeedsInput.refuse_all(refused)
        edits: list[NominalSourceEdit] = [
            self._factory_edit(snapshot, target, source_type, bundle, required),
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
            assert call_text is not None
            replaced = text.replace(
                call_text,
                site.replacement(
                    source, ast.get_source_segment(source, site.call.func) or ast.unparse(site.call.func),
                    self.factory(source_type), self.source_name, bundle, frozenset(required),
                ),
            )
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=site.parsed.file_path,
                    start_line=span.start_line,
                    end_line=span.end_line,
                    replacement_lines=tuple(replaced.splitlines(keepends=True)),
                    rationale=self.rationale_text(
                        f"Build {target.qualname!r} from `{self.source_name}` through `{self.factory(source_type)}`."
                    ),
                )
            )
            if site.passes() - bundle - frozenset(required):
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
                if len(copied) < 2:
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

    def _chosen_group(
        self, snapshot: CodemodSourceSnapshot, sites: tuple[_Construction, ...], symbol: str
    ) -> tuple[str, tuple[_Construction, ...]]:
        """The constructions whose source is one class: the one `source_type` names, or
        the only class the sources are. Constructions over another class keep their
        keywords; each class would need its own factory."""

        groups: dict[str, list[_Construction]] = {}
        for site, name in zip(sites, self._source_types(snapshot, sites), strict=True):
            groups.setdefault(name, []).append(site)
        if self.source_type:
            chosen = groups.get(self.source_type)
            if chosen is None:
                raise NeedsInput(
                    f"Folding {symbol!r} finds no construction copying from a `{self.source_type}`; "
                    f"sources are {sorted(groups)}",
                    NeededInput.SOURCE_CHANGE,
                )
            name = self.source_type
        elif len(groups) == 1:
            name, chosen = next(iter(groups.items()))
        else:
            counts = ", ".join(f"{one} ({len(group)})" for one, group in sorted(groups.items()))
            raise NeedsInput(
                f"Folding {symbol!r} needs a source class to fold: `{self.source_name}` is {counts}",
                NeededInput.SOURCE_CHANGE,
            )
        if len(chosen) < 2:
            raise NeedsInput(
                f"Folding {symbol!r} needs at least two constructions copying from a `{name}`; found {len(chosen)}",
                NeededInput.SOURCE_CHANGE,
            )
        return name, tuple(chosen)

    def _source_types(
        self, snapshot: CodemodSourceSnapshot, sites: tuple[_Construction, ...]
    ) -> tuple[str, ...]:
        """The class each construction's source is, as the type checker names it."""

        reads = {
            ReceiverSpan.of(site.parsed.file_path, read.value): site
            for site in sites
            for read in AttributeAccess.within(site.source_reads(self.source_name))
        }
        answers = snapshot.type_checker.receiver_types(tuple(reads))
        named: dict[_Construction, set[tuple[str, ...]]] = {site: set() for site in sites}
        for span, site in reads.items():
            named[site].add(answers[span].inferred_instance_classes())
        unnamed = [site.where for site, classes in named.items() if len(classes) != 1 or len(next(iter(classes))) != 1]
        if unnamed:
            raise NeedsInput(
                f"Folding needs the type checker to name one class for `{self.source_name}` at {', '.join(unnamed)}",
                NeededInput.PROOF,
            )
        return tuple(next(iter(named[site]))[0] for site in sites)

    def _required_fields(
        self,
        snapshot: CodemodSourceSnapshot,
        target: ResolvedClassTarget,
        symbol: str,
        bundle: frozenset[str],
        factory: str,
    ) -> dict[str, str]:
        """The fields the bundle leaves out that have no default, each with its
        annotation: the factory takes them as keyword parameters. Proved here too:
        the class is a dataclass declaring the bundle, and the factory name is free."""

        indexed = snapshot.compact_class_index.classes_by_symbol.get(symbol)
        if indexed is None or not indexed.dataclass_declaration.fields:
            raise NeedsInput(f"Folding needs {symbol!r} to be a dataclass the index reads", NeededInput.PROOF)
        family = snapshot.required_class_family_index
        if factory in family.classes_by_symbol[symbol].member_binding_names:
            raise NeedsInput(f"Folding needs another factory name: {symbol!r} binds {factory!r}", NeededInput.SOURCE_CHANGE)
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
        required: dict[str, str] = {}
        for ancestor in (symbol, *family.ancestor_symbols(symbol)):
            declaration = family.classes_by_symbol.get(ancestor)
            if declaration is None:
                continue
            defaults = ClassFieldDefaults(snapshot, declaration.file_path, declaration.qualname)
            for name in defaults.without_default(frozenset(declared) - bundle):
                if declaration.file_path != target.file_path:
                    raise NeedsInput(
                        f"Folding needs {name!r}, a required field of {symbol!r}, declared in "
                        f"{target.file_path!r} to annotate the factory; it is declared in {declaration.file_path!r}",
                        NeededInput.SOURCE_CHANGE,
                    )
                required.setdefault(name, defaults.annotation_text[name])
        return required

    def _source_type_import(
        self, snapshot: CodemodSourceSnapshot, target: ResolvedClassTarget, source_type: str
    ) -> tuple[NominalSourceEdit, ...]:
        module, _dot, name = source_type.rpartition(".")
        table = ModuleSymbolTable.indexed(snapshot, target.file_path)
        here = snapshot.module_import_graph.required_module_name_for_file_path(target.file_path)
        bound = table.import_sources_by_name.get(name, "").strip()
        if module == here or bound == f"from {module} import {name}":
            return ()
        cycle = snapshot.module_import_graph.runtime_cycle_for_added_edge(here, module)
        if cycle is not None:
            raise NeedsInput(
                f"Folding needs `{name}` importable from {here!r} to annotate the factory; "
                f"importing it closes the runtime cycle {' -> '.join(cycle)}",
                NeededInput.SOURCE_CHANGE,
            )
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
        required: dict[str, str],
    ) -> NominalSourceEdit:
        source = snapshot.sources_by_file_path[target.file_path]
        span = SourceTextGeometry(source).node_line_span(SourceNodeSpan(target.node, Include))
        last = source.splitlines(keepends=True)[span.end_line - 1]
        indent = " " * (target.node.col_offset + 4)
        type_name = source_type.rpartition(".")[2]
        parameter = self.parameter(source_type)
        factory = self.factory(source_type)
        arguments = (
            *(f"{field}={parameter}.{field}" for field in sorted(bundle)),
            *(f"{field}={field}" for field in sorted(required)),
        )
        parameters = (
            "cls",
            f"{parameter}: {type_name}",
            *(("*",) if required else ()),
            *(f"{field}: {required[field]}" for field in sorted(required)),
        )
        method = (
            "\n",
            f"{indent}@classmethod\n",
            *f"{indent}{_wrapped(f'def {factory}', parameters, indent, ' -> Self:')}\n".splitlines(keepends=True),
            f'{indent}    """The fields this record copies from a `{type_name}`."""\n',
            "\n",
            *f"{indent}    return {_wrapped('cls', arguments, indent + '    ')}\n".splitlines(keepends=True),
        )
        return SourceSpanEdit.from_replacement_lines(
            file_path=target.file_path,
            start_line=span.end_line,
            end_line=span.end_line,
            replacement_lines=(last if last.endswith("\n") else f"{last}\n", *method),
            rationale=self.rationale_text(
                f"Declare `{factory}` once: the fields every construction copied from `{self.source_name}`."
            ),
        )
