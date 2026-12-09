from __future__ import annotations

import ast
import builtins
from collections.abc import Mapping
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    PythonSourcePathPolicy,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.ast_projection import CallKeyword, CallKeywords
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.refactors.class_member_authority import (
    ClassDeclarationPromotionStatement,
    _class_base_source_names,
)
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadRecordArrayValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.stored_records import StoredRecords
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredField,
    AnsweredMethod,
    TypedReceiver,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import (
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceNodeSpan,
    SourceTargetEditor,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY


@dataclass(frozen=True)
class ClassDeclarationPromotionClass:
    """Class-level safety checks for declaration promotion."""

    node: ast.ClassDef

    @property
    def is_enum_class(self) -> bool:
        return PYTHON_ENUM_BASE_AUTHORITY.matches_any(
            _class_base_source_names(self.node)
        )


@dataclass(frozen=True)
class CarrierFieldDeclaration:
    """One annotated field declaration to be owned by a generated carrier."""

    source: str

    @property
    def field_name(self) -> str:
        field_statement = self.parsed_field_statement
        if not isinstance(field_statement, ast.AnnAssign):
            raise ValueError(
                "Carrier collapse requires annotated field declarations; "
                f"got {self.source!r}"
            )
        field_name = ClassDeclarationPromotionStatement(field_statement).name
        if field_name is None:
            raise ValueError(
                f"Carrier field declaration has no field name: {self.source!r}"
            )
        return field_name

    @property
    def parsed_field_statement(self) -> ast.stmt:
        module = ast.parse(self.probe_class_source, filename="<carrier-field>")
        if len(module.body) != 1 or not isinstance(module.body[0], ast.ClassDef):
            raise ValueError(f"Invalid carrier field declaration: {self.source!r}")
        body = module.body[0].body
        if len(body) != 1:
            raise ValueError(
                "Carrier field declaration must parse to one class-body statement: "
                f"{self.source!r}"
            )
        return body[0]

    @property
    def probe_class_source(self) -> str:
        return f"class _CarrierFieldProbe:\n{''.join(self.indented_lines)}"

    @property
    def indented_lines(self) -> tuple[str, ...]:
        source_lines = SourceTargetEditor.source_lines(self.source.strip())
        if not source_lines:
            raise ValueError("Carrier field declaration must not be empty")
        return tuple(
            f"    {line.lstrip()}" if line.strip() else line for line in source_lines
        )


@dataclass(frozen=True)
class CarrierFieldProjection(CodemodPayloadRecord):
    """One explicit primitive-field to carrier-attribute relation."""

    source_field: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    carrier_attribute: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        if not self.source_field.isidentifier():
            raise ValueError(
                f"Carrier source field must be an identifier: {self.source_field!r}"
            )
        if not self.carrier_attribute.isidentifier():
            raise ValueError(
                "Carrier projection attribute must be an identifier: "
                f"{self.carrier_attribute!r}"
            )


@dataclass(frozen=True, kw_only=True)
class ReplaceFieldsWithCarrierOperation(RepositorySourceReprovedOperation):
    """Replace projected primitive fields with one existing carrier field."""

    field_projections: tuple[CarrierFieldProjection, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(CarrierFieldProjection)
    )
    carrier_field_declaration: str = codemod_payload_field(
        RequiredStringPayloadValueCodec()
    )

    @property
    def carrier_field(self) -> CarrierFieldDeclaration:
        return CarrierFieldDeclaration(self.carrier_field_declaration)

    @property
    def carrier_field_name(self) -> str:
        return self.carrier_field.field_name

    @property
    def field_projection_map(self) -> Mapping[str, str]:
        if not self.field_projections:
            raise ValueError("Field carrier replacement requires field projections")
        projections = UniqueIdentityIndexAuthority.declaration_multiplicity_by_handle(
            self.field_projections,
            lambda projection: projection.source_field,
        )
        if projections.ambiguous_handles:
            raise ValueError(
                "Carrier source fields have multiple projections: "
                f"{tuple(sorted(projections.ambiguous_handles))!r}"
            )
        return {
            source_field: projection.carrier_attribute
            for source_field, projection in (
                projections.unambiguous_declarations_by_handle.items()
            )
        }

    def source_edits_from_snapshot(
        self,
        context: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        """Every construction of the class, in any module, passes the projected
        fields off one carrier value and becomes `carrier=value`; every read of a
        projected field on a receiver typed to the class becomes a read through
        the carrier. A construction or a read this proof cannot rewrite refuses."""

        _target_identifier, target, class_node = self.target_node_from_context(context)
        if not isinstance(class_node, ast.ClassDef):
            raise ValueError("Field carrier replacement requires a class target")
        target_class = ResolvedClassTarget.from_digest(target, class_node)
        target_symbol = target_class.required_symbol(context)
        descendants = context.required_class_family_index.descendant_symbols(target_symbol)
        if descendants:
            projected = frozenset(self.field_projection_map)
            compact_index = context.compact_class_index
            declaring_descendants = tuple(
                symbol
                for symbol in descendants
                if (cls := compact_index.classes_by_symbol.get(symbol)) is not None
                and projected & cls.direct_declared_member_names
            )
            if declaring_descendants:
                raise NeedsInput(
                    f"`{target.qualname}` has descendants declaring projected fields: "
                    f"{sorted(declaring_descendants)!r}", NeededInput.SOURCE_CHANGE
                )
        declarations = {
            self.field_name_for_statement(statement): statement
            for statement in class_node.body
            if self.field_name_for_statement(statement) in self.field_projection_map
        }
        fields = tuple(
            AnsweredField(context, target_class, declarations[name])
            for name in self.field_projection_map
            if name in declarations
        )
        missing = sorted(frozenset(self.field_projection_map) - frozenset(declarations))
        if missing:
            raise NeedsInput(
                f"`{target.qualname}` does not directly declare projected field(s) {missing!r} "
                "(inherited base fields stay required on construction)",
                NeededInput.SOURCE_CHANGE,
            )
        rationale = self.rationale or (
            f"Replace projected fields on {target.qualname!r} with carrier "
            f"field {self.carrier_field_name!r}."
        )
        carrier_symbol, carrier_import_edit = self.resolve_carrier_and_import(
            context, fields[0], target.file_path, target_symbol, rationale
        )
        self.require_not_stored(context, target_class)
        geometries: dict[str, SourceTextGeometry] = {}

        def geometry(file_path: str) -> SourceTextGeometry:
            return geometries.setdefault(
                file_path, SourceTextGeometry(context.sources_by_file_path[file_path])
            )

        family_symbols = frozenset((target_symbol, *descendants))
        family_file_paths = frozenset(
            cls.file_path
            for sym in family_symbols
            if (cls := context.compact_class_index.classes_by_symbol.get(sym)) is not None
        )
        family_class_nodes: dict[str, frozenset[int]] = {}
        for sym in family_symbols:
            cls = context.compact_class_index.classes_by_symbol.get(sym)
            if cls is None:
                continue
            resolved_cls = ResolvedClassTarget.from_rewrite_target(
                context,
                SourceRewriteTarget(file_path=cls.file_path, qualname=cls.qualname),
            )
            existing = family_class_nodes.get(cls.file_path, frozenset())
            family_class_nodes[cls.file_path] = existing | frozenset((id(resolved_cls.node),))

        replacements: dict[str, list[SourceTextSpanReplacement]] = {
            target.file_path: list(self.class_field_replacements(class_node, geometry(target.file_path)))
        }
        carrier_receivers: list[TypedReceiver] = []
        for parsed in context.parsed_modules:
            in_family_file = parsed.file_path in family_file_paths
            if not in_family_file and class_node.name not in parsed.source:
                continue
            parents = parsed.fact(ModuleNodeIndex).parents
            own_class_ids = family_class_nodes.get(parsed.file_path, frozenset())
            for call in (node for node in ast.walk(parsed.module) if isinstance(node, ast.Call)):
                is_target_call = (
                    fields[0].class_symbol(parsed.file_path, call.func, parents) == target_symbol
                    or (
                        bool(own_class_ids)
                        and self._is_own_class_construction(call, parents, own_class_ids)
                    )
                )
                if not is_target_call:
                    continue
                call_replacements, carrier_attr = self.construction_replacements(
                    call, geometry(parsed.file_path), parsed.file_path
                )
                replacements.setdefault(parsed.file_path, []).extend(call_replacements)
                carrier_receivers.append(
                    TypedReceiver(
                        parsed=parsed,
                        expression=carrier_attr.value,
                        anchor=carrier_attr,
                        where=f"{parsed.file_path}:{call.lineno}",
                        site=None,
                    )
                )
        if carrier_symbol is not None and carrier_receivers:
            self.require_carrier_receivers_typed(context, carrier_symbol, carrier_receivers)
        reached = fields[0].reaching([reference for field in fields for reference in field.references()])
        for field in fields:
            for use in field.answered_uses(
                [(receiver, binding) for receiver, binding in reached if receiver.site.attribute.attr == field.name]
            ):
                if not isinstance(use.attribute.ctx, ast.Load):
                    raise NeedsInput(f"{use.where} writes the projected field {field.name!r}", NeededInput.SOURCE_CHANGE)
                start, end = geometry(use.file_path).required_node_offsets(use.attribute)
                replacements.setdefault(use.file_path, []).append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start,
                        end_offset=end,
                        replacement_source=(
                            f"{ast.unparse(use.attribute.value)}.{self.carrier_field_name}."
                            f"{self.field_projection_map[field.name]}"
                        ),
                    )
                )
        edits: list[NominalSourceEdit] = []
        if carrier_import_edit is not None:
            edits.append(carrier_import_edit)
        edits.extend(
            edit
            for file_path, file_replacements in replacements.items()
            for edit in geometry(file_path).physical_edits(
                file_path=file_path,
                replacements=tuple(file_replacements),
                rationale=rationale,
            )
        )
        return tuple(edits)

    @staticmethod
    def _is_own_class_construction(
        call: ast.Call,
        parents: Mapping[ast.AST, ast.AST],
        own_class_ids: frozenset[int],
    ) -> bool:
        """True when `call` constructs an enclosing target/descendant class via `cls(...)`,
        `type(self)(...)`, or `self.__class__(...)`."""

        cursor: ast.AST | None = parents.get(call)
        enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        while cursor is not None:
            if isinstance(cursor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                enclosing_fn = cursor
                break
            if isinstance(cursor, (ast.ClassDef, ast.Lambda, ast.Module)):
                return False
            cursor = parents.get(cursor)
        if enclosing_fn is None or not enclosing_fn.args.args:
            return False
        fn_parent = parents.get(enclosing_fn)
        if not isinstance(fn_parent, ast.ClassDef) or id(fn_parent) not in own_class_ids:
            return False
        first_param = enclosing_fn.args.args[0].arg
        is_classmethod = any(
            isinstance(dec, ast.Name) and dec.id == "classmethod"
            for dec in enclosing_fn.decorator_list
        )
        is_staticmethod = any(
            isinstance(dec, ast.Name) and dec.id == "staticmethod"
            for dec in enclosing_fn.decorator_list
        )
        if is_classmethod:
            return isinstance(call.func, ast.Name) and call.func.id == first_param
        if is_staticmethod:
            return False
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "__class__"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == first_param
        ):
            return True
        return (
            isinstance(call.func, ast.Call)
            and isinstance(call.func.func, ast.Name)
            and call.func.func.id == "type"
            and len(call.func.args) == 1
            and isinstance(call.func.args[0], ast.Name)
            and call.func.args[0].id == first_param
        )

    def require_not_stored(self, context: CodemodSourceSnapshot, target: ResolvedClassTarget) -> None:
        """Rows that keep a stored class's values (`StoredRecords`: below a root the
        repository declares in ``durable-bases``, or held by a stored field) keep
        their old keys, so holding the carrier is a data migration this move does not
        carry. A live reply needs no declaration: its typed readers move with it, or
        the move refuses."""

        symbol = target.required_symbol(context)
        if symbol in StoredRecords.of(context, target.file_path).records:
            moved = ", ".join(
                f"{name} -> {self.carrier_field_name}.{attribute}"
                for name, attribute in self.field_projection_map.items()
            )
            raise NeedsInput(
                f"`{symbol}`'s values are already stored: holding the carrier moves its "
                f"keys ({moved}), a migration this move does not carry", NeededInput.OPERATION
            )

    def resolve_carrier_and_import(
        self,
        context: CodemodSourceSnapshot,
        field: AnsweredField,
        file_path: str,
        target_symbol: str,
        rationale: str,
    ) -> tuple[str | None, ModuleImportMutation | None]:
        """Resolve the declared carrier annotation in `file_path`, emit a cross-module
        import when needed and acyclic, and prove the carrier class is concrete."""

        declaration = self.carrier_field.parsed_field_statement
        assert isinstance(declaration, ast.AnnAssign)
        annotation = declaration.annotation
        if not isinstance(annotation, ast.Name):
            return None, None
        carrier_name = annotation.id
        binding = field.named_class(
            file_path, carrier_name, (context.module_nodes_by_file_path[file_path],)
        )
        import_edit: ModuleImportMutation | None = None
        if binding is not None:
            carrier_symbol = binding.symbol
        elif hasattr(builtins, carrier_name):
            return None, None
        else:
            candidates = context.compact_class_index.symbols_by_simple_name.get(carrier_name, ())
            if len(candidates) != 1:
                raise NeedsInput(
                    f"carrier type `{carrier_name}` is not bound in `{file_path}` and does not "
                    "resolve to one unique scanned class",
                    NeededInput.SOURCE_CHANGE,
                )
            carrier_symbol = candidates[0]
            carrier_cls = context.compact_class_index.classes_by_symbol[carrier_symbol]
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                carrier_cls.file_path, file_path
            ):
                raise NeedsInput(
                    f"test-module carrier `{carrier_name}` cannot be imported into production "
                    f"module `{file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )
            if context.module_import_graph.import_would_create_cycle(
                importing_file_path=file_path,
                imported_file_path=carrier_cls.file_path,
            ):
                raise NeedsInput(
                    f"importing carrier `{carrier_name}` from `{carrier_cls.file_path}` into "
                    f"`{file_path}` would create a module import cycle",
                    NeededInput.SOURCE_CHANGE,
                )
            introduced = context.module_import_graph.introduced_external_roots(
                importing_file_path=file_path,
                imported_file_path=carrier_cls.file_path,
            )
            if introduced:
                raise NeedsInput(
                    f"importing carrier `{carrier_name}` from `{carrier_cls.file_path}` into "
                    f"`{file_path}` would introduce third-party dependency {introduced!r}",
                    NeededInput.SOURCE_CHANGE,
                )
            bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                context.parsed_module_for_source_path(file_path).module.body
            )
            if carrier_name in bound:
                raise NeedsInput(
                    f"carrier name `{carrier_name}` is already bound to another declaration "
                    f"in `{file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )
            import_edit = ModuleImportMutation.from_source(
                file_path=file_path,
                import_source=context.module_import_graph.required_import_source(
                    importing_file_path=file_path,
                    imported_file_path=carrier_cls.file_path,
                    imported_name=carrier_name,
                ),
                rationale=rationale,
            )

        if carrier_symbol == target_symbol:
            raise NeedsInput(
                f"carrier type `{carrier_name}` resolves to target class `{target_symbol}` itself "
                "(self-referential carrier or same-name cross-module collision)",
                NeededInput.SOURCE_CHANGE,
            )

        compact = context.compact_class_index
        carrier = compact.classes_by_symbol.get(carrier_symbol)
        members = compact.descendant_symbols(carrier_symbol)
        if carrier is not None and carrier.is_abstract and members:
            raise NeedsInput(
                f"`{carrier_name}` is abstract with members {sorted(members)!r}: NRA needs "
                "a proof that a record holding it decodes back to the member it held",
                NeededInput.PROOF,
            )
        return carrier_symbol, import_edit

    @staticmethod
    def require_carrier_receivers_typed(
        context: CodemodSourceSnapshot,
        carrier_symbol: str,
        receivers: list[TypedReceiver],
    ) -> None:
        """Prove every rewritten construction site actually passes an instance of
        `carrier_symbol` (or a subclass), never an unrelated look-alike record."""

        carrier_cls = context.compact_class_index.classes_by_symbol.get(carrier_symbol)
        if carrier_cls is None:
            raise NeedsInput(
                f"carrier `{carrier_symbol}` does not resolve to one unique source declaration",
                NeededInput.PROOF,
            )
        carrier_target = ResolvedClassTarget.from_rewrite_target(
            context,
            SourceRewriteTarget(file_path=carrier_cls.file_path, qualname=carrier_cls.qualname),
        )
        carrier_node = carrier_target.node
        carrier_stmt = next(
            (
                stmt
                for stmt in carrier_node.body
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                or (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name))
                or (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                )
            ),
            None,
        )
        if carrier_stmt is None:
            return
        probe = AnsweredMethod(context, carrier_target, carrier_stmt)
        reached = probe.reaching(receivers)
        reached_anchors = {id(receiver.anchor) for receiver, _binding in reached}
        for receiver in receivers:
            if id(receiver.anchor) not in reached_anchors:
                raise NeedsInput(
                    f"{receiver.where} passes `{ast.unparse(receiver.expression)}`, which is not "
                    f"proved to be an instance of `{carrier_symbol.rpartition('.')[2]}`",
                    NeededInput.PROOF,
                )

    def construction_replacements(
        self, call: ast.Call, geometry: SourceTextGeometry, file_path: str
    ) -> tuple[tuple[SourceTextSpanReplacement, ...], ast.Attribute]:
        """One construction with its projected keywords replaced by the carrier: line
        by line when each keyword owns its line, else the argument list in place."""

        where = f"{file_path}:{call.lineno}"
        if call.args:
            raise NeedsInput(f"{where} constructs the class by position; keyword it first", NeededInput.SOURCE_CHANGE)
        projected = tuple(keyword for keyword in call.keywords if keyword.arg in self.field_projection_map)
        if len(projected) != len(self.field_projection_map):
            raise NeedsInput(f"{where} does not pass every projected field", NeededInput.SOURCE_CHANGE)
        carrier = self.projected_keyword_carrier_source(projected, geometry)
        if carrier is None:
            raise NeedsInput(f"{where} does not read every projected field off one carrier value", NeededInput.SOURCE_CHANGE)
        carrier_attr = projected[0].value
        assert isinstance(carrier_attr, ast.Attribute)
        all_single_line = all(
            keyword.lineno is not None
            and keyword.end_lineno is not None
            and keyword.lineno == keyword.value.lineno == keyword.end_lineno
            for keyword in call.keywords
        )
        lines = [keyword.lineno for keyword in call.keywords]
        if (
            all_single_line
            and len(set(lines)) == len(lines)
            and call.lineno not in lines
            and all(
                self._keyword_line_is_self_contained(keyword, geometry)
                for keyword in projected
            )
        ):
            first, *rest = projected
            indent = geometry.line_indent(self.node_start_offset(geometry, first.value))
            return (
                (
                    self.line_span_replacement(
                        geometry, first.value, f"{indent}{self.carrier_field_name}={carrier},\n"
                    ),
                    *(self.line_span_replacement(geometry, keyword.value, "") for keyword in rest),
                ),
                carrier_attr,
            )
        replacement = self.carrier_argument_list(call, projected, carrier, geometry)
        if replacement is None:
            raise NeedsInput(f"{where} has an argument whose source this edit cannot keep", NeededInput.OPERATION)
        return (replacement,), carrier_attr

    def class_field_replacements(
        self,
        class_node: ast.ClassDef,
        geometry: SourceTextGeometry,
    ) -> tuple[SourceTextSpanReplacement, ...]:
        field_lines = tuple(
            statement
            for statement in class_node.body
            if self.field_name_for_statement(statement) in self.field_projection_map
        )
        existing_carrier_field = any(
            self.field_name_for_statement(statement) == self.carrier_field_name
            for statement in class_node.body
        )
        if not field_lines:
            return ()
        first_field = field_lines[0]
        replacements: list[SourceTextSpanReplacement] = []
        if not existing_carrier_field:
            replacements.append(
                self.line_span_replacement(
                    geometry,
                    first_field,
                    "".join(self.carrier_field.indented_lines),
                )
            )
            removed_tail = field_lines[1:]
        else:
            removed_tail = field_lines
        replacements.extend(
            self.line_span_replacement(geometry, statement, "")
            for statement in removed_tail
        )
        return tuple(replacements)

    def carrier_argument_list(
        self,
        call: ast.Call,
        projected_keywords: tuple[ast.keyword, ...],
        carrier_source: str,
        geometry: SourceTextGeometry,
    ) -> SourceTextSpanReplacement | None:
        """The call's arguments with the projected keywords replaced, in place
        of the first of them, by one carrier keyword."""

        projected = {id(keyword) for keyword in projected_keywords}
        parts: list[str] = []
        for argument in call.args:
            if (segment := geometry.segment_for_node(argument)) is None:
                return None
            parts.append(segment)
        for keyword in call.keywords:
            if keyword is projected_keywords[0]:
                parts.append(f"{self.carrier_field_name}={carrier_source}")
                continue
            if id(keyword) in projected:
                continue
            if (segment := geometry.segment_for_node(keyword.value)) is None:
                return None
            parts.append(
                next(
                    (
                        f"{keyword_name}={segment}"
                        for keyword_name in CallKeyword.decoded(keyword).names
                    ),
                    f"**{segment}",
                )
            )
        _, func_end = geometry.required_node_offsets(call.func)
        _, call_end = geometry.required_node_offsets(call)
        return SourceTextSpanReplacement.from_offsets(
            start_offset=func_end,
            end_offset=call_end,
            replacement_source=f"({', '.join(parts)})",
        )

    def projected_keyword_carrier_source(
        self,
        projected_keywords: tuple[ast.keyword, ...],
        geometry: SourceTextGeometry,
    ) -> str | None:
        carrier_sources: set[str] = set()
        projection_map = self.field_projection_map
        keywords = CallKeywords.of(projected_keywords)
        if keywords.splats:
            return None
        for keyword in keywords.named:
            expected_attribute = projection_map[keyword.name]
            value = keyword.value
            if not isinstance(value, ast.Attribute):
                return None
            if value.attr != expected_attribute:
                return None
            carrier_source = geometry.segment_for_node(value.value)
            if carrier_source is None:
                return None
            carrier_sources.add(carrier_source)
        if len(carrier_sources) != 1:
            return None
        return next(iter(carrier_sources))

    @staticmethod
    def _keyword_line_is_self_contained(
        keyword: ast.keyword, geometry: SourceTextGeometry
    ) -> bool:
        """True when deleting `keyword`'s line leaves no unmatched delimiters from a
        parenthesized multi-line argument such as `name=(\n    carrier.x\n)`."""

        if keyword.lineno is None:
            return False
        start, end = geometry.line_span_offsets(keyword.lineno, keyword.lineno)
        line_text = geometry.source[start:end]
        depth = 0
        for ch in line_text:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    @staticmethod
    def field_name_for_statement(statement: ast.stmt) -> str | None:
        if not isinstance(statement, ast.AnnAssign):
            return None
        if not isinstance(statement.target, ast.Name):
            return None
        return statement.target.id

    @staticmethod
    def line_span_replacement(
        geometry: SourceTextGeometry,
        node: ast.stmt | ast.expr,
        replacement_source: str,
    ) -> SourceTextSpanReplacement:
        line_span = SourceNodeSpan(node).line_span
        start_offset, end_offset = geometry.line_span_offsets(
            line_span.start_line,
            line_span.end_line,
        )
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start_offset,
            end_offset=end_offset,
            replacement_source=replacement_source,
        )

    @staticmethod
    def node_start_offset(
        geometry: SourceTextGeometry,
        node: ast.stmt | ast.expr,
    ) -> int:
        return geometry.required_node_offsets(node)[0]
