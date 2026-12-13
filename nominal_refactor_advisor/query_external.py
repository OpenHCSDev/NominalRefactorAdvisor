"""Captured external-module sources and their authenticated compact class records."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from nominal_refactor_advisor.cache_tokens import ReprCacheTokenMixin
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_ast import (
    _class_bases_with_pep695_generic,
    _ClassDefListProbe,
    _dataclass_decorator_flags,
    _decorator_label,
    _expr_label,
    _extract_class_members,
    _extract_dataclass_fields,
    _extract_enum_member_values,
    _extract_family_key_spec,
    _is_nominal_family_class,
    _node_end_line,
    _resolve_expr_to_symbol,
    _TopLevelImportStatementCollector,
)
from nominal_refactor_advisor.query_ast_probes import _FirstUseIndex
from nominal_refactor_advisor.query_collector import (
    _ClassBodyPrecollectProbe,
    _ReferenceAndFieldCollector,
    first_docstring_line,
)
from nominal_refactor_advisor.query_compilation import (
    query_runtime_identity,
)
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    query_cache_revision,
)
from nominal_refactor_advisor.query_syntax import (
    QuerySourceSnapshot,
    QuerySourceText,
    QuerySyntaxInput,
)


def parse_external_module_classes(
    identity: PythonModulePathIdentity,
    text: str,
) -> tuple[dict[str, QueryClassRecord], dict[str, str]] | None:
    """Extract all external classes and bindings from one captured source snapshot."""

    try:
        tree = ast.parse(text, filename=str(identity.path))
    except SyntaxError:
        return None
    module_name = identity.import_name
    imports = _TopLevelImportStatementCollector(identity)
    imports.walk_top_level(tree.body)
    top_bindings = imports.top_bindings
    cls_probe = _ClassDefListProbe()
    for stmt in tree.body:
        cls_probe.visit(stmt)
    class_defs = cls_probe.class_defs
    local_names = frozenset(cls_node.name for cls_node in class_defs)
    collector = _ReferenceAndFieldCollector(
        module_name=module_name,
        top_bindings=top_bindings,
        local_top_level=local_names,
        local_class_names=local_names,
        first_uses=_FirstUseIndex.of(tree),
    )
    cls_map: dict[str, QueryClassRecord] = {}
    for stmt in class_defs:
        raw_bases, resolved_bases = _class_bases_with_pep695_generic(
            stmt,
            tuple(_expr_label(b) for b in stmt.bases),
            tuple(
                _resolve_expr_to_symbol(b, top_bindings, module_name, local_names)
                for b in stmt.bases
            ),
        )
        members = _extract_class_members(stmt)
        is_dc = any(_dataclass_decorator_flags(d)[0] for d in stmt.decorator_list)
        dc_fields, _external_factories = _extract_dataclass_fields(stmt) if is_dc else ((), ())
        is_abs = any(m[4] for m in members) or any(
            b.rsplit(".", 1)[-1] == "ABC" for b in raw_bases
        )
        member_types: dict[str, tuple[str, str]] = {}
        precollect = _ClassBodyPrecollectProbe(collector, member_types)
        for body_stmt in stmt.body:
            precollect.visit(body_stmt)
        member_type_rows = tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(member_types.items())
            if val_t or elem_t
        )
        cls_map[stmt.name] = QueryClassRecord(
            fqn=f"{module_name}.{stmt.name}",
            owner_module=module_name,
            local_qualname=stmt.name,
            line_span=(stmt.lineno, _node_end_line(stmt)),
            doc_summary=first_docstring_line(stmt),
            decorator_names=tuple(_decorator_label(d) for d in stmt.decorator_list),
            free_names=(),
            short_name=stmt.name,
            raw_bases=raw_bases,
            resolved_bases=resolved_bases,
            dataclass_flags=(is_dc, False, False),
            is_nominal_family=_is_nominal_family_class(stmt, raw_bases),
            is_abstract=is_abs,
            members=members,
            dataclass_fields=dc_fields,
            family_key_spec=_extract_family_key_spec(stmt),
            enum_member_values=_extract_enum_member_values(stmt, raw_bases),
            member_types=member_type_rows,
        )
    return cls_map, top_bindings


@dataclass(frozen=True)
class ExternalModuleInput(ReprCacheTokenMixin):
    """Every input to external class extraction, independent of its consumers."""

    identity: PythonModulePathIdentity
    source_digest: str
    producer_revision: str
    interpreter: tuple[str, str, str]


@dataclass(frozen=True)
class ExternalModuleClasses(QuerySourceSnapshot, QuerySyntaxInput):
    """Compact classes and reexports from one authenticated module source."""

    inputs: ExternalModuleInput
    source_text: QuerySourceText
    classes: dict[str, QueryClassRecord]
    top_bindings: dict[str, str]

    @property
    def cache_key(self) -> str:
        return self.inputs.cache_token

    @property
    def syntax_input(self) -> QuerySyntaxInput:
        return self

    def recover_tree(
        self,
        source_text: QuerySourceText,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
    ) -> ast.Module:
        del syntax_bytes_for
        if source_text.digest != self.inputs.source_digest:
            raise ValueError(f"External source text digest mismatch for {self.inputs.identity.import_name}")
        return source_text.parse(str(self.inputs.identity.path))


@dataclass(frozen=True)
class ExternalModuleSource:
    """Decode once so the cache identity and parser see the same source snapshot."""

    identity: PythonModulePathIdentity
    source_text: QuerySourceText

    @classmethod
    def capture(cls, path: Path, module_name: str) -> ExternalModuleSource | None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return cls(PythonModulePathIdentity(path=path, import_name=module_name), QuerySourceText(text))

    @cached_property
    def inputs(self) -> ExternalModuleInput:
        return ExternalModuleInput(
            identity=self.identity,
            source_digest=self.source_text.digest,
            producer_revision=query_cache_revision(__name__),
            interpreter=query_runtime_identity(),
        )

    def compile(self) -> ExternalModuleClasses | None:
        parsed = parse_external_module_classes(self.identity, self.source_text.text)
        if parsed is None:
            return None
        classes, top_bindings = parsed
        return ExternalModuleClasses(self.inputs, self.source_text, classes, top_bindings)
