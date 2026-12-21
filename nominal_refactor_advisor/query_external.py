"""Captured external-module sources and their authenticated compact class records."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from nominal_refactor_advisor.cache_tokens import ReprCacheTokenMixin
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_ast import (
    _build_class_record,
    _ClassDefListProbe,
    _TopLevelImportStatementCollector,
)
from nominal_refactor_advisor.query_collector import (
    _ClassBodyPrecollectProbe,
    _ReferenceAndFieldCollector,
)
from nominal_refactor_advisor.query_compilation import (
    ModuleCompilationStamp,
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
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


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
    collector = _ReferenceAndFieldCollector.for_external(
        identity, top_bindings, local_names, tree
    )
    cls_map: dict[str, QueryClassRecord] = {}
    for stmt in class_defs:
        member_types: dict[str, tuple[str, str]] = {}
        precollect = _ClassBodyPrecollectProbe(collector, member_types)
        for body_stmt in stmt.body:
            precollect.visit(body_stmt)
        member_type_rows = tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(member_types.items())
            if val_t or elem_t
        )
        cls_map[stmt.name] = _build_class_record(
            stmt,
            module_name=module_name,
            qual=stmt.name,
            top_bindings=top_bindings,
            local_top_level=local_names,
            free_names=(),
            member_types=member_type_rows,
            include_full_dataclass_flags=False,
        )
    return cls_map, top_bindings


ExternalModuleInput = declare_record('ExternalModuleInput', [('identity', 'PythonModulePathIdentity')], _bases=(ReprCacheTokenMixin, ModuleCompilationStamp))


@dataclass(frozen=True)
class ExternalModuleClasses(QuerySourceSnapshot, QuerySyntaxInput):
    """Compact classes and reexports from one authenticated module source."""

    inputs: ExternalModuleInput
    source_text: QuerySourceText
    classes: dict[str, QueryClassRecord]
    top_bindings: dict[str, str]

    cache_key = AliasProperty[str]('inputs.cache_token')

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
