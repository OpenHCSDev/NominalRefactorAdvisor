"""Captured external-module sources and their authenticated compact class records."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from nominal_refactor_advisor.analysis_cache import ReprCacheTokenMixin
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_ast import parse_external_module_classes
from nominal_refactor_advisor.query_compilation import query_runtime_identity
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    query_cache_revision,
)


@dataclass(frozen=True)
class ExternalModuleInput(ReprCacheTokenMixin):
    """Every input to external class extraction, independent of its consumers."""

    identity: PythonModulePathIdentity
    source_digest: str
    producer_revision: str
    interpreter: tuple[str, str, str]


@dataclass(frozen=True)
class ExternalModuleClasses:
    """Compact classes and reexports from one authenticated module source."""

    inputs: ExternalModuleInput
    classes: dict[str, QueryClassRecord]
    top_bindings: dict[str, str]


@dataclass(frozen=True)
class ExternalModuleSource:
    """Decode once so the cache identity and parser see the same source snapshot."""

    identity: PythonModulePathIdentity
    text: str

    @classmethod
    def capture(cls, path: Path, module_name: str) -> ExternalModuleSource | None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return cls(PythonModulePathIdentity(path=path, import_name=module_name), text)

    @cached_property
    def inputs(self) -> ExternalModuleInput:
        return ExternalModuleInput(
            identity=self.identity,
            source_digest=hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            producer_revision=query_cache_revision(__name__),
            interpreter=query_runtime_identity(),
        )

    def compile(self) -> ExternalModuleClasses | None:
        parsed = parse_external_module_classes(self.identity, self.text)
        if parsed is None:
            return None
        classes, top_bindings = parsed
        return ExternalModuleClasses(self.inputs, classes, top_bindings)
