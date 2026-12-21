from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self, cast

from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.source_identity import SourceFileIdentity


@dataclass(frozen=True)
class ModulePathRecord(SourceFileIdentity):
    """Own the source-independent import identity retained by a module record."""

    path: Path
    module_name: str

    @cached_property
    def module_path_identity(self) -> PythonModulePathIdentity:
        """The source-independent identity retained by source projections, held by
            the parse so a projection of unchanged modules re-derives none of it."""
        return PythonModulePathIdentity.from_retained_name(self.path, self.module_name)

    def retain_module_identity(self, identity: PythonModulePathIdentity) -> Self:
        """Populate the existing identity cache before publishing a source or parse."""
        if (self.path, self.module_name) != (identity.path, identity.import_name):
            raise ValueError('Retained module identity does not describe this record')
        descriptor = cast(
            cached_property[PythonModulePathIdentity], ModulePathRecord.module_path_identity
        )
        self.__dict__[descriptor.func.__name__] = identity
        return self
