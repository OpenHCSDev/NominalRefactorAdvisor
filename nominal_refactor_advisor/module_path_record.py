from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self, cast
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from abc import ABC
from nominal_refactor_advisor.source_identity import resolved_source_path_text, source_path_is_package_init, source_path_text

@dataclass(frozen=True)
class ModulePathRecord(ABC):
    path: Path
    module_name: str
    @cached_property
    def module_path_identity(self) -> PythonModulePathIdentity: return PythonModulePathIdentity.from_retained_name(self.path, self.module_name)
    def retain_module_identity(self, identity: PythonModulePathIdentity) -> Self:
        if (self.path, self.module_name) != (identity.path, identity.import_name): raise ValueError('Retained module identity does not describe this record')
        descriptor = cast(cached_property[PythonModulePathIdentity], ModulePathRecord.module_path_identity)
        self.__dict__[descriptor.func.__name__] = identity
        return self

    @property
    def is_package_init(self):
        return source_path_is_package_init(self.path)

    @cached_property
    def file_path(self):
        return source_path_text(self.path)

    @cached_property
    def resolved_file_path(self):
        return resolved_source_path_text(self.path)
