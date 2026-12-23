from __future__ import annotations
from typing import ClassVar
from dataclasses import dataclass
from nominal_refactor_advisor.json_reports import DataclassJsonReport
@dataclass(frozen=True)
class FindingRecipeActionKey(DataclassJsonReport):
    file_path: str
    subject_name: str
    detector_id: str
    @classmethod
    def from_finding_file_subjects(cls, finding, file_subjects): return tuple((cls(detector_id=finding.detector_id, file_path=file_path, subject_name=subject_name) for file_path, subject_name in file_subjects))
    subject_separator: ClassVar[str] = '::'
    @classmethod
    def child_subject(cls, parent_subject, child_subject): return f'{parent_subject}{cls.subject_separator}{child_subject}'
    def conflicts_with(self, other): return self.file_path == other.file_path and self.subject_conflicts_with(other.subject_name)
    def subject_conflicts_with(self, other_subject): return True if self.subject_name == other_subject else self.subject_name.startswith(f'{other_subject}{self.subject_separator}') or other_subject.startswith(f'{self.subject_name}{self.subject_separator}')

@dataclass(frozen=True)
class ReadOnlyFindingRecipeActionKey(FindingRecipeActionKey):
    def conflicts_with(self, other: FindingRecipeActionKey) -> bool: return False if isinstance(other, ReadOnlyFindingRecipeActionKey) else super().conflicts_with(other)
