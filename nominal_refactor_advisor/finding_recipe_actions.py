from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.json_reports import DataclassJsonReport


FindingRecipeActionIdentity = declare_record('FindingRecipeActionIdentity', [('subject_separator', 'ClassVar[str]', '::'), ('file_path', 'str'), ('subject_name', 'str')], _bases=(DataclassJsonReport,), namespace={'child_subject': classmethod(lambda cls, parent_subject, child_subject: f'{parent_subject}{cls.subject_separator}{child_subject}'), 'conflicts_with': lambda self, other: self.file_path == other.file_path and self.subject_conflicts_with(other.subject_name), 'subject_conflicts_with': lambda self, other_subject: True if self.subject_name == other_subject else self.subject_name.startswith(f'{other_subject}{self.subject_separator}') or other_subject.startswith(f'{self.subject_name}{self.subject_separator}')})


FindingRecipeActionKey = declare_record('FindingRecipeActionKey', [('detector_id', 'str')], _bases=(FindingRecipeActionIdentity,), namespace={'from_finding_file_subjects': classmethod(lambda cls, finding, file_subjects: tuple((cls(detector_id=finding.detector_id, file_path=file_path, subject_name=subject_name) for file_path, subject_name in file_subjects)))})


@dataclass(frozen=True)
class ReadOnlyFindingRecipeActionKey(FindingRecipeActionKey):
    """A provider read without mutating it: composes with peer readers, conflicts with writers."""

    def conflicts_with(self, other: FindingRecipeActionIdentity) -> bool:
        return False if isinstance(other, ReadOnlyFindingRecipeActionKey) else super().conflicts_with(other)
