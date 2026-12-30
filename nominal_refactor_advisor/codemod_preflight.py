from __future__ import annotations
from dataclasses import field
from dataclasses import dataclass
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

@dataclass(frozen=True)
class CodemodOperationPreflightReport:
    operation: str
    status: CodemodPreflightStatus
    message: str
    detail: object = field()
    needs: tuple[NeededInput, ...] = ()

    @property
    def diagnostic(self) -> str:
        return f'{self.operation}: {self.message}'

    def __post_init__(self) -> None:
        if (normalized := self.status.normalize_needs(self.needs)) != self.needs:
            object.__setattr__(self, 'needs', normalized)

class CodemodOperationPreflightError(NeedsInput):

    def __init__(self, report: CodemodOperationPreflightReport) -> None:
        super().__init__(report.diagnostic, *report.needs)
        self.report = report

    def __reduce__(self) -> tuple[type[CodemodOperationPreflightError], tuple[CodemodOperationPreflightReport]]:
        return (type(self), (self.report,))

    @property
    def reports(self) -> tuple[CodemodOperationPreflightReport, ...]:
        return (self.report,)
    presented = AliasProperty[object]('report')

class CodemodPlanPreflightError(CodemodOperationPreflightError):

    def __init__(self, plan: CodemodPlanPreflightReport) -> None:
        failed = plan.failed_reports
        super().__init__(failed[0])
        self.args = ('; '.join((f'stage {index}: {report.diagnostic}' for index, report in enumerate(plan.reports, 1) if report.status.is_failed)),)
        self.needs = NeededInput.distinct((need for report in failed for need in report.needs))
        self.plan = plan

    def __reduce__(self) -> tuple[type[CodemodPlanPreflightError], tuple[CodemodPlanPreflightReport]]:
        return (type(self), (self.plan,))
    reports = AliasProperty[tuple[CodemodOperationPreflightReport, ...]]('plan.failed_reports')
    presented = AliasProperty[object]('plan')

@dataclass(frozen=True)
class CodemodPlanPreflightReport:
    reports: tuple[CodemodOperationPreflightReport, ...]

    @property
    def is_clean(self) -> bool:
        return all((report.status.is_passed for report in self.reports))

    @property
    def preflight_failed(self) -> bool:
        return not self.is_clean

    @property
    def failed_reports(self) -> tuple[CodemodOperationPreflightReport, ...]:
        return tuple((report for report in self.reports if report.status.is_failed))

    @property
    def first_failed_message(self) -> str:
        return self.failed_reports[0].message

    def require_clean(self) -> None:
        if self.failed_reports:
            raise CodemodPlanPreflightError(self)
