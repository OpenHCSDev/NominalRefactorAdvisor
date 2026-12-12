"""Intentional receipt extension, not a class-move equivalence certificate."""
import inspect
from pathlib import Path
import sys

from nominal_refactor_advisor.codemod import PatchTargetOperation, run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import SourceTextReplacement

root = Path(__file__).resolve().parent.parent
package = root / 'nominal_refactor_advisor'
print('ENGINE', inspect.getfile(inspect.unwrap(run_codemod)), flush=True)

context = PatchTargetOperation(
    target=SourceRewriteTarget(file_path=str(package / 'diff_report_inputs.py'), qualname='DiffReportContext'),
    replacements=(SourceTextReplacement(
        old_source='class DiffReportContext(DiffInvocationFields):',
        new_source='class DiffReportContext(SubmittedDiffSelectionFields, _DiscoveredDiffScope):',
    ), SourceTextReplacement(
        old_source='    submitted_git_ref: SubmittedGitRef',
        new_source='''    submitted_git_ref: SubmittedGitRef
    config: DetectorConfig

    @json_report_property()
    def selected_untracked_paths(self) -> tuple[str, ...]:
        """Captured Git-untracked paths selected for the head report, not reader inputs."""
        selected = frozenset(self.head_files)
        return tuple(path for path in self.untracked_paths if path in selected)

    @json_report_property()
    def excluded_untracked_paths(self) -> tuple[str, ...]:
        """Captured Git-untracked paths outside the submitted head report boundary."""
        selected = frozenset(self.selected_untracked_paths)
        return tuple(path for path in self.untracked_paths if path not in selected)''',
    )),
)
key = PatchTargetOperation(
    target=SourceRewriteTarget(file_path=str(package / 'diff_base.py'), qualname='DiffReportKey'),
    replacements=(SourceTextReplacement(
        old_source='    ForkPointIdentity, DiffReportContext, SubmittedDiffSelectionFields,',
        new_source='    ForkPointIdentity, DiffReportContext,',
    ), SourceTextReplacement(
        old_source='    head_files: tuple[str, ...]\n    base_files: tuple[str, ...]\n',
        new_source='',
    ), SourceTextReplacement(
        old_source='    config: DetectorConfig\n', new_source='',
    )),
)
consumer = PatchTargetOperation(
    target=SourceRewriteTarget(file_path=str(package / 'diff_base.py'), qualname='run_diff_base_analysis'),
    replacements=(SourceTextReplacement(
        old_source='''                submitted_git_ref=submitted.submitted_ref,
            ),''',
        new_source='''                submitted_git_ref=submitted.submitted_ref,
                source_policy=submitted.source_policy, untracked_paths=untracked_paths,
                head_files=diff_scope.head_files, base_files=diff_scope.base_files,
                config=config,
            ),''',
    ), SourceTextReplacement(
        old_source='''                        submitted_git_ref=submitted.submitted_ref,
                    ),''',
        new_source='''                        submitted_git_ref=submitted.submitted_ref,
                        source_policy=submitted.source_policy, untracked_paths=untracked_paths,
                        head_files=diff_scope.head_files, base_files=diff_scope.base_files,
                        config=config,
                    ),''',
    )),
)
result = run_codemod(
    (context, key, consumer),
    paths=(str(package / 'diff_report_inputs.py'), str(package / 'diff_base.py')),
    auto_context=False, apply='--apply' in sys.argv,
)
print(result.unified_diff(), flush=True)
