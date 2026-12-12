"""Declare existing report projection on the actual settings records."""
import inspect
from pathlib import Path
import sys
from nominal_refactor_advisor.codemod import PatchTargetOperation, run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import SourceTextReplacement

root = Path(__file__).resolve().parent.parent
print('ENGINE', inspect.getfile(inspect.unwrap(run_codemod)), flush=True)
operations = tuple(
    PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(root / path), qualname=name),
        replacements=(SourceTextReplacement(
            old_source=f'class {name}:', new_source=f'class {name}(SemanticRecord):',
        ),),
    )
    for path, name in (
        ('nominal_refactor_advisor/source_identity.py', 'PythonSourcePathPolicy'),
        ('nominal_refactor_advisor/detectors/_base.py', 'DetectorConfig'),
    )
)
result = run_codemod(
    operations,
    paths=tuple(operation.target.file_path for operation in operations),
    auto_context=False, apply='--apply' in sys.argv,
)
print(result.unified_diff(), flush=True)
