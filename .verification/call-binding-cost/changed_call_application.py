"""A new native replacement must still refuse an unmigrated keyword invocation."""
from pathlib import Path
from nominal_refactor_advisor.codemod import ReplaceTargetOperation,SourceRewriteTarget,run_codemod
root=Path(__file__).parent.resolve()/'changed-call'
root.mkdir(exist_ok=True)
target=root/'target.py'
source='def answer(*, value=7):\n    return value\n\nresult = answer(value=7)\n'
target.write_text(source)
result=run_codemod(
    ReplaceTargetOperation(target=SourceRewriteTarget(file_path=str(target),qualname='answer'),
                           replacement_source='def answer(*, renamed=7):\n    return renamed\n'),
    root,apply=False,auto_context=False,
)
report=result.simulation.preflight_report
print('preflight_failed',report.preflight_failed,flush=True)
print('failed_reports',report.failed_reports,flush=True)
if not report.preflight_failed:
    raise RuntimeError('Changed callable silently bypassed its invocation proof')
if target.read_text()!=source:
    raise RuntimeError('Preview changed the real application')
print('EXIT0 changed callable remains subject to native binding proof',flush=True)
