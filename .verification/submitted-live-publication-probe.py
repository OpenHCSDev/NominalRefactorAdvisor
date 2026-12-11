"""Exercise NRA's real authored-patch simulator and transactional writer, not native ABI proof."""
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.codemod import (
    CodemodPlanSequence, CodemodSourceSnapshot, PatchTargetOperation,
    SourceRewriteTarget, SourceTextReplacement,
)
from nominal_refactor_advisor.codemod_source_edits import CodemodSourceRevisionError
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus

base = Path(__file__).parent / ('publication-controls-' + uuid4().hex)
old = 'def value():\n    return 1\n'
new = 'def value():\n    return 2\n'
for case in ('unchanged', 'stale-target', 'stale-reader', 'deleted-reader'):
    root = base / case
    root.mkdir(parents=True)
    target, reader = root / 'target.py', root / 'reader.py'
    target.write_text(old)
    reader.write_text('def reader():\n    return 3\n')
    corpus = SubmittedSourceCorpus.capture((root,))
    with corpus.activated():
        modules = corpus.selected_modules((root,), PythonSourcePathPolicy(include_tests=True))
        snapshot = CodemodSourceSnapshot.from_modules(modules)
        sequence = CodemodPlanSequence.from_operations((PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(target), qualname='value'),
            replacements=(SourceTextReplacement(old_source=old.rstrip('\n'), new_source=new.rstrip('\n')),),
        ),))
        result = sequence.simulate(snapshot)
        result.preflight_report.require_clean()
        print('SIMULATED', case, result.simulation.changed_file_paths, 'READ_SET', result.simulation.base_revision_by_file_path, flush=True)
        assert set(result.simulation.base_revision_by_file_path) == {str(target), str(reader)}
        if case == 'stale-target':
            target.write_text('def value():\n    return 99\n')
        elif case == 'stale-reader':
            reader.write_text('def reader():\n    return 99\n')
        elif case == 'deleted-reader':
            reader.unlink()
        before = {path: path.read_bytes() for path in root.iterdir()}
        if case == 'unchanged':
            written = result.apply()
            assert written == (str(target),)
            assert target.read_bytes() == new.encode()
            assert reader.read_bytes() == b'def reader():\n    return 3\n'
            assert corpus.read_text(target) == old
            print('LIVE_UNCHANGED_APPLY_PASS', case, written, flush=True)
        else:
            try:
                result.apply()
            except CodemodSourceRevisionError as error:
                print('LIVE_STALE_APPLY_FAILS_LOUD', case, str(error), flush=True)
            else:
                raise AssertionError(f'Live stale source was accepted: {case}')
            assert {path: path.read_bytes() for path in root.iterdir()} == before
        assert {path.name for path in root.iterdir()} <= {'target.py', 'reader.py'}
print('LIVE_PUBLICATION_CONTROLS_PASS', base, flush=True)
