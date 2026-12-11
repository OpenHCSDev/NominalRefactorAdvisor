"""Retained file/empty-directory metadata is distinct from an uncaptured subroot."""
import pickle
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus

root = Path(__file__).parent / ('root-metadata-' + uuid4().hex)
root.mkdir()
subprocess.run(('git', 'init', '-q', str(root)), check=True)
source = root / 'one.py'
source.write_text('value = 1\n')
empty = root / 'empty'
empty.mkdir()
corpus = pickle.loads(pickle.dumps(SubmittedSourceCorpus.capture((source, empty))))
source.rename(root / 'one.py.retained')
empty.rename(root / 'empty-retained')
assert corpus.exists(source) and corpus.is_file(source) and not corpus.is_dir(source)
assert corpus.exists(empty) and corpus.is_dir(empty) and not corpus.is_file(empty)
assert corpus.analysis_root(source) == root
assert corpus.analysis_root(empty) == empty
try:
    corpus.exists(empty / 'not-captured')
except ValueError as error:
    assert 'not captured before submission' in str(error)
    print('UNCAPTURED_SUBROOT_REFUSES', error, flush=True)
else:
    raise AssertionError('unknown subroot must not receive an invented existence answer')
print('SUBMITTED_ROOT_METADATA_PASS', root, flush=True)
