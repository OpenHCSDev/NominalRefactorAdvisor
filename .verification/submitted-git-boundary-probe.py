"""Exercise the moved Git boundary on fresh data; compare moved declaration ASTs."""
import ast
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.submission_inputs import _GitPythonDiffChanges, capture_diff_ref

root = Path(__file__).resolve().parent / ('git-boundary-' + uuid4().hex)
root.mkdir()
def git(*arguments):
    return subprocess.run(('git', '-C', str(root), *arguments), check=True, capture_output=True, text=True).stdout

git('init', '-q')
(root / 'modified.py').write_text('value = 1\n')
(root / 'removed.py').write_text('old_value = object()\n')
git('add', '.')
git('-c', 'user.name=Boundary Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh baseline')
git('branch', 'baseline')
(root / 'modified.py').write_text('value = 2\n')
(root / 'removed.py').unlink()
(root / 'added.py').write_text('new_flag = False\n')
git('add', '.')
ref = capture_diff_ref((root,), 'baseline')
changes = _GitPythonDiffChanges.from_repo(root, ref.merge_base)
assert changes.present_in_head == ('added.py', 'modified.py'), changes
assert changes.restore_from_base == ('modified.py', 'removed.py'), changes
assert changes.added_since_base == ('added.py',), changes
assert ref.requested_ref == 'baseline'
assert ref.requested_tip == ref.head_commit == ref.merge_base
before = subprocess.check_output(('git', 'show', 'cdf4ace2011322449b07693888d6af3fa29ed85d:nominal_refactor_advisor/diff_base.py'), text=True)
after = Path('nominal_refactor_advisor/submission_inputs.py').read_text()
def declarations(source):
    return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(source).body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
old, new = declarations(before), declarations(after)
names = ('_run_git', 'capture_diff_ref', '_GitDiffStatus', '_GitAddedStatus', '_GitDeletedStatus', '_GitModifiedStatus', '_GitPythonDiffChanges')
for name in names:
    assert old[name] == new[name], name
print('GIT_BOUNDARY_PASS', changes, 'AST_IDENTICAL_DECLARATIONS', len(names), 'OWNER', _GitPythonDiffChanges.__module__)
print('FIXTURE', root)
