"""Compare actual product preparation with original native package/stub lookup."""
from pathlib import Path
import os
import subprocess
import sys
from mypy.build import BuildSource, build
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus
from nominal_refactor_advisor.type_checker_session import CompilerNamespaceSources, TypeCheckerSession, TypeErrors

work = Path(__file__).resolve().parent / sys.argv[1]
work.mkdir(exist_ok=False)
cases = {
    'regular_packages': {'high/pkg/__init__.py': b'origin = "high"\n', 'low/pkg/__init__.py': b'origin = "low"\n', 'low/pkg/child.py': b'class Token: pass\n'},
    'namespace_packages': {'high/pkg/left.py': b'class Left: pass\n', 'low/pkg/child.py': b'class Token: pass\n'},
    'module_over_namespace': {'high/pkg.py': b'origin = "module"\n', 'low/pkg/child.py': b'class Token: pass\n'},
    'stub_over_source': {'high/pkg/__init__.py': b'', 'high/pkg/child.py': b'class Token: pass\n', 'high/pkg/child.pyi': b'class Token:\n    marker: str\n'},
    'plain_no_projection': {},
}
for label, files in cases.items():
    root = work / label
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    entry = root / 'entry.py'
    entry.write_bytes(b'from pkg import child\nvalue = child.Token()\n' if files else b'class Plain: pass\nvalue = Plain()\n')
    high, low = root / 'high', root / 'low'
    high.mkdir()
    low.mkdir()
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    corpus = SubmittedSourceCorpus.capture((root, high, low))
    os.chdir(root)
    def options():
        value = TypeErrors.options()
        value.ignore_missing_imports = False
        value.mypy_path = [str(high), str(low)]
        return value
    with corpus.activated():
        canonical = ((str(entry), BuildSource(str(entry), 'entry', None)),)
        original = build([source for _path, source in canonical], options=options(), fscache=TypeCheckerSession.compiler_filesystem())
        actual_options = options()
        prepared = CompilerNamespaceSources.prepared(canonical, [source for _path, source in canonical], TypeCheckerSession.compiler_filesystem(), actual_options)
        projected = build(prepared.entries, options=actual_options, fscache=prepared.filesystem)
        before_errors = TypeErrors._parse_error_lines(original.errors)
        after_errors = prepared.paths.original_files(TypeErrors._parse_error_lines(projected.errors))
        assert before_errors == after_errors, (label, before_errors, after_errors)
        before_origins = {name: state.path for name, state in original.graph.items()}
        after_origins = {name: prepared.paths.original_path(state.path) if state.path is not None else None for name, state in projected.graph.items()}
        assert before_origins == after_origins, (label, before_origins, after_origins)
        if label == 'plain_no_projection':
            assert all(view.address == view.original for view in prepared.paths.namespaces)
        if label == 'stub_over_source':
            assert original.graph['pkg.child'].path.endswith('.pyi')
        print('PRODUCT_POLICY', label, 'all native errors/origins equal', {name: path for name, path in before_origins.items() if path is not None and path.startswith(str(root))}, flush=True)
print('PRODUCT_POLICY_EXIT=0', flush=True)
