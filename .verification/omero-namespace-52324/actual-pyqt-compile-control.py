"""Fresh read-only PyQt namespace compilation, not replay of its original audit."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys
from mypy.build import build
from nominal_refactor_advisor.ast_tools import PythonModuleParseContext, PythonSourcePathPolicy
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus
from nominal_refactor_advisor.type_checker_session import CompilerNamespaceSources, SourceTexts, TypeCheckerSession, TypeErrors
import nominal_refactor_advisor.type_checker_session as producer

root = Path('/home/ts/wt/sol-comms-formbridge--1973766e6add4c54b3d0b30e2a5bae89--pyqt-reactive')
package = root / 'src/pyqt_reactive'
print('PRODUCER', hashlib.sha256(Path(producer.__file__).read_bytes()).hexdigest(), sys.executable, flush=True)
print('CONSUMER_HEAD', subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(), flush=True)
corpus = SubmittedSourceCorpus.capture((root, root / 'src'))
with corpus.activated():
    context = PythonModuleParseContext(analysis_root=root, inputs=corpus)
    modules = tuple(corpus.source_module(path, context).parse() for path in corpus.paths(package, PythonSourcePathPolicy()))
    state = SourceTexts(modules)
    print('ACTUAL_ENTRIES', [(m.file_path, m.module_name) for m in modules], flush=True)
    os.chdir(root)
    if sys.argv[1:] == ['--cold-only']:
        cold = TypeErrors._built(state)
        print('ACTUAL_PYQT_COLD_DIAGNOSTICS', len(modules), 'entries; diagnostic files', len(cold.by_file), flush=True)
        print('ACTUAL_PYQT_COLD_EXIT=0', flush=True)
        raise SystemExit(0)
    options = TypeErrors.options()
    unique, _shared = TypeCheckerSession.unique_sources(state, options)
    filesystem = TypeCheckerSession.compiler_filesystem()
    prepared = CompilerNamespaceSources.prepared(unique, [source for _path, source in unique], filesystem, options)
    result = build(prepared.entries, options=options, fscache=filesystem)
    names = ('pyqt_reactive', 'src.pyqt_reactive')
    print('NATIVE_PACKAGE_GRANTS', {name: view.original for name, view in prepared.paths.by_module.items() if view.original == str(package / '__init__.py')}, flush=True)
    assert all(name in prepared.paths.by_module for name in names)
    assert all(name in result.files for name in names), [name for name in result.files if 'pyqt_reactive' in name]
    assert result.files[names[0]] is not result.files[names[1]]
    retained = dict((path, content) for path, content, _stat in corpus.compiler_sources())
    for name in names:
        view = prepared.paths.by_module[name]
        assert filesystem.read(view.address) == retained[package / '__init__.py']
        assert not Path(view.address).exists()
    print('ACTUAL_PYQT_NAMESPACE_COMPILE', len(modules), 'entries; distinct native package objects', flush=True)
print('ACTUAL_PYQT_NAMESPACE_EXIT=0', flush=True)
