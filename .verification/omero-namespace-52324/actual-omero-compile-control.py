"""Read-only actual OMERO namespace compilation, not an audit-operation replay."""
from pathlib import Path
import hashlib
import importlib
import os
import subprocess
import sys

from mypy.build import build
from nominal_refactor_advisor.ast_tools import PythonModuleParseContext, PythonSourcePathPolicy
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus
from nominal_refactor_advisor.type_checker_session import CompilerNamespaceSources, SourceTexts, TypeCheckerSession, TypeErrors, BuiltTypeChecker
import nominal_refactor_advisor.type_checker_session as producer

root = Path('/home/ts/wt/sol-arraypipe-training-map--P50')
plugin = root / 'openhcs/omero/plugin'
packet = Path(__file__).resolve().parent
print('PRODUCER', hashlib.sha256(Path(producer.__file__).read_bytes()).hexdigest(), sys.executable, flush=True)
print('CONSUMER_HEAD', subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(), flush=True)
corpus = SubmittedSourceCorpus.capture((root, plugin))
with corpus.activated():
    context = PythonModuleParseContext(analysis_root=plugin, inputs=corpus)
    modules = tuple(corpus.source_module(path, context).parse() for path in corpus.paths(plugin, PythonSourcePathPolicy()))
    print('ACTUAL_ENTRIES', [(m.file_path, m.module_name) for m in modules], flush=True)
    state = SourceTexts(modules)
    by_path = {path: content for path, content, _observed in corpus.compiler_sources()}
    views = plugin / 'omero_openhcs/views.py'
    urls = plugin / 'omero_openhcs/urls.py'
    for path, retained in ((views, packet / 'views-508f.py'), (urls, packet / 'urls-508f.py')):
        print('ORIGINAL_BLOB_EQUAL', str(path), by_path[path] == retained.read_bytes(), hashlib.sha256(by_path[path]).hexdigest(), flush=True)
        assert by_path[path] == retained.read_bytes()
    os.chdir(root)
    options = TypeErrors.options()
    unique, _shared = TypeCheckerSession.unique_sources(state, options)
    filesystem = TypeCheckerSession.compiler_filesystem()
    prepared = CompilerNamespaceSources.prepared(unique, [source for _path, source in unique], filesystem, options)
    result = build(prepared.entries, options=options, fscache=filesystem)
    names = ('omero_openhcs.views', 'openhcs.omero.plugin.omero_openhcs.views')
    assert all(name in result.files for name in names), sorted(result.files)
    assert result.files[names[0]] is not result.files[names[1]]
    assert [result.files[name].fullname for name in names] == list(names)
    for name in names:
        address = prepared.paths.by_module[name].address
        assert filesystem.read(address) == by_path[views]
        assert prepared.paths.original_path(address) == str(views)
        assert not Path(address).exists()
    print('ACTUAL_OMERO_NATIVE_NAMES', names, 'distinct native module objects; exact original bytes; diagnostics', len(result.errors), flush=True)
    cold = TypeErrors._built(state)
    print('ACTUAL_OMERO_COLD_DIAGNOSTICS', len(cold.by_file), 'files; completed without duplicate-module refusal', flush=True)
    session = TypeCheckerSession.started(state)
    assert isinstance(session, BuiltTypeChecker), session.status
    print('ACTUAL_OMERO_RECEIVER_BUILD', session.status, flush=True)
    session.stop()
print('ACTUAL_OMERO_NAMESPACE_EXIT=0', flush=True)
