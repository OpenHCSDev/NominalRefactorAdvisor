"""Native product source preparation and actual cold error-builder control."""
from pathlib import Path
import ast
import hashlib
import importlib
import os
import subprocess
import sys

from mypy.build import BuildSource, build
from mypy.util import decode_python_encoding
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus
from nominal_refactor_advisor.type_checker_session import (
    BuiltTypeChecker, CompilerNamespaceSources, FineGrainedTypeErrors, TextState, TypeCheckerSession, TypeErrors,
)

from nominal_refactor_advisor.probe_owner import InferredReceiverType, ReceiverSpan
import nominal_refactor_advisor.type_checker_session as session_module
import nominal_refactor_advisor.compiler_source_paths as path_module
import mypy.version

for module in (session_module, path_module):
    path = Path(module.__file__)
    print('PRODUCT_SOURCE', str(path), hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
print('BACKEND', sys.executable, mypy.version.__version__, flush=True)
packet = Path(__file__).resolve().parent
work = packet / sys.argv[1]
work.mkdir(exist_ok=False)
root = work / 'primary'
root.mkdir()
subprocess.run(['git', 'init', '-q', str(root)], check=True)
host = root / 'host_pkg'
plugin_root = host / 'plugins'
plugin = plugin_root / 'plugin_pkg'
plugin.mkdir(parents=True)
(host / '__init__.py').write_bytes(b'')
(plugin_root / 'pyproject.toml').write_text('[project]\nname="plugin-pkg"\nversion="0.0.0"\n')
(plugin / '__init__.py').write_bytes(b'')
views = plugin / 'views.py'
content = b'# coding: latin-1\r\nclass Token:\r\n    marker = "caf\xe9"\r\n'
views.write_bytes(content)
(plugin / 'urls.py').write_text('from host_pkg.plugins.plugin_pkg import views\nfrom plugins.plugin_pkg import views as parent_views\nselected = views.Token\n')
registry = root / 'registry.py'
registry.write_text('from plugin_pkg import views as short\nfrom host_pkg.plugins.plugin_pkg import views as long\nbad: short.Token = long.Token()\n')
sys.path[:0] = [str(root), str(host), str(plugin_root)]
actual = [importlib.import_module(name) for name in (
    'plugin_pkg.views', 'host_pkg.plugins.plugin_pkg.views', 'plugins.plugin_pkg.views',
)]
assert len({module.Token for module in actual}) == 3
corpus = SubmittedSourceCorpus.capture((root, plugin_root))
providers = tuple(corpus.compiler_sources())
by_path = {path: data for path, data, _observed in providers}
observed_views = next(observed for path, _data, observed in providers if path == views)
entries = tuple(BuildSource(str(path), name, None) for name, path in (
    ('host_pkg', host / '__init__.py'), ('plugin_pkg', plugin / '__init__.py'),
    ('plugin_pkg.views', views), ('plugin_pkg.urls', plugin / 'urls.py'),
    ('registry', registry),
))
canonical = tuple((source.path, source) for source in entries)
state = TextState(tuple((source.path, source.module, decode_python_encoding(by_path[Path(source.path)])) for source in entries))
views.write_bytes(b'raise RuntimeError("live source changed")\n')
os.chdir(root)
with corpus.activated():
    options = FineGrainedTypeErrors.options()
    options.ignore_missing_imports = False
    options.mypy_path = [str(host)]
    filesystem = TypeCheckerSession.compiler_filesystem()
    prepared = CompilerNamespaceSources.prepared(canonical, entries, filesystem, options)
    result = build(prepared.entries, options=options, fscache=filesystem)
    aliases = prepared.paths.by_original[str(views)]
    assert len(aliases) == 3
    for alias in aliases:
        assert filesystem.read(alias.address) == content
        assert filesystem.stat_or_none_cache[alias.address] is filesystem.stat_or_none_cache[str(views)]
        assert filesystem.stat_or_none_cache[alias.address].st_mtime_ns == observed_views.mtime_ns
        assert not Path(alias.address).exists(), alias.address
    tokens = [result.files[alias.module].names['Token'].node for alias in aliases]
    assert len({id(token) for token in tokens}) == 3
    assert prepared.canonical_states(result.graph)[str(views)] is result.graph['plugin_pkg.views']
    errors = prepared.paths.original_files(TypeErrors._parse_error_lines(result.errors))
    assert set(errors) == {str(registry)}, errors
    assert len(errors[str(registry)]) == 1, errors
    assert 'Incompatible types' in errors[str(registry)][0], errors
    print('NATIVE_PRODUCT_SOURCE:', [token.fullname for token in tokens], errors, flush=True)
    cold = TypeErrors._built(state)
    assert set(cold.by_file) == {str(registry)}, cold
    assert len(cold.by_file[str(registry)]) == 1, cold
    assert 'Incompatible types' in cold.by_file[str(registry)][0], cold
    print('ACTUAL_COLD_ERROR_BUILDER:', cold.by_file, flush=True)
    # Position comes from the actual original registry expression, not a made-up receiver.
    registry_text = next(text for path, _name, text in state.state if path == str(registry))
    call = next(node for node in ast.walk(ast.parse(registry_text)) if isinstance(node, ast.Call))
    span = ReceiverSpan(str(registry), call.lineno, call.col_offset, call.end_lineno, call.end_col_offset)
    session = TypeCheckerSession.started(state)
    assert isinstance(session, BuiltTypeChecker), session.status
    inferred = session.receiver_types((span,))[span]
    assert isinstance(inferred, InferredReceiverType), inferred
    assert 'host_pkg.plugins.plugin_pkg.views.Token' in repr(inferred), inferred
    assert all(key.file_path in {path for path, _name, _text in state.state} for key in session.inferred)
    print('ACTUAL_COLD_RECEIVER', span, inferred, flush=True)
    asked = TypeCheckerSession.answers(state, (span,))[span]
    assert isinstance(asked, InferredReceiverType), asked
    assert asked == inferred, (asked, inferred)
    print('ACTUAL_REQUESTED_RECEIVER', asked, flush=True)
assert views.read_bytes() == b'raise RuntimeError("live source changed")\n'
print('VIRTUAL_ONLY exact retained Latin-1/CRLF, captured nanoseconds, original cache stat; actual cold errors and both receiver scopes restore original paths.', flush=True)
print('EXIT=0', flush=True)
