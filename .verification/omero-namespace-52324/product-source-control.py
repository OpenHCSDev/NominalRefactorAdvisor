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
    AskedFilesRequest, BuiltTypeChecker, CompilerNamespaceSources, FineGrainedTypeChecker, SourceTexts, TextState, TypeCheckerSession, TypeErrors,
)

from nominal_refactor_advisor.probe_owner import InferredReceiverType, ReceiverSpan
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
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
secondary = work / 'secondary'
secondary.mkdir()
extra_entries = []
for index in range(40):
    name = f'isolated{index}'
    path = secondary / f'{name}.py'
    path.write_text('class Edge:\n    pass\nselected = Edge()\n')
    extra_entries.append((name, path))
actual = [importlib.import_module(name) for name in (
    'plugin_pkg.views', 'host_pkg.plugins.plugin_pkg.views', 'plugins.plugin_pkg.views',
)]
assert len({module.Token for module in actual}) == 3
corpus = SubmittedSourceCorpus.capture((root, plugin_root, secondary))
providers = tuple(corpus.compiler_sources())
by_path = {path: data for path, data, _observed in providers}
observed_views = next(observed for path, _data, observed in providers if path == views)
entries = tuple(BuildSource(str(path), name, None) for name, path in (
    ('host_pkg', host / '__init__.py'), ('plugin_pkg', plugin / '__init__.py'),
    ('plugin_pkg.views', views), ('plugin_pkg.urls', plugin / 'urls.py'),
    ('registry', registry),
    *extra_entries,
))
canonical = tuple((source.path, source) for source in entries)
state = TextState(tuple((source.path, source.module, decode_python_encoding(by_path[Path(source.path)])) for source in entries))
views.write_bytes(b'raise RuntimeError("live source changed")\n')
os.chdir(root)
with corpus.activated():
    options = TypeErrors.options()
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
    recaptured = TypeCheckerSession.capture_compiler_providers(
        corpus, {view.module: result.graph[view.module] for view in aliases}, prepared,
    )
    assert {source.identity.resolved_path for source in recaptured.files} == {source.identity.resolved_path for source in corpus.files}
    assert next(source.content for source in recaptured.files if source.identity.resolved_path == views.resolve()) == content
    captured_graph = TypeCheckerSession.capture_compiler_providers(corpus, result.graph, prepared)
    original_files = {source.identity.resolved_path for source in corpus.files}
    observed_files = {Path(prepared.paths.original_path(state.path)).resolve() for state in result.graph.values() if state.path is not None and not filesystem.isdir(state.path)}
    assert {source.identity.resolved_path for source in captured_graph.files} == original_files | observed_files
    print('ACTUAL_ORIGINAL_ADDRESS_CAPTURE native alias and full graph states retain original identities/bytes; native namespace directories are not source files', flush=True)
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
    parsed_sources = SourceTexts(tuple(
        SourceModule.from_path_identity(PythonModulePathIdentity(Path(path), name), text).parse()
        for path, name, text in state.state
    ))
    engine = FineGrainedTypeChecker.seeded(parsed_sources)
    assert isinstance(engine, FineGrainedTypeChecker), engine.status
    seeded_answer = engine.receiver_types((span,))[span]
    assert seeded_answer == inferred, (seeded_answer, inferred)
    loaded_views = [
        view for view in engine._compiler_sources.paths.by_original[str(views)]
        if view.module in engine._manager.graph
    ]
    native_tokens = [
        engine._manager.graph[view.module].tree.names['Token'].node
        for view in loaded_views
    ]
    assert len(native_tokens) >= 2
    assert len({id(token) for token in native_tokens}) == len(native_tokens)
    assert all(key in {path for path, _name, _text in state.state} for key in engine._state_by_path)
    print('ACTUAL_INCREMENTAL_SEED', [token.fullname for token in native_tokens], seeded_answer, flush=True)
    original_module = next(module for module in parsed_sources.modules if module.file_path == str(views))
    proposed_text = original_module.source.replace('marker = "café"', 'marker: int = 5')
    assert proposed_text != original_module.source
    proposed_module = SourceModule.from_path_identity(
        PythonModulePathIdentity(views, original_module.module_name), proposed_text,
    ).parse()
    native_types = importlib.import_module('mypy.types')
    for proposed, expected in ((proposed_module, 'builtins.int'), (original_module, 'builtins.str')):
        assert engine.sync_overlay(SourceTexts((proposed,))) is engine
        tokens_after = []
        for view in loaded_views:
            tree = engine._manager.graph[view.module].tree
            token = tree.names['Token'].node
            tokens_after.append(token)
            marker_type = native_types.get_proper_type(token.names['marker'].node.type)
            assert isinstance(marker_type, native_types.Instance), marker_type
            assert marker_type.type.fullname == expected, (view.module, marker_type, expected)
            assert engine._fscache.read(view.address) == proposed.source.encode('latin-1')
            assert engine._fscache.stat_or_none_cache[view.address] is engine._fscache.stat_or_none_cache[str(views)]
            assert not Path(view.address).exists()
        assert len({id(token) for token in tokens_after}) == len(loaded_views)
        assert engine.receiver_types((span,))[span] == inferred
        print('ACTUAL_ALL_ACTIVE_ALIAS_EDIT', expected, [token.fullname for token in tokens_after], flush=True)
    original_registry = next(module for module in parsed_sources.modules if module.file_path == str(registry))
    registry_proposal = SourceModule.from_path_identity(
        PythonModulePathIdentity(registry, 'registry'), original_registry.source + 'fresh = short.Token()\n',
    ).parse()
    assert engine.sync_overlay(SourceTexts((registry_proposal,))) is engine
    fresh_call = [node for node in ast.walk(registry_proposal.module) if isinstance(node, ast.Call)][-1]
    fresh_span = ReceiverSpan(str(registry), fresh_call.lineno, fresh_call.col_offset, fresh_call.end_lineno, fresh_call.end_col_offset)
    fresh_answer = engine.receiver_types((fresh_span,))[fresh_span]
    assert isinstance(fresh_answer, InferredReceiverType), fresh_answer
    assert fresh_answer.classes == ('plugin_pkg.views.Token',), fresh_answer
    raw_fresh = engine._file_raw_types(str(registry))[(fresh_span.line, fresh_span.column, fresh_span.end_line, fresh_span.end_column)]
    assert native_types.get_proper_type(raw_fresh).type.fullname == 'plugin_pkg.views.Token'
    assert engine._state_by_path[str(registry)] is engine._manager.graph['registry']
    assert engine._manager.graph['registry'].xpath == engine._compiler_sources.paths.by_module['registry'].address
    print('ACTUAL_UPDATED_ORIGINAL_RECEIVER', fresh_span, fresh_answer, flush=True)
    assert engine.sync_overlay(SourceTexts((original_registry,))) is engine
    original_urls = next(module for module in parsed_sources.modules if module.file_path == str(plugin / 'urls.py'))
    retired_registry = SourceModule.from_path_identity(
        PythonModulePathIdentity(registry, 'registry'),
        'from plugin_pkg import views as short\nok: short.Token = short.Token()\n',
    ).parse()
    retired_urls = SourceModule.from_path_identity(
        PythonModulePathIdentity(plugin / 'urls.py', 'plugin_pkg.urls'), 'selected = None\n',
    ).parse()
    original_graph_names = frozenset(engine._manager.graph)
    available_before = {
        view.address: engine._fscache.read(view.address)
        for view in engine._compiler_sources.paths.namespaces
        if view.address in engine._fscache.read_cache
        and view.original not in {str(registry), str(plugin / 'urls.py')}
    }
    assert engine.sync_overlay(SourceTexts((retired_registry, retired_urls))) is engine
    assert 'host_pkg.plugins.plugin_pkg.views' not in engine._manager.graph
    assert 'host_pkg.plugins.plugin_pkg' not in engine._manager.graph
    assert 'host_pkg.plugins' not in engine._manager.graph
    assert all(engine._fscache.read(address) == data for address, data in available_before.items())
    replacements = {module.file_path: module for module in (retired_registry, retired_urls)}
    proposed_sources = SourceTexts(tuple(
        replacements.get(module.file_path, module) for module in parsed_sources.modules
    ))
    fresh_engine = FineGrainedTypeChecker.seeded(proposed_sources)
    assert isinstance(fresh_engine, FineGrainedTypeChecker), fresh_engine.status
    assert frozenset(engine._manager.graph) == frozenset(fresh_engine._manager.graph)
    assert set(engine._manager.graph['host_pkg'].tree.names) == set(fresh_engine._manager.graph['host_pkg'].tree.names)
    retired_call = next(node for node in ast.walk(retired_registry.module) if isinstance(node, ast.Call))
    retired_span = ReceiverSpan(str(registry), retired_call.lineno, retired_call.col_offset, retired_call.end_lineno, retired_call.end_col_offset)
    assert engine.receiver_types((retired_span,))[retired_span] == fresh_engine.receiver_types((retired_span,))[retired_span]
    print('ACTUAL_NATIVE_INSTANCE_RETIREMENT', sorted(original_graph_names - frozenset(engine._manager.graph)), 'graph/parent/receiver equal fresh', flush=True)
    fresh_engine.stop()
    assert engine.sync_overlay(SourceTexts((original_registry, original_urls))) is engine
    assert frozenset(engine._manager.graph) == original_graph_names
    assert engine.receiver_types((span,))[span] == inferred
    assert all(engine._fscache.read(address) == data for address, data in available_before.items())
    print('ACTUAL_NATIVE_REIMPORT retained providers; original graph and receiver restored', flush=True)
    reselected_module = SourceModule.from_path_identity(
        PythonModulePathIdentity(views, 'host_pkg.plugins.plugin_pkg.views'), original_module.source,
    ).parse()
    reselected_sources = SourceTexts(tuple(
        reselected_module if module.file_path == str(views) else module
        for module in parsed_sources.modules
    ))
    before_selection = engine._compiler_sources.paths
    before_graph = frozenset(engine._manager.graph)
    assert engine.sync_corpus(reselected_sources) is None
    assert engine._compiler_sources.paths is before_selection
    assert frozenset(engine._manager.graph) == before_graph
    assert all(engine._fscache.read(address) == data for address, data in available_before.items())
    reselected_engine = FineGrainedTypeChecker.seeded(reselected_sources)
    assert isinstance(reselected_engine, FineGrainedTypeChecker), reselected_engine.status
    assert reselected_engine._state_by_path[str(views)] is reselected_engine._manager.graph['host_pkg.plugins.plugin_pkg.views']
    assert reselected_engine.receiver_types((span,))[span] == inferred
    assert 'plugin_pkg.views' not in reselected_engine._manager.graph
    assert reselected_engine.sync_corpus(parsed_sources) is None
    reselected_engine.stop()
    assert engine.receiver_types((span,))[span] == inferred
    assert engine._state_by_path[str(views)] is engine._manager.graph[original_module.module_name]
    print('ACTUAL_CANONICAL_RESELECTION roster changes native grants; old graph/bytes unchanged; fresh selected state/receiver qualified', flush=True)
    assert engine._rebuild_whole_scan()
    rebuilt_answer = engine.receiver_types((span,))[span]
    assert rebuilt_answer == inferred, (rebuilt_answer, inferred)
    print('ACTUAL_INCREMENTAL_WHOLE_REBUILD', rebuilt_answer, flush=True)
    engine.stop()
    scoped = FineGrainedTypeChecker.seeded(
        parsed_sources, AskedFilesRequest(frozenset((str(registry),))),
    )
    assert isinstance(scoped, FineGrainedTypeChecker), scoped.status
    assert len(scoped._build_scope.unbuilt(scoped._path_by_module)) > 32
    assert not any(name in scoped._manager.graph for name, _path in extra_entries)
    assert scoped.receiver_types((span,))[span] == inferred
    small_name, small_path = extra_entries[0]
    small_module = next(module for module in parsed_sources.modules if module.file_path == str(small_path))
    small_call = next(node for node in ast.walk(small_module.module) if isinstance(node, ast.Call))
    small_coords = (small_call.lineno, small_call.col_offset, small_call.end_lineno, small_call.end_col_offset)
    small_span = ReceiverSpan(str(small_path), *small_coords)
    small_answer = scoped.receiver_types((small_span,))[small_span]
    assert not scoped._failed, scoped.status
    assert scoped._state_by_path[str(small_path)] is scoped._manager.graph[small_name]
    assert small_coords in scoped._file_raw_types(str(small_path))
    assert isinstance(small_answer, InferredReceiverType) and small_answer.classes == (f'{small_name}.Edge',), small_answer
    assert not any(name in scoped._manager.graph for name, _path in extra_entries[1:])
    print('ACTUAL_SMALL_REQUEST_GROWTH', small_span, small_answer, 'native raw type; other39 entries absent', flush=True)
    assert scoped._grow_to_whole_scan()
    assert all(name in scoped._manager.graph for name, _path in extra_entries)
    edge_name, edge_path = extra_entries[0]
    edge_module = next(module for module in parsed_sources.modules if module.file_path == str(edge_path))
    edge_call = next(node for node in ast.walk(edge_module.module) if isinstance(node, ast.Call))
    edge_span = ReceiverSpan(str(edge_path), edge_call.lineno, edge_call.col_offset, edge_call.end_lineno, edge_call.end_col_offset)
    edge_answer = scoped.receiver_types((edge_span,))[edge_span]
    assert isinstance(edge_answer, InferredReceiverType), edge_answer
    assert edge_answer.classes == (f'{edge_name}.Edge',), edge_answer
    assert scoped.receiver_types((span,))[span] == inferred
    print('ACTUAL_CLOSURE_TO_WHOLE', len(extra_entries), edge_span, edge_answer, flush=True)
    scoped.stop()
assert views.read_bytes() == b'raise RuntimeError("live source changed")\n'
print('VIRTUAL_ONLY exact retained Latin-1/CRLF, captured nanoseconds, original cache stat; actual cold errors and both receiver scopes restore original paths.', flush=True)
print('EXIT=0', flush=True)
