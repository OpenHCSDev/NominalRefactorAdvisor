"""Exercise catalog replacement through actual source/session/native consumers."""
import ast
import runpy
import sys

# The existing real-source driver also requalifies alias edits and retirement.
product = runpy.run_path(str(__file__).replace('catalog-frontier-control.py', 'product-source-control.py'))
SourceTexts = product['SourceTexts']
SourceModule = product['SourceModule']
PythonModulePathIdentity = product['PythonModulePathIdentity']
FineGrainedTypeChecker = product['FineGrainedTypeChecker']
TypeCheckerSession = product['TypeCheckerSession']
BuiltTypeChecker = product['BuiltTypeChecker']
ReceiverSpan = product['ReceiverSpan']
InferredReceiverType = product['InferredReceiverType']
corpus = product['corpus']
original = product['parsed_sources']
secondary = product['secondary']
new_path = secondary / 'brandnew.py'
text = 'class Added:\n    pass\nselected = Added()\n'
new_module = SourceModule.from_path_identity(PythonModulePathIdentity(new_path, 'brandnew'), text).parse()
old_module = next(m for m in original.modules if m.module_name == 'isolated0')
rebound = SourceModule.from_path_identity(PythonModulePathIdentity(new_path, 'isolated0'), text).parse()
for label, proposed, target, expected in (
    ('NEW_NAME_AND_ORIGINAL', SourceTexts((*original.modules, new_module)), new_module, 'brandnew.Added'),
    ('REBOUND_ORIGINAL', SourceTexts(tuple(rebound if m is old_module else m for m in original.modules)), rebound, 'isolated0.Added'),
):
    with corpus.activated():
        engine = FineGrainedTypeChecker.seeded(original)
        assert isinstance(engine, FineGrainedTypeChecker), engine.status
        before = (dict(engine._path_by_module), dict(engine._text_by_module), engine._compiler_sources.paths, frozenset(engine._manager.graph))
        assert engine.sync_corpus(proposed) is None
        after = (dict(engine._path_by_module), dict(engine._text_by_module), engine._compiler_sources.paths, frozenset(engine._manager.graph))
        assert before == after, label
        call = next(n for n in ast.walk(target.module) if isinstance(n, ast.Call))
        span = ReceiverSpan(target.file_path, call.lineno, call.col_offset, call.end_lineno, call.end_col_offset)
        fresh = TypeCheckerSession.started(proposed)
        assert isinstance(fresh, BuiltTypeChecker), fresh.status
        answer = fresh.receiver_types((span,))[span]
        assert isinstance(answer, InferredReceiverType) and answer.classes == (expected,), answer
        assert fresh.inferred[span] == answer, 'receiver must be exported by the native build, not AST fallback'
        assert not new_path.exists()
        print(label, 'existing native engine unchanged; actual fresh native receiver', answer, flush=True)
        fresh.stop()
        engine.stop()
print('CATALOG_FRONTIER_EXIT=0', flush=True)
