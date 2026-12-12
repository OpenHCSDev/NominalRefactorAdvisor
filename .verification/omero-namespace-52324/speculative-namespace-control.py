"""Exercise the real speculative child and deferred native namespace updates."""
import ast
import runpy

context = runpy.run_path(str(__file__).replace('speculative-namespace-control.py', 'provider-removal-control.py'))
p = context['p']
SourceTexts = p['SourceTexts']
SourceModule = p['SourceModule']
Identity = p['PythonModulePathIdentity']
Engine = p['FineGrainedTypeChecker']
Span = p['ReceiverSpan']
original = p['parsed_sources']
corpus = p['corpus']
replacements = {}
spans = []
for index in range(4):
    old = next(m for m in original.modules if m.module_name == f'isolated{index}')
    extra = f'\nclass Fresh{index}:\n    def run(self) -> int:\n        return {index}\nfresh{index} = Fresh{index}()\nfresh{index}.run()\n'
    proposed = SourceModule.from_path_identity(Identity(p['Path'](old.file_path), old.module_name), old.source + extra).parse()
    replacements[old.file_path] = proposed
    call = [n for n in ast.walk(proposed.module) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)][-1]
    receiver = call.func.value
    spans.append(Span(old.file_path, receiver.lineno, receiver.col_offset, receiver.end_lineno, receiver.end_col_offset))
old_views = next(m for m in original.modules if m.file_path == str(p['views']))
new_views = SourceModule.from_path_identity(Identity(p['views'], old_views.module_name), old_views.source.replace('marker = "café"', 'marker: int = 5')).parse()
replacements[old_views.file_path] = new_views
proposed_sources = SourceTexts(tuple(replacements.get(m.file_path, m) for m in original.modules))
first = replacements[spans[0].file_path]
followup = SourceModule.from_path_identity(Identity(p['Path'](first.file_path), first.module_name), first.source + 'followup0: str = "ready"\n').parse()
final_sources = SourceTexts(tuple(followup if m.file_path == first.file_path else m for m in proposed_sources.modules))
with corpus.activated():
    engine = Engine.seeded(original)
    assert isinstance(engine, Engine), engine.status
    changed = [(m.module_name, m.file_path, m.source) for m in replacements.values()]
    assert engine._partition_independent_delta(changed) is not None
    try:
        engine.start_speculative_sync(proposed_sources)
        assert engine._pending_presync is not None
        engine.send_speculative_followup(final_sources)
        assert engine.sync_corpus(final_sources) is engine
        assert engine._pending_presync is None
        assert engine._deferred_split_delta, 'must consume actual child results, not just local sync'
        fresh = Engine.seeded(final_sources)
        assert isinstance(fresh, Engine), fresh.status
        answers = engine.receiver_types(spans)
        assert answers == fresh.receiver_types(spans)
        for index, span in enumerate(spans):
            assert answers[span].classes == (f'isolated{index}.Fresh{index}',), answers[span]
        assert engine._flush_deferred_split_delta()
        assert not engine._deferred_split_delta
        assert set(engine._manager.graph) == set(fresh._manager.graph)
        types = p['native_types']
        assert types.get_proper_type(engine._manager.graph['isolated0'].tree.names['followup0'].node.type).type.fullname == 'builtins.str'
        for view in engine._compiler_sources.paths.by_original[str(p['views'])]:
            if view.module in engine._manager.graph:
                token = engine._manager.graph[view.module].tree.names['Token'].node
                assert types.get_proper_type(token.names['marker'].node.type).type.fullname == 'builtins.int'
        fresh.stop()
        print('ACTUAL_SPECULATIVE_SPLIT_AND_FOLLOWUP child answer consumption, native followup/alias flush and fresh graph/receiver agreement', flush=True)
    finally:
        engine.cancel_speculative_sync()
        engine.stop()
    negative = Engine.seeded(original)
    assert isinstance(negative, Engine), negative.status
    try:
        novel = SourceModule.from_path_identity(Identity(p['secondary'] / 'new_spec.py', 'new_spec'), 'class New:\n    pass\n').parse()
        two_edits = {m.file_path: m for m in list(replacements.values())[:2]}
        catalog_changed = SourceTexts((*tuple(two_edits.get(m.file_path, m) for m in original.modules), novel))
        negative.start_speculative_sync(catalog_changed)
        assert negative._pending_presync is None
        assert negative.sync_corpus(catalog_changed) is None
        print('SPECULATIVE_CATALOG_CHANGE no child created; native preparation required', flush=True)
    finally:
        negative.cancel_speculative_sync()
        negative.stop()
print('SPECULATIVE_NAMESPACE_EXIT=0', flush=True)
