"""Separate selected-entry removal from actual submitted-provider removal."""
import runpy

context = runpy.run_path(str(__file__).replace('provider-removal-control.py', 'catalog-frontier-control.py'))
p = context['product']
SourceTexts = p['SourceTexts']
FineGrainedTypeChecker = p['FineGrainedTypeChecker']
SubmittedSourceCorpus = p['SubmittedSourceCorpus']
corpus = p['corpus']
original = p['parsed_sources']
views = p['views']
reduced = SourceTexts(tuple(m for m in original.modules if m.file_path != str(views)))
with corpus.activated():
    simple = FineGrainedTypeChecker.seeded(original)
    assert isinstance(simple, FineGrainedTypeChecker), simple.status
    simple_reduced = SourceTexts(tuple(m for m in original.modules if m.module_name != 'isolated0'))
    provider = simple._compiler_sources.paths.by_module['isolated0']
    retained = simple._fscache.read(provider.address)
    before = (simple._compiler_sources.paths, frozenset(simple._manager.graph))
    assert simple.sync_corpus(simple_reduced) is None
    assert before == (simple._compiler_sources.paths, frozenset(simple._manager.graph))
    assert simple._fscache.read(provider.address) == retained
    fresh_simple = FineGrainedTypeChecker.seeded(simple_reduced)
    assert isinstance(fresh_simple, FineGrainedTypeChecker), fresh_simple.status
    assert 'isolated0' not in fresh_simple._manager.graph
    assert fresh_simple._fscache.read(provider.original) == retained
    assert fresh_simple.sync_corpus(original) is None
    restored = FineGrainedTypeChecker.seeded(original)
    assert isinstance(restored, FineGrainedTypeChecker), restored.status
    assert 'isolated0' in restored._manager.graph
    restored.stop()
    fresh_simple.stop()
    simple.stop()
    print('ENTRY_ONLY_NATIVE_GRANT_CHANGE original bytes retained; fresh native readdition passes', flush=True)
for physical in (False, True):
    with corpus.activated():
        engine = FineGrainedTypeChecker.seeded(original)
        assert isinstance(engine, FineGrainedTypeChecker), engine.status
    if physical:
        views.unlink()
        inputs = SubmittedSourceCorpus.capture((p['root'], p['plugin_root'], p['secondary']))
    else:
        inputs = corpus
    with inputs.activated():
        before = (dict(engine._path_by_module), dict(engine._text_by_module), engine._compiler_sources.paths, frozenset(engine._manager.graph))
        assert engine.sync_corpus(reduced) is None
        assert before == (dict(engine._path_by_module), dict(engine._text_by_module), engine._compiler_sources.paths, frozenset(engine._manager.graph))
        fresh = FineGrainedTypeChecker.seeded(reduced)
        assert isinstance(fresh, FineGrainedTypeChecker), fresh.status
        aliases = engine._compiler_sources.paths.by_original[str(views)]
        if physical:
            assert all(v.module not in fresh._manager.graph for v in aliases)
            assert str(views) not in fresh._compiler_sources.paths.native_originals.values()
            assert not fresh._fscache.isfile(str(views))
        else:
            assert 'plugin_pkg.views' not in fresh._manager.graph
            assert 'host_pkg.plugins.plugin_pkg.views' in fresh._manager.graph
            assert fresh.receiver_types((p['span'],))[p['span']] == p['inferred']
            available = fresh._compiler_sources.paths.by_original[str(views)]
            assert all(fresh._fscache.read(v.address) == p['content'] for v in available)
        print('PHYSICAL_PROVIDER_REMOVAL' if physical else 'ENTRY_REMOVAL_RETAINS_PROVIDER', 'old engine unchanged; fresh native grants/graph qualified', flush=True)
        fresh.stop()
        engine.stop()
print('PROVIDER_REMOVAL_EXIT=0', flush=True)
