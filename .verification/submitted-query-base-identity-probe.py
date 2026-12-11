"""Fresh complete reader snapshot: primary/context/vendored inputs survive removal."""
import json
import shutil
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus

base = Path('/home/ts/.cache/agent-scratch/sol-nra-diff-receipt') / ('query-readers-' + uuid4().hex)
primary, context, vendor = (base / name for name in ('primary', 'context', 'vendor'))
for root, package in ((primary, 'primary_pkg'), (context, 'context_pkg'), (vendor, 'vendor_pkg')):
    package_root = root / 'src' / package
    package_root.mkdir(parents=True)
    (package_root / '__init__.py').write_text('')
    (package_root / 'model.py').write_text('class Model:\n    value = 3\n')
(primary / 'pyproject.toml').write_text('[project]\nname = "reader-fixture"\nversion = "0"\ndependencies = ["vendor-pkg"]\n[tool.uv.sources]\nvendor-pkg = {path = "../vendor"}\n')
(vendor / 'pyproject.toml').write_text('[project]\nname = "vendor-pkg"\nversion = "0"\n')
(primary / 'src/primary_pkg/model.py').write_text('from vendor_pkg.model import Model\nclass Primary(Model):\n    pass\n')
alias = base / 'selected'
alias.symlink_to(primary, target_is_directory=True)
corpus = SubmittedSourceCorpus.capture((alias, context))
print('CAPTURED_ROOTS', corpus.roots, flush=True)
print('CAPTURED_BASES', corpus._source_root(alias).source_bases, flush=True)
assert corpus._source_root(alias).source_bases, 'Fixture must declare a real vendored source base'
cache = base / 'query-cache'
with corpus.activated():
    first = RepositoryQueryIndex.from_inputs(alias, include_tests=True, cache_dir=cache)
    first_identity = first.captured_identity()
print('FIRST_MODULES', [(module.import_name, module.source_path) for module in first.modules], flush=True)
assert {module.import_name.split('.')[0] for module in first.modules} >= {'primary_pkg', 'context_pkg', 'vendor_pkg'}
shutil.rmtree(primary)
shutil.rmtree(context)
shutil.rmtree(vendor)
alias.unlink()
decoy = base / 'decoy'
decoy.mkdir()
(decoy / 'invalid.py').write_text('invalid live source !!!\n')
alias.symlink_to(decoy, target_is_directory=True)
with corpus.activated():
    second = RepositoryQueryIndex.from_inputs(alias, include_tests=True, cache_dir=cache)
    second_identity = second.captured_identity()
assert first_identity == second_identity
assert first.coverage == second.coverage
print('COMPLETE_QUERY_READER_PASS', len(second.modules), 'HITS', second.cache_hit_count, 'ROOT', second.root, 'COVERAGE', second.coverage, 'FIXTURE', base, flush=True)
(base / 'result.json').write_text(json.dumps({'module_names': [module.import_name for module in second.modules], 'coverage': second.coverage, 'cache_hits': second.cache_hit_count}, indent=2))
