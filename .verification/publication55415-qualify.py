"""Rehearse the final declaration-derived launch bytes, retaining earlier controls."""
import json
from pathlib import Path
import subprocess
from nominal_refactor_advisor.runtime_install import RuntimeBuild, RuntimePublication
from nominal_refactor_advisor.runtime_layout import RuntimeLayout

root = Path('/home/ts/.cache/agent-scratch/sol-nra-publication-55415-qualified')
root.mkdir()
layout = RuntimeLayout(root / 'home', root / 'bin')
revision = subprocess.run(['git', 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
build = RuntimeBuild(layout=layout, source=str(Path.cwd()), revision=revision,
                     cache_home=root / 'cache', command_timeout=240)
with layout.writing() as writer:
    ref = build.build()
    (root / 'candidate.json').write_text(json.dumps({'root': str(ref.root), 'revision': revision}))
    build.run([ref.python, '-I', '-m', 'pip', '--isolated', 'install', '--no-deps',
               '--force-reinstall', 'metaclass-registry==0.5.2'], cwd=ref.root)
    try:
        RuntimePublication(layout, ref, build).publish(writer)
    except subprocess.CalledProcessError as error:
        assert error.returncode != 0 and not layout.current.exists()
        print('NEGATIVE_PUBLICATION_REJECTED', error.returncode, flush=True)
    else:
        raise AssertionError('same-version wrong-source publication was accepted')
    build.run([ref.python, '-I', '-m', 'pip', '--isolated', 'uninstall', '-y', 'metaclass-registry'], cwd=ref.root)
    build.run([ref.python, '-I', '-m', 'pip', '--isolated', 'install', '--no-deps',
               '--requirement', ref.artifacts / 'requirements.txt'], cwd=ref.root)
    RuntimePublication(layout, ref, build).publish(writer)
    assert layout.current.resolve() == ref.root
(root / 'result.json').write_text(json.dumps({'revision': revision, 'runtime': str(ref.root),
    'negative_publication_rejected': True, 'positive_isolated_publication': True}))
print('QUALIFIED_PUBLICATION_CHAIN', ref.root, flush=True)
