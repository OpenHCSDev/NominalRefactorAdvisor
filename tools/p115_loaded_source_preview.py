"""Observe the retained custom callable and preview its import-only cutover."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import GitModuleSource, LoadedSourceFrameProjection, run_codemod
from nominal_refactor_advisor.refactors.generated_binding_history import (
    GitBindingInitializer,
    GitDeclarationSource,
    GitGeneratedBindingRuntime,
    GitGeneratorFunction,
    GitLoadedSourceBindingFamily,
    GitLoadedSourceBindingSource,
    RecordedFunctionSource,
    RecordedGitLoadedSourceMove,
    ReconcileGitLoadedSourceImportsOperation,
)


def binding_source(
    namespace: GitModuleSource,
    manager: GitModuleSource,
    source: RecordedFunctionSource,
    support_modules: tuple[GitModuleSource, ...],
) -> GitLoadedSourceBindingSource:
    """The custom manager owns the same source-loading contract at both commits."""
    family = GitLoadedSourceBindingFamily(
        generator=GitGeneratorFunction(manager, 'CustomFunctionManager._prepare_source'),
        source=source,
        directory_factory=GitBindingInitializer(
            GitDeclarationSource(manager, 'CustomFunctionManager'), 'CustomFunctionManager'
        ),
        projection=LoadedSourceFrameProjection(
            directory_attribute='storage_dir', source_local='code',
            namespace_local='namespace', return_attribute='func',
        ),
        support_modules=support_modules,
    )
    return GitLoadedSourceBindingSource(namespace, family, source.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--consumer', type=Path, required=True)
    parser.add_argument('--caller', type=Path, required=True)
    parser.add_argument('--provider', type=Path, required=True)
    parser.add_argument('--provider-revision', required=True)
    parser.add_argument('--support-revision', required=True)
    parser.add_argument('--before-support-repository', type=Path, required=True)
    parser.add_argument('--before-support-revision', required=True)
    parser.add_argument('--before-source', type=Path, required=True)
    parser.add_argument('--before-sha256', required=True)
    parser.add_argument('--after-source', type=Path, required=True)
    parser.add_argument('--after-sha256', required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--observe-only', action='store_true')
    args = parser.parse_args()
    before_namespace = GitModuleSource(
        str(args.consumer), 'v0.8.10', 'openhcs/processing/custom_functions/__init__.py'
    )
    after_namespace = GitModuleSource(
        str(args.provider), args.provider_revision,
        'src/arraypipe/array_callable/custom_functions/__init__.py',
    )
    before_manager = GitModuleSource(
        str(args.consumer), 'v0.8.10', 'openhcs/processing/custom_functions/manager.py'
    )
    after_manager = GitModuleSource(
        str(args.provider), args.provider_revision,
        'src/arraypipe/array_callable/custom_functions/manager.py',
    )
    before_support = GitModuleSource(
        str(args.before_support_repository), args.before_support_revision, 'src/polystore/__init__.py'
    )
    before_bootstrap = GitModuleSource(str(args.consumer), 'v0.8.10', 'openhcs/__init__.py')
    after_bootstrap = GitModuleSource(str(args.consumer), args.support_revision, 'openhcs/__init__.py')
    name = 'component_preserving_nuclei_3d'
    before = binding_source(
        before_namespace, before_manager,
        RecordedFunctionSource(str(args.before_source), args.before_sha256, name),
        (before_support, before_bootstrap),
    )
    after = binding_source(
        after_namespace, after_manager,
        RecordedFunctionSource(str(args.after_source), args.after_sha256, name),
        (after_bootstrap,),
    )
    runtime = GitGeneratedBindingRuntime(str(args.python), str(args.workspace), timeout_seconds=150)
    for binding in (before, after):
        binding.require_binding(runtime)
        print('OBSERVED', binding.module.path, binding.name, flush=True)
    if args.observe_only:
        return
    operation = ReconcileGitLoadedSourceImportsOperation(
        caller_root=str(args.caller), runtime=runtime,
        moves=(RecordedGitLoadedSourceMove(before, after),),
    )
    result = run_codemod(
        operation, paths=(args.caller,),
        auto_context=False, include_tests=False, apply=False, max_seconds=180,
    )
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
