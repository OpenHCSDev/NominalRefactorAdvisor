"""Qualify generated-binding history against the real P115 OpenHCS consumer."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitDeclarationSource,
    GitBindingInitializer,
    GitGeneratedBindingFamily,
    GitGeneratedBindingRuntime,
    GitGeneratedClassBindingSource,
    GitGeneratorFunction,
    GitModuleSource,
    RecordedGitGeneratedClassMove,
    ReconcileGitGeneratedClassImportsOperation,
    run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--generator-repository", type=Path, required=True)
    parser.add_argument("--generator-revision", required=True)
    parser.add_argument("--support-repository", type=Path, required=True)
    parser.add_argument("--support-revision", required=True)
    parser.add_argument("--initializer-revision", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--workspace", required=True)
    args = parser.parse_args()
    namespace_before = GitModuleSource(
        str(args.provider), args.before, "src/arraypipe/config/pipeline_config.py"
    )
    namespace_after = GitModuleSource(
        str(args.provider), args.after,
        "src/arraypipe/dataset_sources/source_bindings_config.py",
    )
    generator = GitGeneratorFunction(
        GitModuleSource(
            str(args.generator_repository), args.generator_revision,
            "src/objectstate/lazy_factory.py",
        ),
        "create_global_default_decorator.global_default_decorator.decorator",
    )
    before_family = GitGeneratedBindingFamily(
        generator=generator,
        registration_owner=GitDeclarationSource(namespace_before, "GlobalPipelineConfig"),
        producer_local="actual_cls", export_local="lazy_class", registration_local="target_config_class",
        initializers=(GitBindingInitializer(
            GitDeclarationSource(GitModuleSource(
                str(args.consumer), args.initializer_revision, "openhcs/domains/microscopy/axes.py"
            ), "Microscopy"), "Microscopy.activate_entry_point",
        ),),
        support_modules=(GitModuleSource(
            str(args.support_repository), args.support_revision, "src/polystore/config.py"
        ),),
    )
    after_family = GitGeneratedBindingFamily(
        generator=generator,
        registration_owner=GitDeclarationSource(
            GitModuleSource(
                str(args.provider), args.after, "src/arraypipe/config/pipeline_config.py"
            ),
            "GlobalPipelineConfig",
        ),
        producer_local="actual_cls", export_local="lazy_class", registration_local="target_config_class",
    )
    runtime = GitGeneratedBindingRuntime(args.python, args.workspace)
    after_exports = runtime.observe(namespace_after, after_family)
    print("Observed destination family:", after_exports, flush=True)
    moves = tuple(
        RecordedGitGeneratedClassMove(
            before=GitGeneratedClassBindingSource(
                GitDeclarationSource(namespace_before, observation.producer_name),
                before_family, observation.name,
            ),
            after=GitGeneratedClassBindingSource(
                GitDeclarationSource(namespace_after, observation.producer_name),
                after_family, observation.name,
            ),
        )
        for observation in after_exports
    )
    operation = ReconcileGitGeneratedClassImportsOperation(
        caller_root=str(args.consumer), moves=moves, runtime=runtime,
    )
    result = run_codemod(
        operation,
        paths=tuple(args.consumer / part for part in ("openhcs", "benchmark", "scripts", "tests")),
        include_tests=True, auto_context=False, apply=False, max_seconds=300,
    )
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
