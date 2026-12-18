"""Preview selected generated config cutovers on the real P115 assay.

This qualifies the root injection and section decorator witnesses across
repositories. Other config-export owners remain outside this selection.
"""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitDeclarationSource,
    ClassFrameProjection,
    GitGeneratedBindingFamily,
    GitGeneratedBindingRuntime,
    GitGeneratedClassBindingSource,
    GitGeneratorFunction,
    GitModuleSource,
    ReconcileGitGeneratedClassImportsOperation,
    RecordedGitGeneratedClassMove,
    run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--generator-repository", type=Path, required=True)
    parser.add_argument("--generator-revision", required=True)
    parser.add_argument("--support-repository", type=Path, required=True)
    parser.add_argument("--support-revision", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    before = GitModuleSource(str(args.consumer), "v0.8.10", "openhcs/core/config/pipeline_config.py")
    after_root = GitModuleSource(str(args.provider), "b6f02ea", "src/arraypipe/config/pipeline_config.py")
    after_section = GitModuleSource(
        str(args.provider), "b6f02ea", "src/arraypipe/dataset_sources/source_bindings_config.py"
    )
    generator_module = GitModuleSource(
        str(args.generator_repository), args.generator_revision, "src/objectstate/lazy_factory.py"
    )
    support = GitModuleSource(str(args.support_repository), args.support_revision, "src/polystore/config.py")

    def family(owner: GitModuleSource, scope: str, producer: str, exported: str, registration: str,
               supports: tuple[GitModuleSource, ...] = ()) -> GitGeneratedBindingFamily:
        return GitGeneratedBindingFamily(
            generator=GitGeneratorFunction(generator_module, scope),
            registration_owner=GitDeclarationSource(owner, "GlobalPipelineConfig"),
            projection=ClassFrameProjection(
                producer_local=producer, export_local=exported, registration_local=registration,
            ),
            support_modules=supports,
        )

    runtime = GitGeneratedBindingRuntime(args.python, args.workspace)
    moves = []
    selections = (
        ("PipelineConfig", "GlobalPipelineConfig", after_root,
         "_inject_multiple_fields_into_dataclass", "new_class", "lazy_global_class", "target_class"),
        ("LazySourceBindingsConfig", "SourceBindingsConfig", after_section,
         "create_global_default_decorator.global_default_decorator.decorator", "actual_cls", "lazy_class", "target_config_class"),
        ("LazyStepSourceBindingsConfig", "StepSourceBindingsConfig", after_section,
         "create_global_default_decorator.global_default_decorator.decorator", "actual_cls", "lazy_class", "target_config_class"),
    )
    for name, producer, destination, scope, producer_local, export_local, registration_local in selections:
        before_family = family(before, scope, producer_local, export_local, registration_local, (support,))
        after_family = family(after_root, scope, producer_local, export_local, registration_local)
        moves.append(RecordedGitGeneratedClassMove(
            GitGeneratedClassBindingSource(
                producer=GitDeclarationSource(before, producer), family=before_family,
                name=name, published_namespace=before,
            ),
            GitGeneratedClassBindingSource(
                producer=GitDeclarationSource(destination, producer), family=after_family,
                name=name, published_namespace=destination,
            ),
        ))
    result = run_codemod(
        ReconcileGitGeneratedClassImportsOperation(
            caller_root=str(args.consumer), moves=tuple(moves), runtime=runtime,
        ),
        paths=(args.consumer / "tools/p115_assay/nuclei_component_site03.py",),
        auto_context=False, apply=args.apply, max_seconds=300,
    )
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
