"""Qualify all generated config imports in the real P115 assay.

Every endpoint uses immutable producer, bootstrap and generator revisions.
Default execution is read-only; only an explicit --apply writes the consumer.
"""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    ClassFrameProjection,
    GitClassDecorationBindingSource,
    GitDeclarationSource,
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
    parser.add_argument("--provider-revision", required=True)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--consumer-revision", required=True)
    parser.add_argument("--generator-repository", type=Path, required=True)
    parser.add_argument("--generator-revision", required=True)
    parser.add_argument("--support-repository", type=Path, required=True)
    parser.add_argument("--support-revision", required=True)
    parser.add_argument("--after-support-repository", type=Path, required=True)
    parser.add_argument("--after-support-revision", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    before = GitModuleSource(str(args.consumer), "v0.8.10", "openhcs/core/config/pipeline_config.py")
    after_root = GitModuleSource(str(args.provider), args.provider_revision, "src/arraypipe/config/pipeline_config.py")
    after_section = GitModuleSource(
        str(args.provider), args.provider_revision, "src/arraypipe/dataset_sources/source_bindings_config.py"
    )
    after_dtype = GitModuleSource(
        str(args.provider), args.provider_revision, "src/arraypipe/array_steps/function_step.py"
    )
    after_stream = GitModuleSource(
        str(args.provider), args.provider_revision, "src/arraypipe/config/streaming_config_base.py"
    )
    after_viewer = GitModuleSource(
        str(args.consumer), args.consumer_revision, "openhcs/runtime/viewer/viewer_streaming_configs.py"
    )
    bootstrap = GitModuleSource(
        str(args.consumer), args.consumer_revision, "openhcs/__init__.py"
    )
    generator_module = GitModuleSource(
        str(args.generator_repository), args.generator_revision, "src/objectstate/lazy_factory.py"
    )
    before_support = GitModuleSource(
        str(args.support_repository), args.support_revision, "src/polystore/config.py"
    )
    after_support = GitModuleSource(
        str(args.after_support_repository), args.after_support_revision, "src/polystore/config.py"
    )
    root_projection = ClassFrameProjection(
        producer_local="new_class", export_local="lazy_global_class", registration_local="target_class"
    )
    section_projection = ClassFrameProjection(
        producer_local="actual_cls", export_local="lazy_class", registration_local="target_config_class"
    )
    root_generator = GitGeneratorFunction(generator_module, "_inject_multiple_fields_into_dataclass")
    section_generator = GitGeneratorFunction(
        generator_module, "create_global_default_decorator.global_default_decorator.decorator"
    )
    selections = (
        ("PipelineConfig", GitDeclarationSource(before, "GlobalPipelineConfig"), after_root, root_generator, root_projection),
        ("LazySourceBindingsConfig", GitDeclarationSource(before, "SourceBindingsConfig"), after_section, section_generator, section_projection),
        ("LazyStepSourceBindingsConfig", GitDeclarationSource(before, "StepSourceBindingsConfig"), after_section, section_generator, section_projection),
        ("LazyDtypeConfig", GitDeclarationSource(before, "DtypeConfig"), after_dtype, section_generator, section_projection),
        ("LazyPartitionFilterConfig", GitDeclarationSource(before, "PartitionFilterConfig"), after_stream, section_generator, section_projection),
        ("LazyStepPartitionFilterConfig", GitDeclarationSource(before, "StepPartitionFilterConfig"), after_stream, section_generator, section_projection),
        ("LazyStreamingDefaults", GitDeclarationSource(before, "StreamingDefaults"), after_stream, section_generator, section_projection),
        ("LazyFijiDisplayConfig", GitClassDecorationBindingSource(before, "FijiDisplayConfig"), after_viewer, section_generator, section_projection),
        ("LazyNapariDisplayConfig", GitClassDecorationBindingSource(before, "NapariDisplayConfig"), after_viewer, section_generator, section_projection),
        ("LazyFijiStreamingConfig", GitDeclarationSource(before, "FijiStreamingConfig"), after_viewer, section_generator, section_projection),
        ("LazyNapariStreamingConfig", GitDeclarationSource(before, "NapariStreamingConfig"), after_viewer, section_generator, section_projection),
    )
    runtime = GitGeneratedBindingRuntime(args.python, args.workspace)
    moves = []
    for name, producer, destination, generator, projection in selections:
        before_family = GitGeneratedBindingFamily(
            generator=generator, registration_owner=GitDeclarationSource(before, "GlobalPipelineConfig"),
            projection=projection, support_modules=(before_support,),
        )
        after_family = GitGeneratedBindingFamily(
            generator=generator, registration_owner=GitDeclarationSource(after_root, "GlobalPipelineConfig"),
            projection=projection, support_modules=(bootstrap, after_support),
        )
        moves.append(RecordedGitGeneratedClassMove(
            GitGeneratedClassBindingSource(
                producer=producer, family=before_family, name=name, published_namespace=before,
            ),
            GitGeneratedClassBindingSource(
                producer=GitDeclarationSource(destination, producer.name), family=after_family,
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
