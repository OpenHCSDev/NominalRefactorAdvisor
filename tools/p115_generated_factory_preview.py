"""Read-only factory-export reconciliation for the real P115 memory consumer."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitFactoryReturnBindingFamily,
    GitFactoryReturnBindingSource,
    GitGeneratedBindingRuntime,
    GitGeneratorFunction,
    GitModuleSource,
    RecordedGitFactoryReturnMove,
    ReconcileGitFactoryReturnImportsOperation,
    run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    before = GitModuleSource(str(args.consumer), args.before, "openhcs/core/memory/__init__.py")
    after = GitModuleSource(str(args.provider), args.after, "src/arraypipe/memory/__init__.py")
    before_family = GitFactoryReturnBindingFamily(generator=GitGeneratorFunction(
        GitModuleSource(str(args.consumer), args.before, "openhcs/core/memory/decorators.py"),
        "_with_openhcs_metadata",
    ))
    after_family = GitFactoryReturnBindingFamily(generator=GitGeneratorFunction(
        GitModuleSource(str(args.provider), args.after, "src/arraypipe/memory/decorators.py"),
        "_with_callable_metadata",
    ))
    runtime = GitGeneratedBindingRuntime(args.python, args.workspace)
    observed = runtime.observe(after, after_family, after_family.generator.module)
    print("Observed destination family:", observed, flush=True)
    moves = tuple(RecordedGitFactoryReturnMove(
        GitFactoryReturnBindingSource(before, before_family, item.name),
        GitFactoryReturnBindingSource(after, after_family, item.name),
    ) for item in observed)
    result = run_codemod(
        ReconcileGitFactoryReturnImportsOperation(
            caller_root=str(args.consumer), moves=moves, runtime=runtime,
        ),
        paths=(args.consumer / "tools/p115_assay/component_preserving_nuclei_3d.py",),
        auto_context=False, apply=args.apply, max_seconds=300,
    )
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
