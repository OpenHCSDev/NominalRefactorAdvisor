"""Validate the installed wheel and compiler inside an unpublished runtime."""

from __future__ import annotations

import argparse
import hashlib
import os
from importlib.metadata import distribution
from pathlib import Path
import sys
from types import FunctionType

from mypy.api import run as run_mypy

from nominal_refactor_advisor import runtime_layout
from nominal_refactor_advisor.native_compilation import NativePythonCompilation
from nominal_refactor_advisor.runtime_dependency_sources import RuntimeDependencySources
from nominal_refactor_advisor.runtime_layout import RuntimeManifest, RuntimeRef
from nominal_refactor_advisor.runtime_scripts import install_isolated_scripts


def process_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("repository")
    parser.add_argument("package")
    parser.add_argument("wheel_sha256")
    args = parser.parse_args()
    ref = RuntimeRef.running()
    if ref.manifest_path.exists():
        raise FileExistsError(f"{ref.root}: refusing to mutate a recorded runtime")
    source_path = Path(runtime_layout.__file__).resolve(strict=True)
    if not source_path.is_relative_to(ref.root):
        raise ValueError(f"Runtime imported {source_path} outside {ref.root}")
    package = distribution(args.package)
    if not Path(str(package.locate_file(""))).resolve().is_relative_to(ref.root):
        raise ValueError(f"Distribution {args.package} is outside {ref.root}")
    RuntimeDependencySources(ref).check()

    install_isolated_scripts(ref.python, ref.python.parent, package.entry_points)
    for entry in package.entry_points:
        if entry.group == "console_scripts":
            if not callable(entry.load()):
                raise TypeError(f"Declared script {entry.name} has no callable target")
            print(f"Loaded declared script {entry.name}: {entry.value}", file=sys.stderr)

    implementation = RuntimeManifest.to_json
    if not isinstance(implementation, FunctionType):
        raise TypeError("Manifest serialization has no native Python implementation")
    compilation = NativePythonCompilation.from_function(implementation)
    definition = compilation.function_definition(implementation)
    print(f"Native compiler rejoined {definition.name} at {source_path}", file=sys.stderr)
    stdout, stderr, status = run_mypy([
        "--no-incremental", "--cache-dir", os.devnull, "-m", runtime_layout.__name__,
    ])
    print(stdout, end="", file=sys.stderr)
    print(stderr, end="", file=sys.stderr)
    if status:
        raise RuntimeError(f"Installed compiler check exited {status}")
    tag = sys.implementation.cache_tag
    if tag is None:
        raise ValueError("Runtime Python has no compiler cache tag")
    with ref.environment_path.open("rb") as environment:
        environment_sha256 = hashlib.file_digest(environment, "sha256").hexdigest()
    manifest = RuntimeManifest(
        revision=args.revision,
        repository=args.repository,
        package=package.metadata["Name"],
        wheel_sha256=args.wheel_sha256,
        environment_sha256=environment_sha256,
        python_tag=tag,
    )
    # Candidate-local assets are prepared by this wheel, not the older builder
    # installing it. That makes an installed runtime able to upgrade itself.
    ref.skills.symlink_to(ref.locate_skills(package).resolve(strict=True), target_is_directory=True)
    manifest.write(ref.manifest_path)
    print(manifest.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(process_main())
