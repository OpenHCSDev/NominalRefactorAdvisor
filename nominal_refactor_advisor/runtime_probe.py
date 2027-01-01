"""Validate the installed wheel and static class semantics inside an unpublished runtime."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from importlib.metadata import distribution
from pathlib import Path
from types import FunctionType

from mypy.api import run as run_mypy
from python_introspect import extract_module_class_declarations

from nominal_refactor_advisor.runtime_dependency_sources import (
    check_runtime_dependency_sources,
)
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

    runtime_layout_mod = sys.modules[RuntimeManifest.__module__]
    if runtime_layout_mod.__file__ is None:
        raise ValueError("runtime_layout has no __file__")
    source_path = Path(runtime_layout_mod.__file__).resolve(strict=True)
    if not source_path.is_relative_to(ref.root):
        raise ValueError(f"Runtime imported {source_path} outside {ref.root}")

    package = distribution(args.package)
    if not Path(str(package.locate_file(""))).resolve().is_relative_to(ref.root):
        raise ValueError(f"Distribution {args.package} is outside {ref.root}")

    check_runtime_dependency_sources(ref)
    install_isolated_scripts(ref.python, ref.python.parent, package.entry_points)
    for entry in package.entry_points:
        if entry.group == "console_scripts":
            if not callable(entry.load()):
                raise TypeError(f"Declared script {entry.name} has no callable target")
            print(
                f"Loaded declared script {entry.name}: {entry.value}", file=sys.stderr
            )

    implementation = RuntimeManifest.to_json
    if not isinstance(implementation, FunctionType):
        raise TypeError("Manifest serialization has no native Python implementation")
    decls = extract_module_class_declarations(
        source_path.read_text(encoding="utf-8"),
        module_name=RuntimeManifest.__module__,
    )
    manifest_decl = next((d for d in decls if d.simple_name == "RuntimeManifest"), None)
    if manifest_decl is None or "to_json" not in manifest_decl.member_map():
        raise RuntimeError("python-introspect did not extract RuntimeManifest.to_json")

    package_dir = source_path.parent
    mypy_out, mypy_err, mypy_code = run_mypy(
        [
            "--strict-equality",
            "--ignore-missing-imports",
            "--cache-dir",
            os.devnull,
            "--exclude",
            r"skills/nra-refactoring/(docs|examples)/",
            "-p",
            package_dir.name,
        ]
    )
    if mypy_code != 0:
        sys.stderr.write(mypy_out + mypy_err)
        raise SystemExit(mypy_code)

    with ref.environment_path.open("rb") as stream:
        env_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    py_tag = f"py{sys.version_info.major}.{sys.version_info.minor}"
    manifest = RuntimeManifest(
        revision=args.revision,
        repository=args.repository,
        package=args.package,
        wheel_sha256=args.wheel_sha256,
        environment_sha256=env_sha,
        python_tag=py_tag,
    )
    manifest.write(ref.manifest_path)
    ref.skills.symlink_to(
        ref.package_skills.resolve(strict=True), target_is_directory=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(process_main())
