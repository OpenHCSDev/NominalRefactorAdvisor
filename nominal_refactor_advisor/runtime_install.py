"""Build and publish NRA without borrowing an editable checkout or Core's venv."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import os
import shutil
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
from uuid import uuid4

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.runtime_dependency_sources import RuntimeDependencySources
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef, RuntimeWrite


def _base_python() -> Path:
    return Path(sysconfig.get_config_var("EXENAME")).resolve(strict=True)


@dataclass(frozen=True)
class RuntimeBuildSettings:
    """Build policy, exposed by the install and bootstrap commands."""

    command_timeout: float = 300.0
    revision: str = "main"
    python: Path = field(default_factory=_base_python)
    cache_home: Path = field(default_factory=advisor_cache_layout.persistent_cache_home)
    minimum_free_bytes: int = 10 * 1024**3

    @property
    def environment(self) -> dict[str, str]:
        # The wheel must not import a developer checkout through the caller's path.
        environment = {
            key: value for key, value in os.environ.items()
            if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "VIRTUAL_ENV")
        }
        environment[advisor_cache_layout.environment_cache_home_name] = str(self.cache_home)
        return environment

    def run(
        self, argv: Sequence[str | Path], *, cwd: Path, output: Path | None = None,
    ) -> str:
        """One bounded process path; command failures retain their original output."""
        command = [str(part) for part in argv]
        print(f"runtime: {command}", file=sys.stderr, flush=True)
        result = subprocess.run(
            command, cwd=cwd, env=self.environment, check=False,
            timeout=self.command_timeout, stdout=subprocess.PIPE,
            stderr=sys.stderr, text=True,
        )
        if output is None or result.returncode:
            print(result.stdout, end="", file=sys.stderr)
        result.check_returncode()
        if output is not None:
            with output.open("x", encoding="utf-8") as stream:
                stream.write(result.stdout)
        return result.stdout


@dataclass(frozen=True)
class RuntimeBuild(RuntimeBuildSettings):
    """All build inputs belong to this operation; existing roots are untouched."""

    layout: RuntimeLayout = field(kw_only=True)
    source: str = field(kw_only=True)

    def build(self) -> RuntimeRef:
        self.layout.runtimes.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.layout.runtimes).free
        if free < self.minimum_free_bytes:
            raise OSError(f'Runtime build needs {self.minimum_free_bytes} free bytes; {free} available')
        root = self.layout.runtimes / uuid4().hex
        root.mkdir()
        ref = RuntimeRef(root)
        artifacts = ref.artifacts
        artifacts.mkdir()
        repository = artifacts / "repository.git"
        self.run(["git", "clone", "--bare", "--", self.source, repository], cwd=root)
        revision = self.run([
            "git", "--git-dir", repository, "rev-parse", "--verify",
            f"{self.revision}^{{commit}}",
        ], cwd=root).strip()
        origin = self.source
        source_path = Path(self.source).expanduser()
        if source_path.is_dir():
            origin = self.run([
                "git", "-C", source_path, "remote", "get-url", "origin",
            ], cwd=root).strip()
        archive = artifacts / "source.tar"
        self.run([
            "git", "--git-dir", repository, "archive", "--format=tar",
            "--output", archive, revision,
        ], cwd=root)
        source = ref.build_source
        source.mkdir()
        with tarfile.open(archive) as stream:
            stream.extractall(source, filter="data")
        project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))
        package_name: str = project["project"]["name"]
        self.run([self.python, "-I", "-m", "venv", root], cwd=root)
        wheels = artifacts / "wheels"
        self.run([
            ref.python, "-I", "-m", "pip", "--isolated", "wheel", "--no-deps",
            "--wheel-dir", wheels, source,
        ], cwd=root)
        (wheel,) = wheels.glob("*.whl")
        with wheel.open("rb") as stream:
            wheel_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        # pip does not interpret tool.uv.sources. Resolve the declared sources
        # once, retain their exact lock, and install the wheel with those pins.
        self.run([
            ref.python, "-I", "-m", "pip", "--isolated", "install",
            "--disable-pip-version-check", "uv",
        ], cwd=root)
        requirements = artifacts / "requirements.txt"
        self.run([
            ref.python, "-I", "-m", "uv", "export", "--project", source,
            "--python", ref.python, "--upgrade", "--no-dev", "--no-emit-project",
            "--no-hashes", "--output-file", requirements,
        ], cwd=root)
        self.run([
            ref.python, "-I", "-m", "pip", "--isolated", "install",
            "--disable-pip-version-check", "--requirement", requirements, wheel,
        ], cwd=root)
        self.run([
            ref.python, "-I", "-m", "pip", "--isolated", "inspect", "--local",
        ], cwd=root, output=ref.environment_path)
        self.run([
            ref.python, "-I", "-m", RuntimeDependencySources.__module__,
        ], cwd=root)
        self.run([
            ref.python, "-I", "-m", "nominal_refactor_advisor.runtime_probe",
            revision, origin, package_name, wheel_sha256,
        ], cwd=root)
        print(f"Built {revision} at {root}", file=sys.stderr)
        return ref


@dataclass(frozen=True)
class RuntimePublication:
    """Validate a complete candidate before changing its single public pointer."""

    layout: RuntimeLayout
    ref: RuntimeRef
    settings: RuntimeBuildSettings

    def check(self) -> None:
        if not self.ref.root.is_relative_to(self.layout.runtimes.resolve(strict=True)):
            raise ValueError(f"{self.ref.root} is outside {self.layout.runtimes}")
        with self.ref.environment_path.open("rb") as stream:
            actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_digest != self.ref.manifest.environment_sha256:
            raise ValueError(f"{self.ref.root}: installed environment receipt changed")
        self.settings.run([
            self.ref.python, "-I", "-m", RuntimeDependencySources.__module__,
        ], cwd=self.ref.root)
        self.check_skills()
        for name in self.ref.command_names:
            if not self.ref.script(name).is_file():
                raise ValueError(f"{self.ref.root}: missing declared script {name}")
        script_checker = find_spec(f"{__package__}.runtime_scripts")
        if script_checker is None:
            raise ModuleNotFoundError("NRA runtime script checker has no module spec")
        self.settings.run([
            self.ref.python, "-I", "-m", script_checker.name,
        ], cwd=self.ref.root)
        for arguments in (("--help",), ("query", "--help"), ("runtime",)):
            self.settings.run([self.ref.script("nra"), *arguments], cwd=self.ref.root)

    def check_skills(self) -> None:
        if self.ref.skills.resolve(strict=True) != self.ref.package_skills.resolve(strict=True):
            raise ValueError(f'{self.ref.root}: skill route does not point to its installed bundle')

    @staticmethod
    def link(destination: Path, target: Path) -> None:
        temporary = destination.with_name(f'.{destination.name}-{uuid4().hex}')
        temporary.symlink_to(target)
        os.replace(temporary, destination)

    def publish_skills(self, directories: Sequence[Path], writer: RuntimeWrite) -> None:
        writer.require(self.layout)
        self.check_skills()
        if self.ref.root != self.layout.current_ref().root:
            raise ValueError('Skill publication needs the currently active runtime')
        manifests = tuple(self.ref.skills.glob('*/SKILL.md'))
        if not manifests:
            raise ValueError(f'{self.ref.skills}: no declared skills')
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            for manifest in manifests:
                name = manifest.parent.name
                target = self.layout.current / self.ref.skills.relative_to(self.ref.root) / name
                self.link(directory / name, target)
                print(f'{directory / name} -> {target}')

    def publish(self, writer: RuntimeWrite) -> None:
        writer.require(self.layout)
        self.check()
        self.layout.launcher_dir.mkdir(parents=True, exist_ok=True)
        # Routes keep using the previous current while they are prepared. The
        # final pointer swap is activation: a route failure cannot activate a build.
        for name in self.ref.command_names:
            self.link(self.layout.launcher_dir / name, self.layout.command(name))
        self.link(self.layout.current, self.ref.root)
        self.layout.prune_unreferenced_runtimes(writer)
        print(self.ref.manifest.to_json())


def _layout_parser(description: str) -> argparse.ArgumentParser:
    defaults = RuntimeLayout.default()
    policy = RuntimeBuildSettings()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--home", type=Path, default=defaults.home)
    parser.add_argument("--bin-dir", type=Path, default=defaults.launcher_dir)
    parser.add_argument("--command-timeout", type=float, default=policy.command_timeout)
    parser.add_argument("--cache-home", type=Path, default=policy.cache_home)
    return parser


def run_install_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser("Build, validate and publish an independent NRA runtime")
    policy = RuntimeBuildSettings()
    parser.add_argument("source", help="Git URL or checkout to build without editing it")
    parser.add_argument("--revision", default=policy.revision)
    parser.add_argument("--python", type=Path, default=policy.python)
    args = parser.parse_args(argv)
    layout = RuntimeLayout(args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve())
    build = RuntimeBuild(
        layout=layout, source=args.source, revision=args.revision,
        python=args.python, command_timeout=args.command_timeout, cache_home=args.cache_home,
    )
    with layout.writing() as writer:
        layout.prune_unreferenced_runtimes(writer)
        ref = build.build()
        RuntimePublication(layout, ref, build).publish(writer)
    return 0


def run_publish_skills_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser('Publish installed NRA skills into configured agent skill directories')
    parser.add_argument('directories', nargs='+', type=Path)
    args = parser.parse_args(argv)
    layout = RuntimeLayout(args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve())
    settings = RuntimeBuildSettings(command_timeout=args.command_timeout, cache_home=args.cache_home)
    with layout.writing() as writer:
        RuntimePublication(layout, layout.current_ref(), settings).publish_skills(
            tuple(directory.expanduser().absolute() for directory in args.directories), writer,
        )
    return 0


def run_bootstrap_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser("Validate and activate an already-built NRA runtime")
    parser.add_argument("runtime", type=Path, help="A complete runtime under HOME/runtimes")
    args = parser.parse_args(argv)
    layout = RuntimeLayout(args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve())
    settings = RuntimeBuildSettings(command_timeout=args.command_timeout, cache_home=args.cache_home)
    with layout.writing() as writer:
        RuntimePublication(layout, RuntimeRef(args.runtime), settings).publish(writer)
    return 0
