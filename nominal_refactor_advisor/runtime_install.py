from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

from nominal_refactor_advisor.runtime_layout import (
    CACHE_HOME_ENV_VAR,
    RuntimeLayout,
    RuntimeRef,
    RuntimeWrite,
)

_DEP_SOURCES_MODULE = "nominal_refactor_advisor.runtime_dependency_sources"


def _base_python() -> Path:
    return Path(sysconfig.get_config_var("EXENAME")).resolve(strict=True)


def _atomic_symlink(destination: Path, target: Path) -> None:
    temporary = destination.with_name(f".{destination.name}-{uuid4().hex}")
    temporary.symlink_to(target)
    os.replace(temporary, destination)


@dataclass(frozen=True)
class RuntimeBuildSettings:
    """Configuration, isolated build executor, and verified publisher for NRA runtimes."""

    command_timeout: float = 300.0
    revision: str = "main"
    python: Path = field(default_factory=_base_python)
    cache_home: Path = field(default_factory=RuntimeLayout.persistent_cache_home)
    minimum_free_bytes: int = 1024**3

    @property
    def environment(self) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "VIRTUAL_ENV")
        }
        env[CACHE_HOME_ENV_VAR] = str(self.cache_home)
        return env

    def run(
        self, argv: Sequence[str | Path], *, cwd: Path, output: Path | None = None
    ) -> str:
        command = [str(part) for part in argv]
        print(f"runtime: {command}", file=sys.stderr, flush=True)
        result = subprocess.run(
            command,
            cwd=cwd,
            env=self.environment,
            check=False,
            timeout=self.command_timeout,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
        )
        if output is None or result.returncode:
            print(result.stdout, end="", file=sys.stderr)
        result.check_returncode()
        if output is not None:
            with output.open("x", encoding="utf-8") as stream:
                stream.write(result.stdout)
        return result.stdout

    def build_runtime(self, layout: RuntimeLayout, source_spec: str) -> RuntimeRef:
        layout.runtimes.mkdir(parents=True, exist_ok=True)
        if (free := shutil.disk_usage(layout.runtimes).free) < self.minimum_free_bytes:
            raise OSError(
                f"Runtime build needs {self.minimum_free_bytes} free bytes; {free} available"
            )
        root = layout.runtimes / uuid4().hex
        root.mkdir()
        ref = RuntimeRef(root)
        artifacts = ref.artifacts
        artifacts.mkdir()
        repository = artifacts / "repository.git"
        self.run(["git", "clone", "--bare", "--", source_spec, repository], cwd=root)
        revision = self.run(
            [
                "git",
                "--git-dir",
                repository,
                "rev-parse",
                "--verify",
                f"{self.revision}^{{commit}}",
            ],
            cwd=root,
        ).strip()
        origin = (
            self.run(
                ["git", "-C", source_path, "remote", "get-url", "origin"], cwd=root
            ).strip()
            if (source_path := Path(source_spec).expanduser()).is_dir()
            else source_spec
        )
        archive = artifacts / "source.tar"
        self.run(
            [
                "git",
                "--git-dir",
                repository,
                "archive",
                "--format=tar",
                "--output",
                archive,
                revision,
            ],
            cwd=root,
        )
        source = ref.build_source
        source.mkdir()
        with tarfile.open(archive) as stream:
            stream.extractall(source, filter="data")
        package_name: str = tomllib.loads(
            (source / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]["name"]
        self.run([self.python, "-I", "-m", "venv", root], cwd=root)
        wheels = artifacts / "wheels"
        self.run(
            [
                ref.python,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "wheel",
                "--no-deps",
                "--wheel-dir",
                wheels,
                source,
            ],
            cwd=root,
        )
        (wheel,) = wheels.glob("*.whl")
        with wheel.open("rb") as stream:
            wheel_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.run(
            [
                ref.python,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--disable-pip-version-check",
                "uv",
            ],
            cwd=root,
        )
        requirements = artifacts / "requirements.txt"
        self.run(
            [
                ref.python,
                "-I",
                "-m",
                "uv",
                "export",
                "--project",
                source,
                "--python",
                ref.python,
                "--upgrade",
                "--no-dev",
                "--no-emit-project",
                "--no-hashes",
                "--output-file",
                requirements,
            ],
            cwd=root,
        )
        self.run(
            [
                ref.python,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--disable-pip-version-check",
                "--requirement",
                requirements,
                wheel,
            ],
            cwd=root,
        )
        self.run(
            [ref.python, "-I", "-m", "pip", "--isolated", "inspect", "--local"],
            cwd=root,
            output=ref.environment_path,
        )
        self.run([ref.python, "-I", "-m", _DEP_SOURCES_MODULE], cwd=root)
        self.run(
            [
                ref.python,
                "-I",
                "-m",
                "nominal_refactor_advisor.runtime_probe",
                revision,
                origin,
                package_name,
                wheel_sha256,
            ],
            cwd=root,
        )
        print(f"Built {revision} at {root}", file=sys.stderr)
        return ref

    def check_skills(self, ref: RuntimeRef) -> None:
        if ref.skills.resolve(strict=True) != ref.package_skills.resolve(strict=True):
            raise ValueError(
                f"{ref.root}: skill route does not point to its installed bundle"
            )

    def check_runtime(self, layout: RuntimeLayout, ref: RuntimeRef) -> None:
        if not ref.root.is_relative_to(layout.runtimes.resolve(strict=True)):
            raise ValueError(f"{ref.root} is outside {layout.runtimes}")
        with ref.environment_path.open("rb") as stream:
            actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_digest != ref.manifest.environment_sha256:
            raise ValueError(f"{ref.root}: installed environment receipt changed")
        self.run([ref.python, "-I", "-m", _DEP_SOURCES_MODULE], cwd=ref.root)
        self.check_skills(ref)
        for name in ref.command_names:
            if not ref.script(name).is_file():
                raise ValueError(f"{ref.root}: missing declared script {name}")
        if (script_checker := find_spec(f"{__package__}.runtime_scripts")) is None:
            raise ModuleNotFoundError("NRA runtime script checker has no module spec")
        self.run([ref.python, "-I", "-m", script_checker.name], cwd=ref.root)
        for arguments in (("--help",), ("query", "--help"), ("runtime",)):
            self.run([ref.script("nra"), *arguments], cwd=ref.root)

    def publish_skills(
        self,
        layout: RuntimeLayout,
        ref: RuntimeRef,
        directories: Sequence[Path],
        writer: RuntimeWrite,
    ) -> None:
        writer.require(layout)
        self.check_skills(ref)
        if ref.root != layout.current_ref().root:
            raise ValueError("Skill publication needs the currently active runtime")
        if not (manifests := tuple(ref.skills.glob("*/SKILL.md"))):
            raise ValueError(f"{ref.skills}: no declared skills")
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            for manifest in manifests:
                name = manifest.parent.name
                target = layout.current / ref.skills.relative_to(ref.root) / name
                _atomic_symlink(directory / name, target)
                print(f"{directory / name} -> {target}")

    def publish(
        self, layout: RuntimeLayout, ref: RuntimeRef, writer: RuntimeWrite
    ) -> None:
        writer.require(layout)
        self.check_runtime(layout, ref)
        layout.launcher_dir.mkdir(parents=True, exist_ok=True)
        for name in ref.command_names:
            _atomic_symlink(layout.launcher_dir / name, layout.command(name))
        _atomic_symlink(layout.current, ref.root)
        layout.prune_unreferenced_runtimes(writer)
        print(ref.manifest.to_json())


def _layout_parser(description: str) -> argparse.ArgumentParser:
    defaults = RuntimeLayout.default()
    policy = RuntimeBuildSettings()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--home", type=Path, default=defaults.home)
    parser.add_argument("--bin-dir", type=Path, default=defaults.launcher_dir)
    parser.add_argument("--command-timeout", type=float, default=policy.command_timeout)
    parser.add_argument("--cache-home", type=Path, default=policy.cache_home)
    parser.add_argument(
        "--minimum-free-bytes", type=int, default=policy.minimum_free_bytes
    )
    return parser


def run_install_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser("Build, validate and publish an independent NRA runtime")
    policy = RuntimeBuildSettings()
    parser.add_argument(
        "source", help="Git URL or checkout to build without editing it"
    )
    parser.add_argument("--revision", default=policy.revision)
    parser.add_argument("--python", type=Path, default=policy.python)
    args = parser.parse_args(argv)
    layout = RuntimeLayout(
        args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve()
    )
    settings = RuntimeBuildSettings(
        revision=args.revision,
        python=args.python,
        command_timeout=args.command_timeout,
        cache_home=args.cache_home,
        minimum_free_bytes=args.minimum_free_bytes,
    )
    with layout.writing() as writer:
        layout.prune_unreferenced_runtimes(writer)
        ref = settings.build_runtime(layout, args.source)
        settings.publish(layout, ref, writer)
    return 0


def run_update_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser(
        "Check NRA main and build/activate it without interrupting old work"
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--enable", action="store_true")
    actions.add_argument("--disable", action="store_true")
    args = parser.parse_args(argv)
    layout = RuntimeLayout(
        args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve()
    )
    settings = RuntimeBuildSettings(
        command_timeout=args.command_timeout,
        cache_home=args.cache_home,
        minimum_free_bytes=args.minimum_free_bytes,
    )
    name = f"{layout.application_name}-update"
    with layout.writing() as writer:
        if args.disable:
            settings.run(
                ["systemctl", "--user", "disable", "--now", f"{name}.timer"],
                cwd=layout.home,
            )
            return 0
        if args.enable:
            layout.current_ref()
            layout.updates.mkdir(parents=True, exist_ok=True)
            exec_cmd = shlex.join(
                [
                    str(layout.command("nra")),
                    "update",
                    "--home",
                    str(layout.home),
                    "--bin-dir",
                    str(layout.launcher_dir),
                    "--cache-home",
                    str(settings.cache_home),
                    "--command-timeout",
                    str(settings.command_timeout),
                ]
            ).replace("%", "%%")
            service = (
                f"[Unit]\nDescription=Build and activate NRA main when it changes\n"
                f"[Service]\nType=oneshot\nExecStart={exec_cmd}\nTimeoutStartSec=infinity\n"
                f"StandardOutput=journal\nStandardError=journal\n"
            )
            timer = (
                f"[Unit]\nDescription=Check for NRA main updates\n"
                f"[Timer]\nOnBootSec=1s\nOnUnitInactiveSec=60s\nUnit={name}.service\n"
                f"[Install]\nWantedBy=timers.target\n"
            )
            for suffix, content in (("service", service), ("timer", timer)):
                path = layout.updates / f"{name}.{suffix}"
                temporary = path.with_suffix(f"{path.suffix}.pending")
                temporary.write_text(content, encoding="utf-8")
                temporary.replace(path)
            settings.run(
                [
                    "systemctl",
                    "--user",
                    "link",
                    "--force",
                    layout.updates / f"{name}.service",
                    layout.updates / f"{name}.timer",
                ],
                cwd=layout.home,
            )
            settings.run(["systemctl", "--user", "daemon-reload"], cwd=layout.home)
            settings.run(
                ["systemctl", "--user", "enable", "--now", f"{name}.timer"],
                cwd=layout.home,
            )
            print(f"Automatic NRA updates enabled; journalctl --user -u {name}.service")
            return 0
        previous = layout.current_ref()
        (line,) = settings.run(
            [
                "git",
                "ls-remote",
                "--exit-code",
                "--",
                previous.manifest.repository,
                "refs/heads/main",
            ],
            cwd=layout.home,
        ).splitlines()
        revision, reference = line.split("\t")
        if (
            reference != "refs/heads/main"
            or not revision
            or any(character not in "0123456789abcdef" for character in revision)
        ):
            raise ValueError(f"Invalid main revision from git: {line!r}")
        if revision == previous.manifest.revision:
            print(f"Runtime unchanged: {revision} at {previous.root}")
            return 0
        layout.prune_unreferenced_runtimes(writer)
        rev_settings = replace(settings, revision=revision)
        ref = rev_settings.build_runtime(layout, previous.manifest.repository)
        rev_settings.publish(layout, ref, writer)
        return 0


def run_publish_skills_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser(
        "Publish installed NRA skills into configured agent skill directories"
    )
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args(argv)
    layout = RuntimeLayout(
        args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve()
    )
    settings = RuntimeBuildSettings(
        command_timeout=args.command_timeout, cache_home=args.cache_home
    )
    with layout.writing() as writer:
        settings.publish_skills(
            layout,
            layout.current_ref(),
            tuple(directory.expanduser().absolute() for directory in args.directories),
            writer,
        )
    return 0


def run_bootstrap_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser("Validate and activate an already-built NRA runtime")
    parser.add_argument(
        "runtime", type=Path, help="A complete runtime under HOME/runtimes"
    )
    args = parser.parse_args(argv)
    layout = RuntimeLayout(
        args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve()
    )
    settings = RuntimeBuildSettings(
        command_timeout=args.command_timeout, cache_home=args.cache_home
    )
    with layout.writing() as writer:
        settings.publish(layout, RuntimeRef(args.runtime), writer)
    return 0
