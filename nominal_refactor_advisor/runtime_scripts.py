"""Generate isolated console scripts through the wheel installer's authority."""

from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module
from importlib.metadata import EntryPoint
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.runtime_layout import RuntimeRef


class _ScriptMaker(Protocol):
    executable: str
    clobber: bool
    set_mode: bool
    variants: set[str]

    def make_multiple(
        self, specifications: list[str], options: dict[str, list[str]],
    ) -> list[str]: ...


class _ScriptModule(Protocol):
    def ScriptMaker(self, source_dir: None, target_dir: str) -> _ScriptMaker: ...
    def enquote_executable(self, executable: str) -> str: ...


def install_isolated_scripts(
    python: Path, directory: Path, entry_points: Iterable[EntryPoint],
) -> tuple[Path, ...]:
    """Keep the installer's quoting/long-shebang support, with Python -I at startup."""
    module = cast(_ScriptModule, import_module("pip._vendor.distlib.scripts"))
    maker = module.ScriptMaker(None, str(directory))
    maker.executable = module.enquote_executable(str(python))
    maker.clobber = True
    maker.set_mode = True
    maker.variants = {""}
    specifications = [
        f"{entry.name} = {entry.value}" for entry in entry_points
        if entry.group == "console_scripts"
    ]
    return tuple(Path(path) for path in maker.make_multiple(
        specifications, {"interpreter_args": ["-I"]},
    ))


def process_main() -> int:
    """Refuse publication unless every script matches its isolated generated form."""
    ref = RuntimeRef.running()
    cache_home = advisor_cache_layout.persistent_cache_home()
    cache_home.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="script-check-", dir=cache_home) as directory:
        expected = install_isolated_scripts(
            ref.python, Path(directory), ref.distribution.entry_points,
        )
        for script in expected:
            if script.read_bytes() != ref.script(script.name).read_bytes():
                raise ValueError(f"{ref.root}: {script.name} is not an isolated console script")
    print(f"Verified {len(expected)} isolated declared console scripts")
    return 0


if __name__ == "__main__":
    raise SystemExit(process_main())
