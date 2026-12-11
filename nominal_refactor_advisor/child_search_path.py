"""The search path of a child Python process NRA starts: which code it imports.

The type-error build, the heavy-run server and the cache sweep start a child that must import this
same copy of the package (under `nra --from CHECKOUT` or an editable checkout that is not the
installed one); `nra verify` starts probes that must import one tree's sources and never the
other tree's; the benchmark starts a scan of a chosen checkout. Each wrote "these directories
first on `PYTHONPATH`, then what this process inherited" itself.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChildSearchPath:
    """A child's `PYTHONPATH`: `first`, then this process's inherited entries except any inside
    `excluded`."""

    first: tuple[Path, ...]
    excluded: tuple[Path, ...] = ()

    @classmethod
    def package_directory(cls) -> Path:
        """The package copy imported by this process."""
        return Path(__file__).resolve().parent

    @classmethod
    def this_package(cls) -> ChildSearchPath:
        """A child that imports the package copy this process imported."""
        return cls((cls.package_directory().parent,))

    def isolated_argv(self, code: str, *arguments: str) -> list[str]:
        """Ignore ambient Python configuration; admit only the selected source roots."""
        roots = [str(directory) for directory in self.first]
        return [
            sys.executable, "-I", "-c",
            f"import sys; sys.path[:0] = {roots!r};\n{code}", *arguments,
        ]

    def environment(self) -> dict[str, str]:
        """This process's environment with this search path."""

        inherited = [
            entry
            for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if entry and not any(Path(entry).resolve().is_relative_to(tree) for tree in self.excluded)
        ]
        search_path = os.pathsep.join([*(str(directory) for directory in self.first), *inherited])
        return {**os.environ, "PYTHONPATH": search_path}
