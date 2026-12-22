from __future__ import annotations
import os
import sys
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ChildSearchPath:
    first: tuple[Path, ...]
    excluded: tuple[Path, ...] = ()
    @classmethod
    def package_directory(cls) -> Path: return Path(__file__).resolve().parent
    @classmethod
    def this_package(cls) -> ChildSearchPath: return cls((cls.package_directory().parent,))
    def isolated_argv(self, code: str, *arguments: str) -> list[str]: return [sys.executable, '-I', '-c', f'import sys; sys.path[:0] = {[str(directory) for directory in self.first]!r};\n{code}', *arguments]
    def environment(self) -> dict[str, str]:
        inherited = [entry for entry in os.environ.get('PYTHONPATH', '').split(os.pathsep) if entry and (not any((Path(entry).resolve().is_relative_to(tree) for tree in self.excluded)))]
        return {**os.environ, 'PYTHONPATH': os.pathsep.join([*(str(directory) for directory in self.first), *inherited])}
