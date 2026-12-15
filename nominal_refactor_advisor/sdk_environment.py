"""Capture project imports without importing that project's copy of NRA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class SdkEnvironment:
    python: str
    cache_tag: str
    search_path: tuple[str, ...]
    virtual_env: str | None
    python_path: str | None

    @classmethod
    def running(cls) -> SdkEnvironment:
        try:
            cwd_entries: tuple[str, ...] = (str(Path.cwd()),)
        except FileNotFoundError:
            cwd_entries = ()
        return cls(
            sys.executable,
            sys.implementation.cache_tag,
            tuple(dict.fromkeys((*cwd_entries, *sys.path[1:]))),
            os.environ.get("VIRTUAL_ENV"),
            os.environ.get("PYTHONPATH"),
        )

    @classmethod
    def capture(cls, python: Path, *, timeout: float) -> SdkEnvironment:
        result = subprocess.run(
            [str(python), str(Path(__file__).resolve())],
            check=True, capture_output=True, text=True, timeout=timeout,
        )
        environment = cls(**json.loads(result.stdout))
        if environment.cache_tag != sys.implementation.cache_tag:
            raise ValueError(
                f"SDK project Python uses {environment.cache_tag}; NRA uses "
                f"{sys.implementation.cache_tag}. Native dependencies need the same Python ABI."
            )
        return environment

    def child_environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        for key, value in (("VIRTUAL_ENV", self.virtual_env), ("PYTHONPATH", self.python_path)):
            if value is None:
                environment.pop(key, None)
            else:
                environment[key] = value
        return environment


def main() -> None:
    print(json.dumps(asdict(SdkEnvironment.running())))


if __name__ == "__main__":
    main()
