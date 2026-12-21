"""Capture project imports without importing that project's copy of NRA."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys


ACTIVE_VIRTUAL_ENV: ContextVar[str | None] = ContextVar(
    "installed_module_virtual_env", default=None
)


def current_virtual_env() -> str | None:
    """Return the active virtual environment override or `VIRTUAL_ENV` from the environment."""

    return ACTIVE_VIRTUAL_ENV.get() or os.environ.get("VIRTUAL_ENV")


@contextmanager
def with_virtual_env(virtual_env: str | None) -> Iterator[None]:
    """Use `virtual_env`'s site-packages for external module lookup within this scope."""

    token = ACTIVE_VIRTUAL_ENV.set(virtual_env)
    try:
        yield
    finally:
        ACTIVE_VIRTUAL_ENV.reset(token)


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
            current_virtual_env(),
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
