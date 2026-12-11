"""Fresh imports for one SDK execution whose parent already owns heavy admission."""

from __future__ import annotations

from contextlib import AbstractContextManager
from importlib import import_module
import sys
from typing import Protocol, cast


class _SdkRequest(Protocol):
    def execute_script(self) -> int: ...


class _SdkRequestType(Protocol):
    def from_source(self, source: str) -> _SdkRequest: ...


class _Admission(Protocol):
    def entered(self) -> AbstractContextManager[None]: ...


class _SdkModule(Protocol):
    SdkScriptRequest: _SdkRequestType
    HeavyRun: _Admission


def main() -> int:
    # Install import roots before loading NRA or any project dependency. Reusing the
    # warm server's sys.modules would keep another project's dependency versions.
    sys.path[:0] = sys.argv[1:]
    sdk = cast(_SdkModule, import_module("nominal_refactor_advisor.sdk"))
    request = sdk.SdkScriptRequest.from_source(sys.stdin.read())
    with sdk.HeavyRun.entered():
        return request.execute_script()


if __name__ == "__main__":
    raise SystemExit(main())
