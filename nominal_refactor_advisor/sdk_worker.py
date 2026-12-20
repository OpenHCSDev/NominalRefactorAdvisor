"""Fresh imports for one SDK execution whose parent already owns heavy admission."""

from __future__ import annotations

from importlib import import_module
import sys










def main() -> int:
    # Install import roots before loading NRA or any project dependency. Reusing the
    # warm server's sys.modules would keep another project's dependency versions.
    sys.path[:0] = sys.argv[1:]
    sdk = import_module("nominal_refactor_advisor.sdk")
    request = sdk.SdkScriptRequest.from_source(sys.stdin.read())
    with sdk.HeavyRun.entered(operation=request.operation):
        return request.execute_script()


if __name__ == "__main__":
    raise SystemExit(main())
