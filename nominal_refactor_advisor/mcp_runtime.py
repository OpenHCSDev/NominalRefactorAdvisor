"""Keep MCP's stdio connection while new requests select the installed NRA runtime."""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from pathlib import Path
from typing import BinaryIO

from nominal_refactor_advisor.mcp_transport import (
    _StdioJsonRpcTransport,
    _decode_rpc_request,
)
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef


class McpRuntimeWorker:
    """One pinned worker; its admitted request is never sent to a replacement."""

    def __init__(self, runtime: RuntimeRef) -> None:
        self.runtime = runtime
        self.process: subprocess.Popen[bytes] = subprocess.Popen(
            [str(runtime.python), '-I', str(runtime.script('nra-mcp-worker'))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        reader, writer = self.process.stdout, self.process.stdin
        if reader is None or writer is None:
            raise RuntimeError('MCP worker did not provide its requested stdio pipes')
        self.reader = reader
        self.writer = writer
        self.transport = _StdioJsonRpcTransport(reader, writer)

    def for_runtime(self, runtime: RuntimeRef) -> McpRuntimeWorker:
        if runtime == self.runtime:
            return self
        replacement = type(self)(runtime)
        self.retire()
        return replacement

    def send(self, message: object) -> None:
        self.transport.write_message(message)

    def response(self) -> object:
        response, eof = self.transport.read_message()
        if eof:
            raise RuntimeError(
                f'MCP worker {self.runtime.root} closed before its reply; '
                'the request was not replayed'
            )
        return response

    def _reap(self) -> None:
        remainder = self.reader.read()
        self.reader.close()
        code = self.process.wait()
        if remainder:
            sys.stderr.buffer.write(remainder)
            sys.stderr.buffer.flush()
        if code:
            print(f'NRA MCP worker {self.runtime.root} exited {code}', file=sys.stderr)

    def retire(self) -> None:
        """EOF asks the worker to finish, without terminating an admitted operation."""
        try:
            self.writer.close()
        except BrokenPipeError:
            # The worker has already exited; it must still be reaped.
            pass
        threading.Thread(target=self._reap, daemon=True).start()


class McpRuntimeGateway:
    """The transport stays open; execution and warm indexes belong to a pinned worker."""

    def __init__(self, layout: RuntimeLayout) -> None:
        self.layout = layout

    def serve(self, reader: BinaryIO, writer: BinaryIO) -> int:
        transport = _StdioJsonRpcTransport(reader, writer)
        worker = McpRuntimeWorker(self.layout.current_ref())
        try:
            while True:
                message, eof = transport.read_message()
                if eof:
                    return 0
                worker = worker.for_runtime(self.layout.current_ref())
                try:
                    expects_response = _decode_rpc_request(message).has_id
                except ValueError:
                    # The worker owns the malformed-request reply as well.
                    expects_response = True
                worker.send(message)
                if expects_response:
                    transport.write_message(worker.response())
        finally:
            worker.retire()


def main() -> int:
    defaults = RuntimeLayout.default()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, default=defaults.home)
    args = parser.parse_args()
    layout = RuntimeLayout(args.home, defaults.launcher_dir)
    return McpRuntimeGateway(layout).serve(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == '__main__':
    raise SystemExit(main())
