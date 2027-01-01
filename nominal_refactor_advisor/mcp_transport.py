from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import IO

JsonRpcId = str | int | None


@dataclass(frozen=True)
class _RpcRequest:
    id: JsonRpcId
    has_id: bool
    method: str
    params: Mapping[str, object]


def _optional_str(params: Mapping[str, object], key: str, default: str = "") -> str:
    if (raw := params.get(key)) is None:
        return default
    if type(raw) is str:
        return raw
    raise ValueError(f"Parameter {key!r} must be a string")


def _optional_bool(
    params: Mapping[str, object], key: str, default: bool = False
) -> bool:
    if (raw := params.get(key)) is None:
        return default
    if type(raw) is bool:
        return raw
    raise ValueError(f"Parameter {key!r} must be a boolean")


def _optional_int(params: Mapping[str, object], key: str) -> int | None:
    if (raw := params.get(key)) is None:
        return None
    if type(raw) is int:
        return raw
    raise ValueError(f"Parameter {key!r} must be an integer")


def _optional_float(params: Mapping[str, object], key: str) -> float | None:
    if (raw := params.get(key)) is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    raise ValueError(f"Parameter {key!r} must be a number")


def _optional_str_tuple(params: Mapping[str, object], key: str) -> tuple[str, ...]:
    if (raw := params.get(key)) is None:
        return ()
    if type(raw) is str:
        return (raw,) if raw else ()
    if isinstance(raw, (list, tuple)) and all(type(item) is str for item in raw):
        return tuple(raw)
    raise ValueError(f"Parameter {key!r} must be a string or list of strings")


def _optional_mapping_tuple(
    params: Mapping[str, object], key: str
) -> tuple[Mapping[str, object], ...]:
    if (raw := params.get(key)) is None:
        return ()
    if isinstance(raw, (list, tuple)) and all(
        isinstance(item, Mapping) for item in raw
    ):
        return tuple(raw)
    raise ValueError(f"Parameter {key!r} must be a list of objects")


def _as_mapping(
    raw: object, label: str, *, optional: bool = False
) -> Mapping[str, object]:
    if raw is None and optional:
        return {}
    if isinstance(raw, Mapping):
        return raw
    raise ValueError(f"{label} must be an object")


def _decode_rpc_request(raw: object) -> _RpcRequest:
    envelope = _as_mapping(raw, "JSON-RPC request")
    if envelope.get("jsonrpc") != "2.0":
        raise ValueError("JSON-RPC request must have jsonrpc='2.0'")
    has_id = "id" in envelope
    raw_id = envelope.get("id")
    if raw_id is not None and (
        not isinstance(raw_id, (str, int)) or isinstance(raw_id, bool)
    ):
        raise ValueError("JSON-RPC 'id' must be string, integer, or null")
    req_id: JsonRpcId = raw_id
    method = envelope.get("method")
    if type(method) is not str or not method:
        raise ValueError("JSON-RPC request missing string 'method'")
    return _RpcRequest(
        id=req_id,
        has_id=has_id,
        method=method,
        params=_as_mapping(envelope.get("params"), "JSON-RPC 'params'", optional=True),
    )


class _StdioJsonRpcTransport:
    def __init__(self, reader: IO[bytes], writer: IO[bytes]) -> None:
        self._reader = reader
        self._writer = writer
        self._use_content_length = False

    def read_message(self) -> tuple[object, bool]:
        while True:
            if not (raw_line := self._reader.readline()):
                return (None, True)
            if not (stripped := raw_line.strip()):
                continue
            if stripped.startswith((b"{", b"[")):
                self._use_content_length = False
                return (json.loads(stripped.decode("utf-8")), False)
            headers: dict[str, str] = {}
            header_line = stripped
            while header_line:
                name, sep, val = header_line.decode(
                    "ascii", errors="replace"
                ).partition(":")
                if sep:
                    headers[name.strip().lower()] = val.strip()
                if not (next_line := self._reader.readline()):
                    return (None, True)
                header_line = next_line.strip()
            if not (length_text := headers.get("content-length", "")).isdigit():
                raise ValueError(f"Malformed Content-Length header: {length_text!r}")
            if not (body := self._reader.read(int(length_text))):
                return (None, True)
            self._use_content_length = True
            return (json.loads(body.decode("utf-8")), False)

    def write_message(self, payload: object) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        if self._use_content_length:
            self._writer.write(
                f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
            )
            self._writer.write(encoded)
        else:
            self._writer.write(encoded)
            self._writer.write(b"\n")
        self._writer.flush()
