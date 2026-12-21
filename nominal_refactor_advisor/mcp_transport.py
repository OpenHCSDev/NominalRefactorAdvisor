"""MCP request decoding and stdio framing, shared by the runtime gateway and worker."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import IO, ClassVar

from nominal_refactor_advisor.query_records import ForeignValueAdapter

JsonRpcId = str | int | None


@dataclass(frozen=True)
class _JsonValueAdapter(ForeignValueAdapter):
    """Single-boundary MRO decoder for foreign JSON builtin values."""

    __registry__: ClassVar[dict[type, type[_JsonValueAdapter]]]
    __registry_key__: ClassVar[str] = "adapts"

    @classmethod
    def decode(cls, value: object) -> _JsonValueAdapter:
        return cls.decode_with_fallback(value, cls.__registry__, _UnsupportedJsonAdapter)

    def as_optional_str(self, key: str, default: str = "") -> str:
        raise ValueError(f"Parameter {key!r} must be a string")

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        raise ValueError(f"Parameter {key!r} must be a boolean")

    def as_optional_int(self, key: str) -> int | None:
        raise ValueError(f"Parameter {key!r} must be an integer")

    def as_optional_float(self, key: str) -> float | None:
        raise ValueError(f"Parameter {key!r} must be a number")

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        raise ValueError(f"Parameter {key!r} must be a string or list of strings")

    def as_mapping(self, label: str) -> Mapping[str, object]:
        raise ValueError(f"{label} must be an object")

    def as_optional_mapping(self, label: str) -> Mapping[str, object]:
        return self.as_mapping(label)

    def as_mapping_tuple(self, key: str) -> tuple[Mapping[str, object], ...]:
        raise ValueError(f"Parameter {key!r} must be a list of objects")

    def as_rpc_id(self) -> JsonRpcId:
        raise ValueError("JSON-RPC 'id' must be string, integer, or null")


@dataclass(frozen=True)
class _UnsupportedJsonAdapter(_JsonValueAdapter):
    adapts = object


@dataclass(frozen=True)
class _RpcIdJsonAdapter(_JsonValueAdapter):
    """Mixin for JSON scalar types that are valid JSON-RPC request IDs."""

    value: JsonRpcId

    def as_rpc_id(self) -> JsonRpcId:
        return self.value


@dataclass(frozen=True)
class _NoneJsonAdapter(_RpcIdJsonAdapter):
    adapts = type(None)
    value: None

    def as_optional_str(self, key: str, default: str = "") -> str:
        return default

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        return default

    def as_optional_int(self, key: str) -> int | None:
        return None

    def as_optional_float(self, key: str) -> float | None:
        return None

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        return ()

    def as_optional_mapping(self, label: str) -> Mapping[str, object]:
        return {}

    def as_mapping_tuple(self, key: str) -> tuple[Mapping[str, object], ...]:
        return ()


@dataclass(frozen=True)
class _StrJsonAdapter(_RpcIdJsonAdapter):
    adapts = str
    value: str

    def as_optional_str(self, key: str, default: str = "") -> str:
        return self.value

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        stripped = self.value.strip()
        return (stripped,) if stripped else ()


@dataclass(frozen=True)
class _BoolJsonAdapter(_JsonValueAdapter):
    adapts = bool
    value: bool

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        return self.value


@dataclass(frozen=True)
class _IntJsonAdapter(_RpcIdJsonAdapter):
    adapts = int
    value: int

    def as_optional_int(self, key: str) -> int | None:
        return self.value

    def as_optional_float(self, key: str) -> float | None:
        return float(self.value)


@dataclass(frozen=True)
class _FloatJsonAdapter(_JsonValueAdapter):
    adapts = float
    value: float

    def as_optional_float(self, key: str) -> float | None:
        return self.value


@dataclass(frozen=True)
class _IterableJsonAdapter(_JsonValueAdapter):
    value: Sequence[object]

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        out: list[str] = []
        for item in self.value:
            text = _JsonValueAdapter.decode(item).as_optional_str(f"{key}[]").strip()
            if text:
                out.append(text)
        return tuple(out)

    def as_mapping_tuple(self, key: str) -> tuple[Mapping[str, object], ...]:
        return tuple(
            _JsonValueAdapter.decode(item).as_mapping(f"{key}[{idx}]")
            for idx, item in enumerate(self.value)
        )


@dataclass(frozen=True)
class _ListJsonAdapter(_IterableJsonAdapter):
    adapts = list


@dataclass(frozen=True)
class _TupleJsonAdapter(_IterableJsonAdapter):
    adapts = tuple


@dataclass(frozen=True)
class _DictJsonAdapter(_JsonValueAdapter):
    adapts = dict
    value: dict[str, object]

    def as_mapping(self, label: str) -> Mapping[str, object]:
        return self.value


_RpcRequest = declare_record('_RpcRequest', [('id', 'JsonRpcId'), ('has_id', 'bool'), ('method', 'str'), ('params', 'Mapping[str, object]')])


def _optional_str(params: Mapping[str, object], key: str, default: str = "") -> str:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_str(key, default)


def _decode_rpc_request(raw: object) -> _RpcRequest:
    envelope = _JsonValueAdapter.decode(raw).as_mapping("JSON-RPC message")
    has_id = "id" in envelope
    req_id = _JsonValueAdapter.decode(envelope.get("id")).as_rpc_id()
    method = _optional_str(envelope, "method")
    if not method:
        raise ValueError("JSON-RPC request missing string 'method'")
    params = _JsonValueAdapter.decode(envelope.get("params")).as_optional_mapping(
        "JSON-RPC 'params'"
    )
    return _RpcRequest(
        id=req_id,
        has_id=has_id,
        method=method,
        params=params,
    )


class _StdioJsonRpcTransport:
    """Auto-detecting stdio JSON-RPC framing (newline-delimited JSON or Content-Length)."""

    def __init__(self, reader: IO[bytes], writer: IO[bytes]) -> None:
        self._reader = reader
        self._writer = writer
        self._use_content_length = False

    def read_message(self) -> tuple[object, bool]:
        """Return `(decoded_json, eof)`."""

        while True:
            raw_line = self._reader.readline()
            if not raw_line:
                return None, True
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(b"{") or stripped.startswith(b"["):
                self._use_content_length = False
                return json.loads(stripped.decode("utf-8")), False

            headers: dict[str, str] = {}
            header_line = stripped
            while header_line:
                name, sep, val = header_line.decode("ascii", errors="replace").partition(":")
                if sep:
                    headers[name.strip().lower()] = val.strip()
                next_line = self._reader.readline()
                if not next_line:
                    return None, True
                header_line = next_line.strip()
            length_text = headers.get("content-length", "")
            if not length_text.isdigit():
                raise ValueError(f"Malformed Content-Length header: {length_text!r}")
            body = self._reader.read(int(length_text))
            if not body:
                return None, True
            self._use_content_length = True
            return json.loads(body.decode("utf-8")), False

    def write_message(self, payload: object) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if self._use_content_length:
            header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
            self._writer.write(header)
            self._writer.write(encoded)
        else:
            self._writer.write(encoded)
            self._writer.write(b"\n")
        self._writer.flush()
