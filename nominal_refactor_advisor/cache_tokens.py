"""Cache identity tokens shared by scanners and queries."""

from __future__ import annotations

import hashlib


class ReprCacheTokenMixin:
    """Derive a stable cache token from one immutable identity representation."""

    __slots__ = ()

    @property
    def cache_token(self) -> str:
        payload = repr(self).encode("utf-8")
        return hashlib.blake2s(payload, digest_size=16).hexdigest()
