"""Cache identity tokens shared by scanners and queries."""

from __future__ import annotations

import hashlib


class ReprCacheTokenMixin:
    """Derive a stable cache token from one immutable identity representation."""

    __slots__ = ()

    @property
    def cache_token(self) -> str:
        return hashlib.blake2s(repr(self).encode('utf-8'), digest_size=16).hexdigest()
