from __future__ import annotations

from nominal_refactor_advisor.detectors._base import (
    cached_class_def_to_modules,
    cached_identifier_to_modules,
    cached_quoted_literal_to_modules,
)
from nominal_refactor_advisor.scan_cache import ScanCache


def test_cached_source_token_indexes_exact_matches() -> None:
    sources = {
        "pkg.alpha": "class AlphaBase:\n    x = \"hello\"\n    y = \x27world\x27\n",
        "pkg.beta": "def helper(arg):\n    return AlphaBase\n",
        "pkg.gamma": "class Child(AlphaBase):\n    label = \"hello\"\n",
    }
    with ScanCache.scope():
        ident = cached_identifier_to_modules(sources)
        assert set(ident["AlphaBase"]) == {"pkg.alpha", "pkg.beta", "pkg.gamma"}
        assert set(ident["helper"]) == {"pkg.beta"}
        assert "nonexistent" not in ident

        quoted = cached_quoted_literal_to_modules(sources)
        assert set(quoted["hello"]) == {"pkg.alpha", "pkg.gamma"}
        assert set(quoted["world"]) == {"pkg.alpha"}

        cls_defs = cached_class_def_to_modules(sources)
        assert set(cls_defs["AlphaBase"]) == {"pkg.alpha"}
        assert set(cls_defs["Child"]) == {"pkg.gamma"}
        assert "helper" not in cls_defs

        # Repeated calls within same ScanCache scope return the same cached dict object
        assert cached_identifier_to_modules(sources) is ident
        assert cached_quoted_literal_to_modules(sources) is quoted
        assert cached_class_def_to_modules(sources) is cls_defs
