"""Detect filesystem mtime hashed into cache keys (PatternId 100).

A file's `st_mtime*` answers when it was last written, not what it holds: a copy or restore
changes it while the content stays, so unchanged work is recomputed, and `cp -p`, a checkout
within one clock tick or a clock skew keeps it while the content changes, so stale entries are
served (IDEN-7). A content digest answers the question asked.

A digest of source text is not flagged. It is the derivation a hand-bumped `SCHEMA_VERSION` only
approximates: editing a comment costs one recompute, while forgetting a bump serves stale entries
forever (pattern 132, `hand_bumped_revision`).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
)
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
    _listed,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MTIME_ATTRS = frozenset({"st_mtime", "st_mtime_ns", "st_ctime", "st_ctime_ns"})
_MTIME_FINGERPRINT_NAME_TOKENS = (
    "fingerprint",
    "checksum",
    "cache_key",
    "stat_token",
)
_MTIME_SAFE_NAME_TOKENS = (
    "manifest",
    "evict",
    "prune",
    "gc",
    "stat_index",
    "digest_index",
    "digest_resolver",
    "file_size_and_digest",
    "source_mtimes",
    "mtimes",
)


class _VolatileKeyProbe(ast.NodeVisitor):
    """Inspect one function body for mtime reads and the names it calls."""

    def __init__(self) -> None:
        self.mtime_nodes: list[tuple[ast.Attribute, str]] = []
        self.called_names: list[tuple[ast.Call, str]] = []

    def visit_Call(self, node: ast.Call) -> None:
        ref = ExpressionReference.decoded(node.func)
        if ref.identifier:
            self.called_names.append((node, ref.identifier))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _MTIME_ATTRS:
            self.mtime_nodes.append((node, f".{node.attr}"))
        self.generic_visit(node)


def _name_has_any(name: str, tokens: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in tokens)


class VolatileCacheFingerprintSiteFamily(RestatingSiteFamily):
    """Collect cache/fingerprint functions hashing volatile source text or mtime metadata."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        source = parsed_module.source
        if "st_mtime" not in source and "st_ctime" not in source:
            return
        definitions = scoped_definitions(parsed_module)
        probes: list[tuple[str, str, _VolatileKeyProbe]] = []
        mtime_helpers: dict[str, str] = {}
        for definition in definitions:
            if definition.node.name.startswith("test_"):
                continue
            probe = _VolatileKeyProbe()
            for stmt in definition.node.body:
                probe.visit(stmt)
            probes.append((definition.qualname, definition.node.name, probe))
            if probe.mtime_nodes and not _name_has_any(
                definition.qualname, _MTIME_SAFE_NAME_TOKENS
            ):
                mtime_helpers[definition.node.name] = probe.mtime_nodes[0][1]

        for symbol, fn_name, probe in probes:
            if _name_has_any(symbol, _MTIME_SAFE_NAME_TOKENS):
                continue
            if _name_has_any(fn_name, _MTIME_FINGERPRINT_NAME_TOKENS):
                if probe.mtime_nodes:
                    node, label = probe.mtime_nodes[0]
                    yield cls.site(parsed_module, node, symbol, fn_name, (label,))
                    continue
                for call_node, callee in probe.called_names:
                    if callee in mtime_helpers:
                        yield cls.site(
                            parsed_module,
                            call_node,
                            symbol,
                            fn_name,
                            (f"{callee}() reading {mtime_helpers[callee]}",),
                        )
                        break


class VolatileCacheFingerprintDetector(SingleFamilyRestatedFactDetector):
    """Cache key hashes filesystem `st_mtime*`."""

    supports_focused_report_scope = True
    module_projection_family = VolatileCacheFingerprintSiteFamily

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(module for module in modules if includes_path(module.path))
        if not target_modules:
            return []
        return self.detect(ParsedModuleSet(target_modules), config)

    restated = RestatedFact(
        fact="This cache key hashes filesystem mtime (`st_mtime*`): a copy or restore changes it while the content stays (unchanged work recomputed), and `cp -p` or a checkout within one clock tick keeps it while the content changes (stale entries served) (IDEN-7).",
        owner="Cache identity belongs to content digests: of the inputs, and of the code that produces the value (its source, or its import closure's), never to filesystem timestamps or a hand-bumped version.",
        factoring=(
            "Replace `st_mtime*` in the fingerprint with a content digest. "
            "Template: `key = digest_json({'producer': producer_source_digest, 'inputs': input_content_digests})` "
            "(for large files, index `(path -> size, mtime_ns, content_blake2b)` in a local stat-index cache and feed ONLY `content_blake2b` into the key)."
        ),
    )
    finding_spec = restated.spec(
        PatternId.VOLATILE_CACHE_FINGERPRINT,
        "Cache fingerprint hashes filesystem mtime",
        "cache identity keyed on content digests of the inputs and of the producing code",
        "cache or fingerprint function hashes `st_mtime*`",
        (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        reasons = _listed(detail for site in sites for detail in site.detail)
        return (
            f"`{symbol}` hashes volatile metadata ({reasons}) into a cache key or fingerprint — "
            "comment edits or file restores will silently bust the cache."
        )


__all__ = [
    "VolatileCacheFingerprintDetector",
    "VolatileCacheFingerprintSiteFamily",
]
