"""Detect volatile source-text and mtime metadata hashed into cache keys (PatternId 100).

Hashing `inspect.getsource`, raw module `__file__` bytes, or filesystem `st_mtime*`
into a cache key or fingerprint is a check wider than the question (`IDEN-7`):
any comment edit, docstring fix, type-hint cleanup, or file copy/restore silently
invalidates cached artifacts and burns minutes recomputing unchanged work.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
    _listed,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_GETSOURCE_TEXT_ATTRS = frozenset({"getsource", "getsourcelines"})
_GETSOURCE_FILE_ATTRS = frozenset({"getsourcefile"})
_HASH_BUILDER_ATTRS = frozenset(
    {
        "sha256",
        "sha1",
        "sha512",
        "md5",
        "blake2b",
        "blake2s",
        "digest_json",
        "digest_state_dict",
        "_digest_into",
        "hexdigest",
    }
)
_MTIME_ATTRS = frozenset({"st_mtime", "st_mtime_ns", "st_ctime", "st_ctime_ns"})
_SOURCE_CACHE_NAME_TOKENS = (
    "cache",
    "fingerprint",
    "digest",
    "checksum",
    "recipe",
    "revision",
)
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
_FILE_READ_ATTRS = frozenset({"read_bytes", "read_text"})


class _AttributeNameProbe(ShallowAstNodeProbe):
    """Capture `node.attr` when the expression is an `ast.Attribute`."""

    def __init__(self) -> None:
        self.attr = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.attr = node.attr

    @classmethod
    def attribute_of(cls, expr: ast.expr) -> str:
        probe = cls()
        probe.visit(expr)
        return probe.attr


class _VolatileKeyProbe(ast.NodeVisitor):
    """Inspect one function body for hash builders, `inspect.getsource`, mtime, and `__file__` reads."""

    def __init__(self) -> None:
        self.has_hash_builder = False
        self.getsource_nodes: list[tuple[ast.Call, str]] = []
        self.getsourcefile_nodes: list[tuple[ast.Call, str]] = []
        self.mtime_nodes: list[tuple[ast.Attribute, str]] = []
        self.has_dunder_file = False
        self.file_read_nodes: list[tuple[ast.Call, str]] = []
        self.called_names: list[tuple[ast.Call, str]] = []

    @property
    def hashes_dunder_file_bytes(self) -> bool:
        return bool(
            self.has_hash_builder and self.has_dunder_file and self.file_read_nodes
        )

    def visit_Call(self, node: ast.Call) -> None:
        ref = ExpressionReference.decoded(node.func)
        attr = _AttributeNameProbe.attribute_of(node.func)
        terminal = ref.terminal_name or ""
        if attr in _GETSOURCE_TEXT_ATTRS:
            self.getsource_nodes.append((node, f"inspect.{attr}"))
        elif attr in _GETSOURCE_FILE_ATTRS:
            self.getsourcefile_nodes.append((node, f"inspect.{attr}"))
        if terminal in _HASH_BUILDER_ATTRS:
            self.has_hash_builder = True
        if attr in _FILE_READ_ATTRS:
            self.file_read_nodes.append((node, f".{attr}()"))
        if ref.identifier:
            self.called_names.append((node, ref.identifier))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _MTIME_ATTRS:
            self.mtime_nodes.append((node, f".{node.attr}"))
        elif node.attr == "__file__":
            self.has_dunder_file = True
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "__file__":
            self.has_dunder_file = True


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
            is_source_cache = probe.has_hash_builder or _name_has_any(
                symbol, _SOURCE_CACHE_NAME_TOKENS
            )
            if is_source_cache and probe.getsource_nodes:
                node, label = probe.getsource_nodes[0]
                yield cls.site(parsed_module, node, symbol, fn_name, (label,))
                continue
            if probe.has_hash_builder and probe.getsourcefile_nodes:
                node, label = probe.getsourcefile_nodes[0]
                yield cls.site(parsed_module, node, symbol, fn_name, (label,))
                continue
            if probe.hashes_dunder_file_bytes:
                node, label = probe.file_read_nodes[0]
                yield cls.site(
                    parsed_module, node, symbol, fn_name, (f"__file__ + {label}",)
                )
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
    """Cache key hashes volatile source text (`inspect.getsource`/`__file__`) or `st_mtime*`."""

    module_projection_family = VolatileCacheFingerprintSiteFamily

    restated = RestatedFact(
        fact="This cache key hashes volatile source text (`inspect.getsource` / raw `__file__` bytes) or filesystem mtime (`st_mtime*`): editing a comment, fixing a docstring, or copying/restoring the artifact silently blows up the cache and burns compute recomputing unchanged work (IDEN-7).",
        owner="Cache identity belongs to an explicit schema/algorithm version and semantic content digest of the inputs, never raw Python source formatting or filesystem timestamps.",
        factoring=(
            "Delete `inspect.getsource`, `__file__.read_bytes()`, and `st_mtime*` from the fingerprint. "
            "Template: `SCHEMA_VERSION = 1; key = digest_json({'version': SCHEMA_VERSION, 'inputs': semantic_input_digests})` "
            "(for large files, index `(path -> size, mtime_ns, content_blake2b)` in a local stat-index cache and feed ONLY `content_blake2b` into the artifact cache key)."
        ),
    )
    finding_spec = restated.spec(
        PatternId.VOLATILE_CACHE_FINGERPRINT,
        "Cache fingerprint hashes volatile source text or filesystem mtime",
        "semantic cache identity keyed on input content digests and explicit schema version",
        "cache or fingerprint function hashes `inspect.getsource`, `__file__` bytes, or `st_mtime*`",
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
