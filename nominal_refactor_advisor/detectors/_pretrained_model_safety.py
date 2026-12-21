"""Pretrained model loading and state-dict hashing safety detectors (Patterns 109, 110).

- Pattern 109 (`CPU_STAGED_PRETRAINED_LOAD`): HuggingFace model loaders called as
  `AutoModel*.from_pretrained(...).to(device)` (or assigned and immediately moved
  with `.to(device)`) without `device_map=` or `low_cpu_mem_usage=True`, staging
  multi-GB checkpoints on host RAM before transferring to GPU (IMPL-13 / BOUND-2).
- Pattern 110 (`STATE_DICT_CPU_HASH`): loops over `model.state_dict()` feeding raw
  tensor bytes into a cryptographic hasher on CPU instead of indexing weight files
  with a file-digest cache or using on-device scalar reductions (IMPL-13 / BOUND-2).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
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
from nominal_refactor_advisor.ast_projection import iter_ast_preorder
from collections.abc import Iterable

_HF_MODEL_CLASS_PREFIXES = ("AutoModel",)
_HF_MODEL_CLASS_SUFFIXES = (
    "ForCausalLM",
    "ForImageTextToText",
    "ForConditionalGeneration",
    "ForVision2Seq",
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForMaskedLM",
    "ForQuestionAnswering",
    "PreTrainedModel",
)
_DIRECT_DEVICE_LOAD_KWARGS = frozenset({"device_map", "low_cpu_mem_usage"})
_HASH_BUILDER_NAMES = frozenset(
    {
        "blake2b",
        "blake2s",
        "sha256",
        "sha1",
        "md5",
        "sha512",
        "_digest_into",
        "hexdigest",
    }
)
_HASH_FEED_NAMES = frozenset(
    {
        "_digest_into",
        "update",
        "blake2b",
        "blake2s",
        "sha256",
        "sha1",
        "md5",
        "tobytes",
    }
)
_ON_DEVICE_REDUCTION_ATTRS = frozenset(
    {"sum", "vector_norm", "norm", "mean", "amax", "amin"}
)
_EXEMPT_STATE_DICT_HASH_OWNERS = frozenset({"digest_state_dict"})


def _is_hf_model_loader_name(name: str) -> bool:
    return name.startswith(_HF_MODEL_CLASS_PREFIXES) or name.endswith(
        _HF_MODEL_CLASS_SUFFIXES
    )


class _PretrainedLoadVisitor(ast.NodeVisitor):
    """Post-order AST visitor detecting `AutoModel*.from_pretrained(...).to(device)` without `device_map`."""

    def __init__(self) -> None:
        self._attr_by_id: dict[int, tuple[str, int]] = {}
        self._pretrained_by_id: dict[int, tuple[ast.Call, str]] = {}
        self._assigned_pretrained: dict[str, tuple[ast.Call, str]] = {}
        self.hits: list[tuple[ast.Call, str]] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        self._attr_by_id[id(node)] = (node.attr, id(node.value))

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        loaded = self._pretrained_by_id.get(id(node.value))
        if not loaded:
            return
        for target in node.targets:
            target_id = ExpressionReference.decoded(target).identifier
            if target_id:
                self._assigned_pretrained[target_id] = loaded

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        for value in optional_values(node.value):
            loaded = self._pretrained_by_id.get(id(value))
            if not loaded:
                return
            target_id = ExpressionReference.decoded(node.target).identifier
            if target_id:
                self._assigned_pretrained[target_id] = loaded

    def _record_from_pretrained(self, node: ast.Call, receiver_id: int) -> None:
        del receiver_id
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if not chain or len(chain) < 2:
            return
        loader_name = chain[-2]
        if not _is_hf_model_loader_name(loader_name):
            return
        kw_names = frozenset(CallKeywords.of(node.keywords).names)
        if not (kw_names & _DIRECT_DEVICE_LOAD_KWARGS):
            self._pretrained_by_id[id(node)] = (node, loader_name)

    def _record_device_transfer(self, node: ast.Call, receiver_id: int) -> None:
        chained = self._pretrained_by_id.get(receiver_id)
        if chained:
            call_node, loader_name = chained
            self.hits.append((call_node, f"{loader_name}.from_pretrained(...).to(...)"))
            return
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if chain and len(chain) == 2:
            assigned = self._assigned_pretrained.get(chain[0])
            if assigned:
                call_node, loader_name = assigned
                self.hits.append(
                    (call_node, f"{loader_name}.from_pretrained(...) -> {chain[0]}.to(...)")
                )

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        attr_info = self._attr_by_id.get(id(node.func))
        if not attr_info:
            return
        attr_name, receiver_id = attr_info
        handler = _PRETRAINED_CALL_HANDLERS.get(attr_name)
        if handler is not None:
            handler(self, node, receiver_id)


_PRETRAINED_CALL_HANDLERS = {
    "from_pretrained": _PretrainedLoadVisitor._record_from_pretrained,
    "to": _PretrainedLoadVisitor._record_device_transfer,
}


class CpuStagedPretrainedLoadSiteFamily(RestatingSiteFamily):
    """Collect HuggingFace `.from_pretrained(...).to(device)` calls staging weights on CPU."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or "from_pretrained" not in parsed_module.source:
            return
        for definition in scoped_definitions(parsed_module):
            if definition.node.name.startswith("test_"):
                continue
            visitor = _PretrainedLoadVisitor()
            for stmt in definition.node.body:
                visitor.visit(stmt)
            seen_lines: set[int] = set()
            for call_node, label in visitor.hits:
                if call_node.lineno in seen_lines:
                    continue
                seen_lines.add(call_node.lineno)
                yield cls.site(
                    parsed_module,
                    call_node,
                    definition.qualname,
                    definition.node.name,
                    (label,),
                )


class CpuStagedPretrainedLoadDetector(SingleFamilyRestatedFactDetector):
    """Pretrained model loaded onto CPU first and moved with `.to(device)`."""

    module_projection_family = CpuStagedPretrainedLoadSiteFamily

    restated = RestatedFact(
        fact="This `.from_pretrained(...).to(device)` call omits `device_map=` and `low_cpu_mem_usage=True`, materializing multi-GB model weights on host CPU RAM before copying them to the accelerator (IMPL-13 / BOUND-2).",
        owner="Direct accelerator model loading belongs to `from_pretrained(..., low_cpu_mem_usage=True, device_map={'': str(device)})` (or the repo's shared model loader).",
        factoring=(
            "Pass `low_cpu_mem_usage=True, device_map={'': str(device)}` directly to `.from_pretrained(...)` "
            "and drop the trailing `.to(device)` call (or call the repo's shared direct-GPU loader)."
        ),
    )
    finding_spec = restated.spec(
        PatternId.CPU_STAGED_PRETRAINED_LOAD,
        "Pretrained model staged on CPU before `.to(device)`",
        "direct-device loading via `low_cpu_mem_usage=True, device_map={'': str(device)}`",
        "HuggingFace model `from_pretrained(...).to(device)` call omitting `device_map` and `low_cpu_mem_usage`",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        labels = _listed(detail for site in sites for detail in site.detail)
        return (
            f"`{symbol}` stages pretrained weights on host CPU ({labels}) without `device_map=` or `low_cpu_mem_usage=True` — "
            "load straight onto the target device with `low_cpu_mem_usage=True, device_map={'': str(device)}`."
        )


def _loop_tensor_hash_probe(_roots: Iterable[ast.AST]):
    has_hash_feed = False
    has_on_device_reduction = False
    for _root in _roots:
        for _node in iter_ast_preorder(_root):
            match _node:
                case ast.Call():
                    terminal = ExpressionReference.decoded(_node.func).terminal_name or ''
                    if terminal in _HASH_FEED_NAMES:
                        has_hash_feed = True
                    if terminal in _ON_DEVICE_REDUCTION_ATTRS:
                        has_on_device_reduction = True
    return (has_hash_feed, has_on_device_reduction)


def _state_dict_hash_visitor(_roots: Iterable[ast.AST]):
    has_hash_builder = False
    raw_hash_loops: list[tuple[ast.For, str]] = []
    for _root in _roots:
        for _node in iter_ast_preorder(_root):
            match _node:
                case ast.Call():
                    terminal = ExpressionReference.decoded(_node.func).terminal_name or ''
                    if terminal in _HASH_BUILDER_NAMES:
                        has_hash_builder = True
                case ast.For():
                    iter_source = ast.unparse(_node.iter)
                    if '.state_dict()' in iter_source:
                        _probe_has_hash_feed, _probe_has_on_device_reduction = _loop_tensor_hash_probe(_node.body)
                        if _probe_has_hash_feed and (not _probe_has_on_device_reduction):
                            raw_hash_loops.append((_node, iter_source))
    return (has_hash_builder, raw_hash_loops)


class StateDictCpuHashSiteFamily(RestatingSiteFamily):
    """Collect functions hashing raw `model.state_dict()` tensors on CPU."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or "state_dict" not in parsed_module.source:
            return
        for definition in scoped_definitions(parsed_module):
            if (
                definition.node.name.startswith("test_")
                or definition.node.name in _EXEMPT_STATE_DICT_HASH_OWNERS
            ):
                continue
            _visitor_has_hash_builder, _visitor_raw_hash_loops = _state_dict_hash_visitor(definition.node.body)
            if _visitor_has_hash_builder and _visitor_raw_hash_loops:
                loop_node, iter_src = _visitor_raw_hash_loops[0]
                yield cls.site(
                    parsed_module,
                    loop_node,
                    definition.qualname,
                    definition.node.name,
                    (iter_src,),
                )


class StateDictCpuHashDetector(SingleFamilyRestatedFactDetector):
    """Function hashes raw `model.state_dict()` tensor bytes on CPU."""

    module_projection_family = StateDictCpuHashSiteFamily

    restated = RestatedFact(
        fact="Iterating `model.state_dict()` to hash raw tensor bytes copies multi-GB model weights from CUDA to CPU on every run instead of indexing immutable weight files by content digest (IMPL-13 / BOUND-2).",
        owner="Model-weight cache identity belongs to a file-digest index over the checkpoint files (`FileDigestIndexCache`) or a batched on-device reduction.",
        factoring=(
            "Replace the `for ..., tensor in model.state_dict().items()` byte-hashing loop with "
            "`FileDigestIndexCache` over the checkpoint safetensors/weight files (or an on-device batched reduction)."
        ),
    )
    finding_spec = restated.spec(
        PatternId.STATE_DICT_CPU_HASH,
        "Raw tensor-byte hashing over `model.state_dict()` loop",
        "checkpoint file-digest indexing (`FileDigestIndexCache`) instead of CUDA->CPU state_dict byte hashing",
        "hashing function iterating `.state_dict()` and feeding raw tensors into a digest without on-device reduction",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        iters = _listed(detail for site in sites for detail in site.detail)
        return (
            f"`{symbol}` iterates `{iters}` and feeds raw tensor bytes into a hasher on CPU — "
            "replace with `FileDigestIndexCache` over the checkpoint files or an on-device scalar reduction."
        )


__all__ = [
    "CpuStagedPretrainedLoadDetector",
    "CpuStagedPretrainedLoadSiteFamily",
    "StateDictCpuHashDetector",
    "StateDictCpuHashSiteFamily",
]
