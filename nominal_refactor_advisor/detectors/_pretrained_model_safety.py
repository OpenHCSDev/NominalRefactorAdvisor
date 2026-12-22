from __future__ import annotations
import ast
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, iter_ast_preorder
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_HF_MODEL_CLASS_PREFIXES = ('AutoModel',)
_HF_MODEL_CLASS_SUFFIXES = ('ForCausalLM', 'ForImageTextToText', 'ForConditionalGeneration', 'ForVision2Seq', 'ForSequenceClassification', 'ForTokenClassification', 'ForMaskedLM', 'ForQuestionAnswering', 'PreTrainedModel')
_DIRECT_DEVICE_LOAD_KWARGS = frozenset({'device_map', 'low_cpu_mem_usage'})
_HASH_BUILDER_NAMES = frozenset({'blake2b', 'blake2s', 'sha256', 'sha1', 'md5', 'sha512', '_digest_into', 'hexdigest'})
_HASH_FEED_NAMES = frozenset({'_digest_into', 'update', 'blake2b', 'blake2s', 'sha256', 'sha1', 'md5', 'tobytes'})
_ON_DEVICE_REDUCTION_ATTRS = frozenset({'sum', 'vector_norm', 'norm', 'mean', 'amax', 'amin'})
_EXEMPT_STATE_DICT_HASH_OWNERS = frozenset({'digest_state_dict'})

def _find_cpu_staged_pretrained_calls(body: Sequence[ast.stmt]) -> list[tuple[ast.Call, str]]:
    pretrained_by_id: dict[int, tuple[ast.Call, str]] = {}
    assigned_pretrained: dict[str, tuple[ast.Call, str]] = {}
    hits: list[tuple[ast.Call, str]] = []
    def _walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node): _walk(child)
        match node:
            case ast.Assign(targets=targets, value=value) if (loaded := pretrained_by_id.get(id(value))):
                for target in targets:
                    if (tid := ExpressionReference.decoded(target).identifier): assigned_pretrained[tid] = loaded
            case ast.AnnAssign(target=target, value=value) if value is not None and (loaded := pretrained_by_id.get(id(value))):
                if (tid := ExpressionReference.decoded(target).identifier): assigned_pretrained[tid] = loaded
            case ast.Call(func=ast.Attribute(value=recv, attr='from_pretrained')):
                if (chain := ExpressionReference.decoded(node.func).attribute_chain) and len(chain) >= 2 and ((loader := chain[-2]).startswith(_HF_MODEL_CLASS_PREFIXES) or loader.endswith(_HF_MODEL_CLASS_SUFFIXES)) and not (frozenset(CallKeywords.of(node.keywords).names) & _DIRECT_DEVICE_LOAD_KWARGS):
                    pretrained_by_id[id(node)] = (node, loader)
            case ast.Call(func=ast.Attribute(value=recv, attr='to')):
                if (chained := pretrained_by_id.get(id(recv))): hits.append((chained[0], f'{chained[1]}.from_pretrained(...).to(...)'))
                elif (chain := ExpressionReference.decoded(node.func).attribute_chain) and len(chain) == 2 and (assigned := assigned_pretrained.get(chain[0])):
                    hits.append((assigned[0], f'{assigned[1]}.from_pretrained(...) -> {chain[0]}.to(...)'))
    for stmt in body: _walk(stmt)
    return hits

class CpuStagedPretrainedLoadSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or 'from_pretrained' not in parsed_module.source: return
        for definition in scoped_definitions(parsed_module):
            if definition.node.name.startswith('test_'): continue
            seen_lines: set[int] = set()
            for call_node, label in _find_cpu_staged_pretrained_calls(definition.node.body):
                if call_node.lineno not in seen_lines:
                    seen_lines.add(call_node.lineno)
                    yield cls.site(parsed_module, call_node, definition.qualname, definition.node.name, (label,))

class CpuStagedPretrainedLoadDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = CpuStagedPretrainedLoadSiteFamily
    restated = RestatedFact(fact='This `.from_pretrained(...).to(device)` call omits `device_map=` and `low_cpu_mem_usage=True`, materializing multi-GB model weights on host CPU RAM before copying them to the accelerator (IMPL-13 / BOUND-2).', owner="Direct accelerator model loading belongs to `from_pretrained(..., low_cpu_mem_usage=True, device_map={'': str(device)})` (or the repo's shared model loader).", factoring="Pass `low_cpu_mem_usage=True, device_map={'': str(device)}` directly to `.from_pretrained(...)` and drop the trailing `.to(device)` call (or call the repo's shared direct-GPU loader).")
    finding_spec = restated.spec(PatternId.CPU_STAGED_PRETRAINED_LOAD, 'Pretrained model staged on CPU before `.to(device)`', "direct-device loading via `low_cpu_mem_usage=True, device_map={'': str(device)}`", 'HuggingFace model `from_pretrained(...).to(device)` call omitting `device_map` and `low_cpu_mem_usage`', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        return f"`{sites[0].symbol}` stages pretrained weights on host CPU ({_listed((detail for site in sites for detail in site.detail))}) without `device_map=` or `low_cpu_mem_usage=True` — load straight onto the target device with `low_cpu_mem_usage=True, device_map={{'': str(device)}}`."

class StateDictCpuHashSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or 'state_dict' not in parsed_module.source: return
        for definition in scoped_definitions(parsed_module):
            if definition.node.name.startswith('test_') or definition.node.name in _EXEMPT_STATE_DICT_HASH_OWNERS: continue
            has_hash_builder = False
            first_raw_loop: tuple[ast.For, str] | None = None
            for root in definition.node.body:
                for node in iter_ast_preorder(root):
                    if isinstance(node, ast.Call) and (ExpressionReference.decoded(node.func).terminal_name or '') in _HASH_BUILDER_NAMES: has_hash_builder = True
                    elif isinstance(node, ast.For) and first_raw_loop is None and '.state_dict()' in (iter_src := ast.unparse(node.iter)):
                        terms = {ExpressionReference.decoded(n.func).terminal_name or '' for s in node.body for n in iter_ast_preorder(s) if isinstance(n, ast.Call)}
                        if terms & _HASH_FEED_NAMES and not (terms & _ON_DEVICE_REDUCTION_ATTRS): first_raw_loop = (node, iter_src)
            if has_hash_builder and first_raw_loop is not None:
                yield cls.site(parsed_module, first_raw_loop[0], definition.qualname, definition.node.name, (first_raw_loop[1],))

class StateDictCpuHashDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = StateDictCpuHashSiteFamily
    restated = RestatedFact(fact='Iterating `model.state_dict()` to hash raw tensor bytes copies multi-GB model weights from CUDA to CPU on every run instead of indexing immutable weight files by content digest (IMPL-13 / BOUND-2).', owner='Model-weight cache identity belongs to a file-digest index over the checkpoint files (`FileDigestIndexCache`) or a batched on-device reduction.', factoring='Replace the `for ..., tensor in model.state_dict().items()` byte-hashing loop with `FileDigestIndexCache` over the checkpoint safetensors/weight files (or an on-device batched reduction).')
    finding_spec = restated.spec(PatternId.STATE_DICT_CPU_HASH, 'Raw tensor-byte hashing over `model.state_dict()` loop', 'checkpoint file-digest indexing (`FileDigestIndexCache`) instead of CUDA->CPU state_dict byte hashing', 'hashing function iterating `.state_dict()` and feeding raw tensors into a digest without on-device reduction', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` iterates `{_listed((detail for site in sites for detail in site.detail))}` and feeds raw tensor bytes into a hasher on CPU — replace with `FileDigestIndexCache` over the checkpoint files or an on-device scalar reduction.'
__all__ = ['CpuStagedPretrainedLoadDetector', 'CpuStagedPretrainedLoadSiteFamily', 'StateDictCpuHashDetector', 'StateDictCpuHashSiteFamily']
