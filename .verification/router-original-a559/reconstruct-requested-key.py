"""Reconstruct the saved request's key and input manifest; never invoke analysis."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.diff_base import _module_sources_digest, _project_base_modules
from nominal_refactor_advisor.fork_point_types import ForkPointKey
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.type_checker_session import SourceTexts

out = Path(__file__).resolve().parent
journal = ReceiptJournal.default()
operation = OperationIdentity.parse('a5596eca4cea4cc897fe810d1c9c4821')
receipt = journal.read(operation)
request = receipt.request
submitted = request.diff_inputs
corpus = journal.read_inputs(operation)
anchor = submitted.head_scope or submitted.base_scope
repo_root = Path(request.cwd)
with corpus.activated():
    head = parse_python_module_roots(
        anchor.analysis_roots, use_parse_cache=False, source_policy=submitted.source_policy,
    )
    base = _project_base_modules(
        repo_root, head,
        submitted.base_scope.analysis_roots if submitted.base_scope else anchor.analysis_roots,
        submitted.source_policy, git_changes=submitted.changes,
        untracked_paths=submitted.untracked_paths, base_sources=submitted.base_sources,
    )
    state = SourceTexts(tuple(base))
    key = ForkPointKey.of(
        repo_root=str(repo_root), fork_point=submitted.submitted_ref.merge_base,
        base=state, code=request.code,
    )
    overridden = frozenset(path for path, _name, _text in state.state)
    providers = [
        {'path': str(path), 'sha256': hashlib.sha256(content).hexdigest(), 'stat': asdict(observed)}
        for path, content, observed in corpus.compiler_sources()
        if str(path) not in overridden
    ]
    report = json.loads((out / 'native.stdout').read_text())
    head_identity = _module_sources_digest(head)
    base_identity = _module_sources_digest(base)
    if head_identity != report['inputs']['head']['identity']:
        raise ValueError('Reconstructed head differs from the original report input')
    if base_identity != report['inputs']['base']['identity']:
        raise ValueError('Reconstructed base differs from the original report input')
    result = {
        'operation': operation.hex,
        'head_manifest_matches_original_report': True,
        'base_manifest_matches_original_report': True,
        'basis': 'Reconstructed requested key from retained inputs and owning runtime; not a recovered held-key record.',
        'head_modules': len(head), 'base_modules': len(base),
        'head_identity': head_identity, 'base_identity': base_identity,
        'requested_key': asdict(key),
        'supplied_remaining_compiler_providers': providers,
        'actual_unseen_provider_reads': 'not retained here',
        'raw_compiler_pair': 'not retained here',
    }
(out / 'reconstructed-requested-key.json').write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k != 'supplied_remaining_compiler_providers'}, indent=2))
print('RETAINED_PROVIDER_COUNT', len(providers))
