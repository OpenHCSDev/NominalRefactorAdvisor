"""Bounded actual relocation: path suffixes need their original ROOT receiver."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import runpy

from nominal_refactor_advisor.codemod import relocate_module_operation, run_codemod
from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.refactors import module_move
from nominal_refactor_advisor.refactors.module_string_segment import PythonModuleStringSegment
from nominal_refactor_advisor.product_flow import BinaryResultValue, CompactFlowValue, CompactValueUse
from nominal_refactor_advisor.source_execution import SourceModuleExecution

parser = argparse.ArgumentParser()
parser.add_argument('--require-fixed', action='store_true')
parser.add_argument('--trace-original-context', action='store_true')
arguments = parser.parse_args()
original_contexts = []
original_path_replacement = module_move._ModuleIdentityStrings._path_replacement


def trace_path_replacement(identity, original, path):
    if isinstance(original, PythonModuleStringSegment) and path == 'client/history_state.py':
        parent = original.parsed.syntax_index.parent_by_node[original.node]
        if not isinstance(parent, ast.BinOp) or parent.right is not original.node:
            raise RuntimeError('Actual ROOT fragment lost its original enclosing binary node')
        projection = SourceModuleExecution.from_module(original.parsed).source
        operation = projection.node_operation(parent, CompactValueUse)
        production = operation.event.value
        if not isinstance(production, BinaryResultValue):
            raise RuntimeError('Actual ROOT join lost its original operand graph')
        context = projection.context_for_owner(operation.owner)
        receiver = projection.value_operation(CompactFlowValue(context, production.inputs[0]))
        if receiver.node is not parent.left:
            raise RuntimeError('Actual ROOT receiver belongs to another expression')
        original_contexts.append({
            'where': original.where,
            'literal': original.node.value,
            'original_join': ast.unparse(parent),
            'original_receiver': ast.unparse(receiver.node),
            'operation_owner': type(operation.owner).__name__,
            'same_original_operand': True,
            'activation_proved': False,
        })
    return original_path_replacement(identity, original, path)


if arguments.trace_original_context:
    module_move._ModuleIdentityStrings._path_replacement = trace_path_replacement
engine = Path(module_move.__file__).resolve()
if engine != Path.cwd() / 'nominal_refactor_advisor/refactors/module_move.py':
    raise RuntimeError(('wrong producer', engine))
results = []
for case_name, prefix in (('successor_root', 'comms_client'), ('old_root', 'toad')):
    case = Path(__file__).resolve().parent / 'cases' / case_name
    old = case / 'src/toad/client/history_state.py'
    new = case / 'src/comms_client/client/history_state.py'
    reader = case / 'tests/guards/reader.py'
    reader_source = (
        'import ast\nfrom pathlib import Path\n'
        f"ROOT = Path(__file__).resolve().parents[2] / 'src/{prefix}'\n"
        'def read_names():\n'
        "    for path in (ROOT / 'client/history_state.py',):\n"
        '        tree = ast.parse(path.read_text())\n'
        '        return [node.name for node in tree.body if isinstance(node, ast.ClassDef)]\n'
    )
    sources = {
        str(case / f'src/{package}/{suffix}'): ''
        for package in ('toad', 'comms_client')
        for suffix in ('__init__.py', 'client/__init__.py')
    }
    sources.update({str(old): 'class HistoryState:\n    pass\n', str(reader): reader_source})
    if new.exists():
        new.unlink()
    for file_path, text in sources.items():
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    snapshot = CodemodSourceSnapshot.from_source_mapping(sources, analysis_roots=(case,))
    inferred_old_root = str(old)[:-len('client/history_state.py')]
    result = {
        'case': case_name,
        'reader': str(reader),
        'reader_sha256': hashlib.sha256(reader.read_bytes()).hexdigest(),
        'actual_declared_root': str(reader.parents[2] / f'src/{prefix}'),
        'string_owner_inferred_root': inferred_old_root,
    }
    try:
        applied = run_codemod(relocate_module_operation(old, new), snapshot=snapshot, apply=True)
    except CodemodPlanPreflightError as error:
        if new.exists() or any(Path(path).read_bytes().decode() != text for path, text in sources.items()):
            raise RuntimeError('Preflight failure wrote source') from error
        result.update(outcome='preflight_before_writes', message=str(error))
        results.append(result)
        if arguments.require_fixed and case_name == 'successor_root':
            raise
    else:
        if case_name != 'successor_root':
            raise RuntimeError('Unmigrated old ROOT was silently admitted')
        if not new.exists() or old.exists() or reader.read_text() != reader_source:
            raise RuntimeError('Incorrect relocation or rewritten relative fragment')
        # Execute only this controlled consumer after real native application.
        application = runpy.run_path(str(reader))
        if application['read_names']() != ['HistoryState']:
            raise RuntimeError('Relocated consumer reads the wrong file')
        result.update(outcome='applied_and_read_actual_file', written_paths=applied.written_paths)
        results.append(result)
if arguments.trace_original_context and len(original_contexts) != 2:
    raise RuntimeError(('Original ROOT contexts not reached', original_contexts, results))
print(json.dumps({
    'producer': str(engine),
    'producer_sha256': hashlib.sha256(engine.read_bytes()).hexdigest(),
    'results': results,
    'original_contexts': original_contexts,
}, indent=2), flush=True)
module_move._ModuleIdentityStrings._path_replacement = original_path_replacement
