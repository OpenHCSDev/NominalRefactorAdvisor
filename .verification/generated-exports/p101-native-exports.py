"""Run the retained real consumer, then qualify current native export slots.

Current slots do not certify historical factory calls or arbitrary later reads.
"""
from pathlib import Path
import runpy
import sys

consumer_script = '/home/ts/.cache/agent-scratch/sol-arraypipe-training-map/p101-inspect-consumer.py'
sys.argv = [
    consumer_script,
    'train_offbox.application',
    '/home/ts/wt/sol-arraypipe-training-map--4db1b873b9d2409aaacbdfa1a8494049--personal-model',
    'arraypipe.agent.services.architecture_projection_service',
]
runpy.run_path(consumer_script, run_name='__main__')

from arraypipe.config import pipeline_config
from nominal_refactor_advisor.captured_reference import CapturedNativeObject, InitialNativeIsland
import nominal_refactor_advisor.captured_reference as producer

owned_root = Path(__file__).resolve().parents[2]
assert Path(producer.__file__).resolve().is_relative_to(owned_root)
initial = InitialNativeIsland((pipeline_config,))
namespace = initial.namespace_for_storage(vars(pipeline_config))
lazy = namespace.require_current_member('PipelineConfig')
base = namespace.require_current_member('GlobalPipelineConfig')
assert isinstance(lazy, CapturedNativeObject)
assert isinstance(base, CapturedNativeObject)
assert lazy.value is pipeline_config.PipelineConfig
assert base.value is pipeline_config.GlobalPipelineConfig
assert lazy.value is not base.value
print('CURRENT_EXPORTS exact_lazy=true exact_replacement_global=true distinct=true', flush=True)
assert namespace.require_current_member('NraMissingExportForControl') is None
print('MISSING_DICTIONARY_SLOT absent=true callback_verdict=none', flush=True)

original = pipeline_config.PipelineConfig
try:
    pipeline_config.PipelineConfig = pipeline_config.GlobalPipelineConfig
    try:
        namespace.require_current_member('PipelineConfig')
    except ValueError as error:
        print('REBOUND_EXPORT_REFUSED', str(error), flush=True)
    else:
        raise AssertionError('Rebound generated export retained the old object identity')
finally:
    pipeline_config.PipelineConfig = original
assert namespace.require_current_member('PipelineConfig').value is original
print('RESTORED_CURRENT_SLOT historical_execution_proof=false', flush=True)
print('P101_NATIVE_EXPORTS_EXIT=0', flush=True)
