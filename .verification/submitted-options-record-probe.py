"""Actual CLI normalization/request serialization, without submitting an operation."""
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.cli import CliArguments, SubmittedCliExecutionOptions
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest

root = Path(__file__).parent / ('options-record-' + uuid4().hex)
root.mkdir()
(root / 'model.py').write_text('def value():\n    return 1\n')
argv = (str(root), '--json', '--json-payload', 'minimal', '--no-cache', '--analysis-workers', '1')
live = CliArguments.from_argv(argv)
options = live.execution_options
assert isinstance(options, SubmittedCliExecutionOptions)
request = live.heavy_request
source = request.source()
(root / 'request.py').write_text(source)
rebuilt = HeavyRequest.from_source(source)
assert rebuilt.execution_options == options
assert request.scope == rebuilt.scope
worker = CliArguments.from_argv(argv, execution_options=rebuilt.execution_options)
assert worker.execution_options == options
assert worker.detector_config == live.detector_config
assert worker.source_policy == live.source_policy
assert worker.configured_parse_cache_dir == live.configured_parse_cache_dir
print('SUBMITTED_OPTIONS_RECORD_PASS', type(rebuilt.execution_options).__name__, options, root, flush=True)
