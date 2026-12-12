"""Qualify the module-table lowering on the actual initialized P101 consumer."""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parents[2]
runpy.run_path(str(root / '.verification/generated-exports/p101-native-exports.py'), run_name='__main__')

from arraypipe.config import pipeline_config
from mypy.build import build
from mypy.modulefinder import BuildSource
from nominal_refactor_advisor.ast_tools import PythonModuleInputs, PythonModuleParseContext
from nominal_refactor_advisor.captured_reference import InitialNativeIsland
from nominal_refactor_advisor.module_exports import InitialModuleExports
from nominal_refactor_advisor.mypy_module_exports import InitialModuleExportsPlugin
from nominal_refactor_advisor.type_checker_session import TypeCheckerSession

options = TypeCheckerSession.options()
options.export_types = True
options.preserve_asts = True
options.mypy_path = [
    '/home/ts/wt/sol-arraypipe-training-map--P50--arraypipe/src',
    '/home/ts/wt/sol-arraypipe-training-map--4db1b873b9d2409aaacbdfa1a8494049--personal-model',
]
initial = InitialNativeIsland((pipeline_config,))
source = PythonModuleInputs.current().source_module(
    Path(pipeline_config.__file__),
    PythonModuleParseContext(analysis_root=Path('/home/ts/wt/sol-arraypipe-training-map--P50--arraypipe/src')),
).parse()
exports = InitialModuleExports(initial, source)
print('COMPUTED_INPUT_NAMES', sorted(exports.computed_names), flush=True)
plugin = InitialModuleExportsPlugin(options, (exports,))
path = Path('/home/ts/wt/sol-arraypipe-training-map--P50--arraypipe/src/arraypipe/agent/services/architecture_projection_service.py')
result = build(
    [BuildSource(str(path), 'arraypipe.agent.services.architecture_projection_service', path.read_text())],
    options,
    extra_plugins=[plugin],
)
print('ACTUAL_MYPY_ERRORS', *result.errors, sep='\n', flush=True)
assert not any('has no attribute "PipelineConfig"' in error for error in result.errors)
print('P101_EXPORT_LOWERING_EXIT=0', flush=True)
