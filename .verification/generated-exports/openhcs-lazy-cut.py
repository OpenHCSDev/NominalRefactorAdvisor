"""Exercise real OpenHCS lazy_exports without assigning or inventing an export."""
import importlib
from pathlib import Path
import sys

dto = importlib.import_module('openhcs.agent.dto')

from nominal_refactor_advisor.captured_reference import CapturedNativeObject, InitialNativeIsland
import nominal_refactor_advisor.captured_reference as producer

assert Path(producer.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2])
assert 'RenderedSource' in dto.__all__
assert 'RenderedSource' not in vars(dto)
initial = InitialNativeIsland((dto,))
namespace = initial.namespace_for_storage(vars(dto))
assert namespace.require_current_member('RenderedSource') is None
assert namespace.require_current_member('NraMissingExportForControl') is None
print('BEFORE_HOOK dictionary_slot_absent=true attribute_absence_unproved=true', flush=True)

try:
    getattr(dto, 'NraMissingExportForControl')
except AttributeError as error:
    print('MISSING_ATTRIBUTE_REFUSED', str(error), flush=True)
else:
    raise AssertionError('The real lazy-export hook accepted an undeclared name')
assert 'RenderedSource' not in vars(dto)

from openhcs.agent.dto import RenderedSource
from arraypipe.agent.dto.common import RenderedSource as original
assert RenderedSource is original
assert vars(dto)['RenderedSource'] is original
print('REAL_FROM_IMPORT exact_supplier_identity=true cached_in_original_module=true', flush=True)
try:
    namespace.require_current_member('RenderedSource')
except ValueError as error:
    print('OLD_CUT_REFUSED', str(error), flush=True)
else:
    raise AssertionError('A pre-hook dictionary witness admitted the post-hook slot')

after = InitialNativeIsland((dto,))
current = after.namespace_for_storage(vars(dto)).require_current_member('RenderedSource')
assert isinstance(current, CapturedNativeObject)
assert current.value is original
assert after.namespace_for_storage(vars(dto)).require_current_member('NraMissingExportForControl') is None
print('AFTER_HOOK exact_current_identity=true historical_execution_proof=false', flush=True)
print('OPENHCS_LAZY_CUT_EXIT=0', flush=True)
