"""Project namespace-key annotations to the new key contract through the DSL.

The selected modules' NativeScalar annotations denote dictionary slots except
the explicitly retained scalar-value query. Constants and scalar producers in
the compiler retain their narrower contract. This is an authored syntax plan,
not a claim that changing an annotation proves dictionary operation behavior.
"""

import ast
from itertools import accumulate

from nominal_refactor_advisor.codemod import (
    CodemodPlanSequence,
    CodemodSourceSnapshot,
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
)
from nominal_refactor_advisor.source_geometry import SourceByteSpan

KEY_MODULES = (
    "nominal_refactor_advisor/captured_reference.py",
    "nominal_refactor_advisor/source_entry.py",
    "nominal_refactor_advisor/source_execution.py",
    "nominal_refactor_advisor/native_call.py",
)
