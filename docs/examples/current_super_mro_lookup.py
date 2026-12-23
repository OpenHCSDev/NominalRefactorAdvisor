"""Derive current parent-member selection through the existing native MRO owner.

The authored plan adds an operand-selection contract, not super activation,
descriptor execution or generated-class construction evidence.
"""

import ast

from nominal_refactor_advisor.codemod import (
    CodemodPlanSequence,
    CodemodSourceSnapshot,
    PatchTargetOperation,
    ReplaceFunctionBodyOperation,
    ReplaceFunctionSignatureOperation,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_source_edits import (
    SourceTextGeometry,
    SourceTextSpan,
)

PATH = "nominal_refactor_advisor/native_class_mro.py"
