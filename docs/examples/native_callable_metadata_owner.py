"""Factor current callable metadata into its existing native source owner.

This is an authored syntax plan. Source correspondence and current default
associations remain evidence, not assumptions of callable body behavior.
"""

from nominal_refactor_advisor.codemod import (
    CodemodPlanSequence,
    CodemodSourceSnapshot,
    InsertClassMemberOperation,
    PatchTargetOperation,
    ReplaceFunctionBodyOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
)
from nominal_refactor_advisor.codemod_declaration_source import FunctionSourceAuthority

PATH = "nominal_refactor_advisor/native_call.py"
