"""Share exact decorator markers and retain only immutable body-window geometry.

This authored syntax plan changes ownership; it does not prove body activation.
"""

from textwrap import dedent

from nominal_refactor_advisor.refactors.class_base import AddClassBaseOperation
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation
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

GEOMETRY = "nominal_refactor_advisor/source_geometry.py"
EDITS = "nominal_refactor_advisor/codemod_source_edits.py"
COMPILATION = "nominal_refactor_advisor/native_compilation.py"
