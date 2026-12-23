"""Keep current-code validation outside retained syntax projections.

This authored syntax plan removes stored AST and cached parameter observations;
it does not admit a captured-function activation or metaclass construction.
"""

import ast
from textwrap import dedent, indent

from nominal_refactor_advisor.codemod import (
    CodemodPlanSequence,
    CodemodSourceSnapshot,
    InsertClassMemberOperation,
    PatchTargetOperation,
    PrependFunctionBodyOperation,
    ReplaceFunctionBodyOperation,
    ReplaceFunctionDecoratorsOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
)
from nominal_refactor_advisor.codemod_source_edits import (
    SourceTextGeometry,
    SourceTextSpan,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    FunctionBodySourceAuthority,
    FunctionSourceAuthority,
)

PATH = "nominal_refactor_advisor/native_call.py"
