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


def fresh_definition_window_plan(
    snapshot: CodemodSourceSnapshot,
) -> CodemodPlanSequence:
    """Parse fresh syntax only inside the compiler-authenticated body window."""
    return CodemodPlanSequence.from_operations(
        (
            ReplaceFunctionBodyOperation(
                target=SourceRewriteTarget(
                    file_path="nominal_refactor_advisor/native_compilation.py",
                    qualname="NativePythonCompilation.function_definition",
                ),
                body_source='''"""Match current code, then expose fresh positioned syntax for its body only.

Defaults, closure values, globals, activation and effects need independent
evidence. Neither executable code nor mutable syntax is retained by this query.
"""
span = self.function_source_span(function)
start_line_index = function.__code__.co_firstlineno - 1
window = SourceByteSpan(
    start_line_index=start_line_index,
    end_line_index=span.end_line_index,
    start_byte=0,
    end_byte=span.end_byte,
)
source = window.segment(tuple(self.source.splitlines(keepends=True)))
if span.start_byte:
    source = "if True:\\n" + source
parsed = ast.parse(source)
ast.increment_lineno(parsed, start_line_index - bool(span.start_byte))
definitions = tuple(
    node
    for node in ast.walk(parsed)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    and SourceByteSpan.require_node(node) == span
)
if len(definitions) != 1:
    raise ValueError("Native body has no unique function source declaration")
return definitions[0]
''',
            ),
        )
    )
