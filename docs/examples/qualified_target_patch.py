"""Build a focused patch for an owned copy of a frozen source tree.

The caller supplies the copied file, not the immutable archive. Both sibling
classes may contain the old text; only TerminalOutput.mode is selected. This
is an intentional behavior change, not a behavior-equivalence certificate.
"""

from nominal_refactor_advisor.codemod import PatchTargetOperation
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import SourceTextReplacement
