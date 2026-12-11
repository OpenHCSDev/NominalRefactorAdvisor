"""Insert a method and its alias in one recipe, then edit in a second stage.

Pass build_plan(file_path) directly to run_codemod for this grouping. Passing
an operation list/tuple instead creates one reindexed stage per operation;
it does not put those operations in one same-snapshot recipe.
"""

import json
import sys

from nominal_refactor_advisor.codemod import (
    CodemodPlanDocument,
    CodemodPlanSequence,
    InsertClassMemberOperation,
    RefactorRecipe,
    ReplaceFunctionBodyOperation,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.json_reports import json_report_object


def build_plan(file_path: str) -> CodemodPlanSequence:
    owner = SourceRewriteTarget(file_path=file_path, qualname="Visitor")
    # Keep both insertions in ONE recipe. Passing their operations directly to
    # run_codemod would reindex between them and could place the alias first.
    members = CodemodPlanDocument(
        recipes=(
            RefactorRecipe(
                recipe_id="method-and-alias",
                operations=(
                    InsertClassMemberOperation(
                        target=owner,
                        source="def visit(self): return 'initial'",
                    ),
                    InsertClassMemberOperation(
                        target=owner,
                        source="visit_alias = visit",
                    ),
                ),
            ),
        ),
    )
    update = CodemodPlanSequence.from_operations(
        (
            ReplaceFunctionBodyOperation(
                target=SourceRewriteTarget(
                    file_path=file_path, qualname="Visitor.visit"
                ),
                body_source="return 'updated'",
            ),
        )
    )
    return CodemodPlanSequence.compose((members, update))


if __name__ == "__main__":
    print(json.dumps(json_report_object(build_plan(sys.argv[1])), indent=2))
