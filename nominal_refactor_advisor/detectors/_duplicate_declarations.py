"""A class name bound twice by straight-line `class` statements in one body.

The second statement rebinds the name, so the first class is unreachable by
that name: an edit to it changes nothing a reader sees, and nothing says which
of the two is meant (paper1 Theorem 4.7: an independently edited copy drifts).
Definitions in different `if`/`try` branches are alternatives, not copies, and
are left alone: only the direct statements of a module or class body count.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


def _rebound_classes(
    body: Sequence[ast.stmt], scope: str
) -> Iterator[tuple[str, ast.ClassDef, ast.ClassDef]]:
    """Each class statement in `body` that rebinds a name an earlier class
    statement of the same body bound, with the one it hides; then the same for
    every class body inside it."""

    first_by_name: dict[str, ast.ClassDef] = {}
    for stmt in body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        first = first_by_name.setdefault(stmt.name, stmt)
        if first is not stmt:
            yield scope, first, stmt
        yield from _rebound_classes(stmt.body, f"{scope}.{stmt.name}")


class DuplicateClassDeclarationSiteFamily(RestatingSiteFamily):
    """Collect class statements that rebind a class name in the same body."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        for scope, first, second in _rebound_classes(
            parsed_module.module.body, parsed_module.module_name
        ):
            yield RestatingSite(
                file_path=parsed_module.file_path,
                lineno=second.lineno,
                symbol=f"{scope}.{second.name}",
                group=f"{parsed_module.file_path}:{second.lineno}:{second.name}",
                detail=(
                    str(first.lineno),
                    "identical" if ast.dump(first) == ast.dump(second) else "different",
                ),
            )


class DuplicateClassDeclarationDetector(SingleFamilyRestatedFactDetector):
    """Flag a class statement that rebinds a class name declared earlier in the same body."""

    module_projection_family = DuplicateClassDeclarationSiteFamily
    restated = RestatedFact(
        fact="the class this name binds in this module or class body",
        owner="one `class` statement per name in a body",
        factoring=(
            "Delete the copy the name no longer reaches, merging any difference "
            "into the one that stays."
        ),
    )
    finding_spec = restated.spec(
        PatternId.DUPLICATE_CLASS_DECLARATION,
        "Class name declared twice in one body",
        "delete the shadowed copy and keep one `class` statement per name",
        "a `class` statement rebinding a name an earlier `class` statement of the same body bound",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.CLASS_FAMILY,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        first_line, sameness = site.detail
        return (
            f"`{site.symbol}` at line {site.lineno} rebinds the class declared at line "
            f"{first_line} of the same body ({sameness} body); the earlier class is "
            "unreachable by its name, so edits to it are dead. Delete one copy."
        )
