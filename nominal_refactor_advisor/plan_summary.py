"""The few lines a synthesized plan prints before its JSON.

A plan's JSON ends in per-record statuses, and a reader who stops at
`needs_input` takes it for "no fix exists". The summary says first what the plan
would change, what it still needs from the reader (each owner pick by name, with
its candidates and the rerun that supplies it; each proof or source need at its
file:line), and the exact command that applies it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from nominal_refactor_advisor.finding_fix import display_path
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipePlan,
    RefactorRecipe,
)


@dataclass(frozen=True)
class FindingRecipePlanSummary:
    """What one synthesized plan changes, needs and takes to apply."""

    plan: FindingRecipePlan
    apply_command: str
    applying: bool
    record_limit: int = 20

    @staticmethod
    def recipe_line(recipe: RefactorRecipe) -> str:
        """One recipe as the files and declarations it targets, then its reason."""

        targets: dict[str, list[str]] = {}
        for operation in recipe.operations:
            for target in operation.referenced_source_targets():
                names = targets.setdefault(target.file_path or "", [])
                if target.qualname and target.qualname not in names:
                    names.append(target.qualname)
        where = "; ".join(
            f"{display_path(path)} ({', '.join(names)})" if names else display_path(path)
            for path, names in targets.items()
            if path
        )
        reason = recipe.reason or next(
            (operation.rationale for operation in recipe.operations if operation.rationale),
            recipe.recipe_id,
        )
        return f"  {where or recipe.recipe_id}: {reason}"

    @staticmethod
    def capped(lines: Iterable[str], count: int, limit: int, noun: str) -> tuple[str, ...]:
        shown = tuple(lines)
        if count <= limit:
            return shown
        return (*shown, f"  ... and {count - limit} more {noun} (see the JSON)")

    def lines(self) -> tuple[str, ...]:
        report = self.plan.report
        recipes = self.plan.document.recipes
        prompts = tuple(
            prompt for record in report.records if (prompt := record.need_prompt)
        )
        header = (
            f"Plan: {report.candidate_count} ready, {report.rejected_count} need "
            f"input, {report.unsupported_count} need NRA, of {len(report.records)} "
            "finding(s)."
        )
        changes = (
            (
                "Would change:" if not self.applying else "Changing:",
                *self.capped(
                    (self.recipe_line(recipe) for recipe in recipes[: self.record_limit]),
                    len(recipes),
                    self.record_limit,
                    "recipe(s)",
                ),
            )
            if recipes
            else ("Would change: nothing yet; every finding below still needs input.",)
        )
        needs = (
            (
                "Needs from you:",
                *self.capped(
                    (
                        line
                        for prompt in prompts[: self.record_limit]
                        for line in prompt.lines()
                    ),
                    len(prompts),
                    self.record_limit,
                    "finding(s)",
                ),
            )
            if prompts
            else ("Needs from you: nothing.",)
        )
        if self.applying:
            apply_line = "Applying now."
        elif self.plan.application_blocked:
            apply_line = f"Cannot apply yet: {self.plan.application_block_reason}."
        elif recipes:
            apply_line = f"Apply: {self.apply_command}"
        else:
            apply_line = "Apply: nothing to apply until the needs above are met."
        histogram = self.plan.report.refusal_histogram
        refusals: tuple[str, ...] = ()
        if histogram:
            refusals = (
                "Top refusal buckets (by lost LOC):",
                *self.capped(
                    (
                        f"  - [~{bucket.lost_loc} LOC | {bucket.count} finding(s) | "
                        f"{', '.join(bucket.detectors)}] {bucket.reason_pattern}"
                        for bucket in histogram[:8]
                    ),
                    len(histogram),
                    8,
                    "refusal bucket(s)",
                ),
            )
        return (header, *changes, *needs, *refusals, apply_line)

    def render(self) -> str:
        return "\n".join(
            (*self.lines(), "--- plan JSON follows (pass --json for the JSON alone) ---")
        )


__all__ = ("FindingRecipePlanSummary",)
