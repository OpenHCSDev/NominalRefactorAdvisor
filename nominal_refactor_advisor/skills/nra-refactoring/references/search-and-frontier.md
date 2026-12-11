# Rank moves, inspect evidence, then choose an action

## Look ahead in projected source

The existing search CLI plays refactor concepts in memory and ranks their continuations:

```bash
nra path/to/small/package --search-refactors \
  --search-depth 1 --search-width 1 --search-max-targets 8 --search-workers 1 \
  --analysis-workers 1 --json
```

These are explicit example bounds, not copied defaults or a runtime guarantee. Start with the actual package you intend to change. Search builds projected states and can consume substantial memory even with one worker. Inspect `nra --help` in the running build for all `--search-*` controls: `SearchBudgetArguments` derives them from `SearchBudget` fields. Supplying a search budget flag without `--search-refactors` is an input error.

`--search-workers` bounds projected search work; `--analysis-workers` controls the initial scan separately. The search starts from a complete detector scan, not only the findings a chosen move is expected to remove.

The search keeps three axes separate: findings removed per estimated diff token, add-member edits removed, and members made derived. The Pareto front keeps moves that no other move matches or improves on every axis while improving at least one. Lookahead can retain a modest first move that enables a stronger continuation. Diff-token estimates are not measured tokenizer costs; these scores are not certified description-length savings or bit counts. The original files are not written by this search example.

## Do not confuse three different products

- **Search ranking:** `SearchTurn` compares projected moves and continuations under the selected budgets.
- **Evidence clusters and work slices:** a `RefactorPlan` groups related evidence; a bounded frontier helps choose disjoint work. Titles, scores and a printed command do not establish an executable migration.
- **Executable evidence:** inspect the actual finding, source snapshot, recipe evaluation, needed inputs and proof obstacles. The selected recipe must retain its source identity through later moves. An unassessed anchor is a preview, not a ready action.

Use the existing `FixAnchor`/`FindingNeedPrompt` command authority for a finding's action and requested owner picks. Do not invent another shell formatter from a cluster title. A clean preview proves its admitted preflights; it does not prove complete caller migration or arbitrary runtime behavior. Read the resulting diff and the native evidence for the actual consumers before applying.

Use only the APIs and status fields present in the running build. Keep preview anchors distinct from assessed executable records; do not turn a rendered command into proof.

## Assess an existing scan without starting another search

With an existing `CodemodWorkflowScan` named `scan` and its `Path` named `root`:

```python
from nominal_refactor_advisor.refactor_frontier import RefactorPlanFrontier

frontier = RefactorPlanFrontier.from_scan(scan, root)
for execution in frontier.executions:
    print(execution.source_state_id)
    print(execution.plan.application_blocked, execution.plan.application_block_reason)
    for command in execution.ready_fix_commands:
        print(command)
```

`from_scan` builds the native finding-backed plan against `scan.source_snapshot`; it does not start another scan or search. Native synthesis/assessment still has a cost. Pass already-computed `SearchTurn` objects through `lookahead=...` when needed; search scores remain separate from native proof.

Read the joined result by evidence role:

- `slices` contains finding IDs, source evidence and certified-savings ranking. Zero certified MDL savings, or `in_frontier=False`, does not by itself block an executable recipe.
- `executions` retains the actual snapshot and native plan in Python, and reports `source_state_id`, assessments, selected document, trajectory and application obstacles. Match its finding IDs to the slice instead of treating a cluster title as the migration.
- `unassessed_finding_ids` identifies findings with no native assessment. An empty list means assessment coverage, not that every assessment is clean or every migration is complete.
- `ready_fix_commands` comes from selected recipes in an unblocked native plan. Each command re-evaluates its file scope when run; the shell text does not carry the retained plan's original evidence or grant apply permission. Read the plan, trajectory and needed inputs first.

A native trajectory can be complete and clean, with an apply hint for the same finding/source state, even when its slice has zero certified savings. Zero savings also supplies none of the missing proof: check the actual assessments and trajectory. JSON evidence does not establish another output format, installed-runtime pickup or universal migration coverage; verify the surface and build you use.

## Keep existing tools discoverable

For deleting a whole top-level declaration, use the native `DeleteTargetOperation` with a `SourceRewriteTarget`, including when the declaration has decorators. `delete-member` is a class-member CLI operation, not a top-level delete command. A partial `PatchTargetOperation` is not a substitute for whole-declaration deletion. See the maintained [operation catalog](../docs/source/api/codemod_catalog.rst) and [public API](../docs/source/api/public_api.rst).

Before a package move, inventory original broken imports with the existing `ModuleTree.unresolved` authority over the supplied snapshot. That is different from the `stale-members` attribute query. See [the batching guide](batching.md#inventory-original-import-obligations-before-a-package-move); retain original and introduced obligations separately rather than building another checker.
