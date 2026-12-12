# Changed-call binding demand (54664)

Base: `47460d75`. This is a source-only cost repair, not generated-constructor admission or installation.

## Owner trace

`codemod_runtime.py` builds `ChangedCallBindingProof` from the original before/after source repositories and their parsed modules. Previously `parameter_changes` demanded every module's compact declarations before comparing every surviving header.

The compared facts are source-local: `CompactFunctionDeclaration` stores its signature, lexical owner and decorators (`product_flow.py:3150`); `binding_kind` uses that owner and those decorators (`:3205`); `signature_decorator_hazard` uses those decorators (`:3225`). This is not a claim that unchanged source preserves execution, diagnostic results or external effects.

The proof now compares ordered source-text groups keyed by original path/module identity, demands candidate headers only from changed groups, then gets complete declaration groups through the existing `SourceProductFlowRepository.projections_for_symbol` authority. That authority accepts a batch in one module pass; it keeps shorter module prefixes, overlapping names, original order and repeated observations. No consumer-side resolver, fabricated function, effect admission, backward adapter or changed-call fallback was added. Actual invocation coverage and annotation/native namespace checks are unchanged.

## Actual controls

Programs and raw outputs are in `.verification/call-binding-cost/`.

- 40 actual source modules / 1,200 functions, one deleted function: surviving header comparisons **1,199 → 29**, retained before/after module projections **80 → 2**. Empty change: **1,200 → 0**, projections **80 → 0**.
- Keyword, parameter-annotation and opaque-decorator changes retain exactly the baseline obligation. An initial control wrongly expected a module-level `staticmethod` to change the interface; both producers correctly left it unchanged. That failed control remains in `scoped-controls.log`; `final-decorator.log` records the corrected opaque-decorator case.
- Native overlapping `a.b.target` declarations (module `a` plus nested class, and module `a.b`) retain both before/after rows and fail unique ownership. Repeating an original module retains two rows. Batched owners retain original order. `ownership-controls.log`, EXIT0.
- A new actual `run_codemod(DeleteTargetOperation(...), apply=True)` deletes only `retired`; the resulting real Python application prints `7`. `native-application.log`, EXIT0.
- A new native replacement with an unmigrated keyword caller still raises `CodemodPlanPreflightError / ComposedCallBindings`, naming `target.answer`. Its existing external-source-interference obligation remains OPEN; this is not an unexpected-keyword or activation proof. The uncaught negative control exits 1 and preserves the original source (`changed-call-application.log`).
- Focused mypy checks both edited modules against an archived base package and the candidate: **8 → 8**, byte-identical diagnostic output, both EXIT1. This is not NEW0. Ruff's existing import/style findings remain recorded; no unrelated formatting was applied.

## Original native diff audit

Original operation `bcaf49c26e144558a7309dc503939205` was submitted once. Its client reached the 300-second bound while the baseline seed was running. Read-only recovery returns `ReapedRun`, complete, `execution_reaped=true`, native EXIT0 and **NEW0** for the two edited Python files, against fork point `47460d75`. It scanned 640 modules / 16,704,227 source bytes using published runtime `bff188d6`; diagnostic comparison is explicitly **fresh head against cached baseline**, not complete cold-base/head correctness. Raw recovery is retained in `original-audit-status.json`; the original was not resubmitted.

## Cost measurement and limits

Two fresh unprofiled source-snapshot component runs per variant, same source text and operation-shaped deletion:

| Variant | Seconds | Median |
| --- | --- | --- |
| Base | 0.7858625, 0.5882725 | 0.6870675 |
| Candidate | 0.01410365, 0.01515817 | 0.01463091 |

This measures `parameter_changes`, not parsing or a whole SDK/CLI operation. Profiled runs establish counts only. Forge's original 120-second operation was not replayed; no original consumer or end-to-end speedup is claimed. The separate 3,546-module relocation report (54960) remains follow-up work after this repair lands.

To replay the bounded controls, first restore the exact baseline producer:

```sh
git show 47460d75:nominal_refactor_advisor/codemod_call_binding.py > .verification/call-binding-cost/baseline_binding.py
PYTHONPATH="$PWD" python .verification/call-binding-cost/qualify.py baseline delete
PYTHONPATH="$PWD" python .verification/call-binding-cost/qualify.py candidate delete
PYTHONPATH="$PWD" python .verification/call-binding-cost/ownership_controls.py
PYTHONPATH="$PWD" python .verification/call-binding-cost/native_application.py
```

PR1112/bf97, P91, deferred annotations, actual generated-function birth/installation and P90 current dictionary contents are outside this repair.
