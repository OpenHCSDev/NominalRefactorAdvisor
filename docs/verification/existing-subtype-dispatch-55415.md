# Existing subtype dispatches before another method (55415 item 2)

## Change

Constant-answer synthesis now shows the scanned family's existing override declarations, signatures and source locations in its owner-choice diagnostic and executable proposal reason. The inventory uses the existing resolved `ConstantAnswerFamily` and `ResolvedClassTarget` source authority. It excludes the constant answer being removed and shows method names declared by more than one family member. It is explicitly source evidence, not an equivalence proof or native lookup-winner proof. An empty inventory adds no new rejection.

The shared query signature formatter is reused instead of copying it into the recipe. It now retains PEP 695 method type parameters, so the actual Core declaration is rendered as `def stopped_seen[Status](self, stopped: ProcessFence[Status]) -> Status` rather than dropping its binder.

No ProcessState/ProcessFence name exception, semantic replacement heuristic, guessed annotation, compatibility wrapper or new gate is introduced. The existing transformation and its proof obligations are unchanged. The proposed method's annotation inference is not repaired or claimed here; this change makes the existing typed alternative visible before choosing another method.

## Evidence

All source-only invocations set `PYTHONPATH` to the owned checkout and use a declared NRA runtime interpreter. Raw outputs and programs live in `.verification/existing-dispatch/`.

- Actual constant-answer detector and synthesizer return one executable recipe. Its reason includes the existing typed `State/Empty/Bound.stopped_seen` declarations and their locations.
- Applying that recipe's native operations succeeds; the resulting real Python application prints `7 -7 7 -7`, preserving both selected branch results and existing callback results. `native-reporting-final.log`, exit 0.
- A real embedded branch still requests `OWNER_PICK`; the same diagnostic now includes those existing typed declarations. No decision or semantic equivalence is invented.
- The shared formatter renders all three actual `stopped_seen[Status]` declarations from read-only Core revision `165fdbdac` with the generic binder intact.
- A distinct family with no other override remains executable and native-applicable; its resulting application is checked separately in `empty-family.log`.
- Focused mypy checks the two affected files: 9 baseline errors and the same 9 candidate errors, both exit 1. Messages match after source-location normalization, including embedded 'defined on line' addresses. This is not a native NEW0 claim.
- Ruff has the same eight code occurrences before/after: I001 twice, F401, SIM102, SIM114, RUF009, F821 and PERF102 once each. Existing warnings are retained; no blanket suppression is added.
- `git diff --check` passes.

## Original feedback and boundaries

The reported Core `owner_lifecycle.py:452` branch used `ProcessState.allows_owner_start`. Exact retained source shows `ProcessState.stopped_seen` already abstracts the `ProcessFence.unbound/fenced` choice. Those declarations are alternatives for the author to inspect, not proof that arbitrary consumer captures can be mapped to a callback object without additional work.

No original audit or original codemod is replayed. The first new self-audit attempt stopped before submission because runtime `1611ca1e88d74ea49f3c703e0422a702` was draining; that failure is retained. A genuinely new audit through published `nra --from` is operation `5a0ac56f275b47d39652cbdd02f42c4c`; its result is tracked separately and is not claimed here while pending.

The first application probe passed a `RefactorRecipe` wrapper to `run_codemod` instead of its operations; that probe failed before application and is retained. The corrected real application uses the supported operations API.

Generated dataclass initialization/installation (PR1112), native descriptor dispatch and exact callback equivalence remain separate obligations.
