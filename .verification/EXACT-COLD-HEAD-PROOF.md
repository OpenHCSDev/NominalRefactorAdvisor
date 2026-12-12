# Fresh native diagnostics; cached baseline errors, no resident baseline graph

## Change

Two product files: `fork_point_types.py` and `type_checker_session.py`.

- `TypeErrors.of` memoizes only identical `(path, module, text)` source states. Every distinct state calls the native fresh builder, including second/subsequent states in `TypeErrors.in_child`.
- `TypeErrors.options` owns the former diagnostic builder's flags unchanged. Both the baseline key and fresh builds use it. Inference-session options are not substituted.
- Delete `FineGrainedTypeErrors`, its mutable error-target merge/fork protocol, its scan cache slot and the inference-to-diagnostic view bridge. Native receiver/class build/update behavior is otherwise retained; this is not inference-admission qualification.
- The baseline seed builds errors, replies, exits and is reaped before `ReadyWarmBuild` is published. Ready state retains only the exact key and error map. There is no baseline AST keeper or per-head socket update.
- A ready comparison rejects every mismatched key and calls the existing isolated cold-head path. Key ownership, whole-job reservations, borrowed-slot ownership and captured input transport remain with their existing owners.

## Why

The retained App counterexample proves native whole-module refresh changes writable-property representation on unchanged source, inventing five errors and missing three cold messages. Restoring old target errors and stripping constructor targets do not repair it. Original packet: diff-receipt `.verification/property-fork-53831/FINDINGS.md`.

The retained Core audit `0daaed7a7410438b922809191c781271` reports native1/rawNEW3 in unchanged `owned_turn.py`. Exact original-input cold builds have no introduced diagnostics and preserve the three ready inferred Vars. That original receipt remains native1/rawNEW3. No annotation workaround or receipt relabeling.

## Qualification

### Initial actual retained Core consumer: EXIT0

`.verification/exact_cold_head_application.py`, output `.verification/exact-cold-head-core-v1/result.json`; full scratch `exact-cold-head-core-v1.log` and exit0.

Actual original captured Core inputs and existing matched7a30 interpreter/mypy2.4.1; ordinary owned-source cwd import. Not an audit replay or installed acceptance.

- Baseline seed35.963s; child actually reaped before ready; ready process memory0 KiB.
- All five key-field mutations reject before a head build.
- Fresh head34.04s and cached baseline match the complete retained cold message multisets.
- Actual `NeverWarm.compared` two-state child matches both complete cold maps, including the second distinct state; introduced diagnostics remain empty.

This initial run precedes deletion of the now-unused diagnostic class/bridge. Final product qualification follows separately; its results are not assumed here.

### Final source qualification

- Focused explicit-file cold mypy, original matched7a30, `--follow-imports=skip --ignore-missing-imports --no-incremental`: parent0/candidate0 errors, both exit0, two source files. Not whole-repository NEW0.
- NRA whole-repository symbol/field tracing found every old diagnostic bridge caller; the retired `FineGrainedTypeErrors` declaration is absent after the cut.
- Final retained Core consumer EXIT0: baseline31.847s/head32.48s; full cached/uncached message multisets equal the retained cold controls; five key mutations reject; the seed child is reaped; second distinct state builds fresh; a separately constructed identical `TextState` returns the same cached actual error object. `.verification/exact-cold-head-core-v2/{result.json,consumer.log}`.
- Final retained App consumer EXIT0:9.743s; complete message multisets equal the retained cold control; all FOUR real introduced errors remain, including the three missed by native refresh; no false `workspace_sessions.py` property errors. `.verification/exact-cold-head-app-v2/{result.json,consumer.log}`. Historical original input qualification, not a current-App error claim.
- Actual owned-child lifecycle consumer EXIT0: cancellation closes/reaps its real baseline child; externally killed seed yields EOF, reaps its child, and propagates `FailedWarmBuild` without a cold fallback. `.verification/exact_cold_head_lifecycle.py` and `.verification/exact-cold-head-core-v2/lifecycle.log`. Neither control writes the original audit.
- Both consumers and the combined driver exit0. Product SHA256: `type_checker_session.py`=`d35f64f54d04bcdcb695f2d7b7d45f53ad7372145cd489f8c6ff9463f238bb03`; `fork_point_types.py`=`b090ce696ffca04de7fc2055c6517d539e1cacf204b261754b9d13a704e94672`. Diagnostic options key=`401812e4a2c37987438ab2cf6185c8a2`. These are source-cwd actual consumers, not installed/new-runtime acceptance or speedup measurements.

## Typed deletion and tool gap

NRA's typed `InsertBeforeTargetOperation` plus seven `DeleteTargetOperation`s applied successfully, exit0, through `run_codemod` on the owning module. Whole-repository callers were traced separately. This deliberately deletes the old API, not a claim that its behavior is preserved.

The first whole-root codemod attempt hit its120s bound before `simulation.apply`:2.39GB/98.9% CPU, traceback in `codemod_call_binding.py` comparing `signature_decorator_hazard` for unrelated callable pairs. No edits applied. Full log `exact-cold-head-retire-native-graph.log`; terminal124 retained. The scoped mechanical application is `exact-cold-head-retire-native-graph-v2.log`, exit0. No managed UNKNOWN operation was replayed.

## Boundaries

No class/inference admission widening, namespace birth claim, environment creation, live activation, live P83 closure, provider substitution or original-operation mutation. Namespace source/address integration supplies `_built` entries/filesystem separately and must consume `TypeErrors.options` at its join.
