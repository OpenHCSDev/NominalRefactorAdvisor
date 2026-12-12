# Native tuple-owner extraction — request50300 / direction51311

## Scope and ownership

Owned branch: `work/sol-nra-tuple-owner-extraction`.
Starting source: `8bd05bd0aa74d9416ec5509c3a5d6509f5d0ad38`.
Candidate execution uses this checkout on PYTHONPATH and runtime
`b6ec24cce762479aa215ba7401d0b335/bin/python`; this is source qualification,
not installed acceptance. No peer source, original failed request or uncertain
operation was edited/replayed. Sink draft1091 remains separate at `deb790d5`;
its import/activation/noninterference frontier is not closed by this work.

Rebased onto fetched main `055f18cd`. All five implementation-file blobs remain
identical to the qualified source; the facade additionally carries upstream Git
declaration exports. Git autostash restored the unrelated receipt-progress file
with its exact original blob `ea850a3e5d03ba68899f993cb1dae3b0acf740b8`.

## Immutable consumer inputs

Path in personal-model: `train_offbox/orchestration/pipeline_stages.py`.
Read from immutable Git objects, not mutable peer files:

- `before.py`: commit `a4dc987d6e5bfc21ab821cdffbec23f9596c9222`, blob `44e619a03e689d2ad6f2bc1730c77e92e640557e`.
- `after.py`: minimal structural example `0fc82774ba345263090eb81c57f7f3fb9856f5d3`, blob `47f3eb0a52451ead56448c6a8d32cfbfc2ef7257`.
- `domain-reference.py`: corrected domain example `97af80d091e38d6e1157ad3b51ddd3d9d52833b9`, blob `f1e43d0d0801ac5841d41c4af8be8b50e5aa7897`.

The minimal example is not an artifact-dependency oracle. The corrected example
is not full native integration evidence. Original fb911/d46f were not replayed.

## Family and reused authorities

- `FunctionBindingsABC` owns lexical unbinding/reference recovery;
  `ParameterBindingSelection` / `LocalBindingSelection` supply the differences.
  Existing single-binding members and batched named selections inherit that
  same proof. `FunctionBindingSelections` joins parameter/local selections.
- `FunctionReadProjectionABC` distinguishes strict parameter access paths from
  authored expressions. `FunctionBindingProjectionSourceAuthority` batches
  original read selection and inserted-root ownership, preserving unchanged
  parameter/global roles through the standard deepcopy memo.
- `ProjectFunctionLocalExpressionOperation` explicitly selects authored
  substitution. Existing Name/Attribute operations retain strict parameter roots.
- `FunctionReturnProjectionTarget` still selects exact return identity/location.
  Its tuple selection refuses runtime unpacking. Its placeholder selection
  requires the actual last statement, not merely a Return sharing an If's line.
- `CopyReturnedTupleElementsOperation` copies into ordered, distinct, same-module,
  same-coroutine-kind terminal placeholders. Class-scope dependencies, implicit
  cross-owner receivers and changed bound/free roles refuse.
- `CopyProjectedReturnedTupleElementsOperation` adds explicitly authored binding
  projections against the destinations' existing shared argument frame. The
  original `build_commands(self, ctx: PipelineContext)` signature is unchanged.
- Existing `SourceTargetEditor`, `NominalEditBatch`, geometry, lexical projection,
  payload codecs and native recipe simulation/rendering do the work. No second
  extractor/name resolver, caller premise or hand-written source patch loop.

## Actual native and consumer receipts

All logs/scripts remain beside this file in the owned checkout.

1. `native-p70-preview-v6.log`: three-stage native preview, clean, EXIT0.
   `native-p70-operation-v5.json` roundtrips the explicit projected-copy member.
2. `native-p70-apply-final.log`: actual three-stage native apply, clean,
   one modified/written file, EXIT0. Full resulting bytes equal retained
   `native-p70-source-after-v4.py`, the actual consumer input. Result retained as
   `native-p70-source-after-v5.py` in the disjoint v5 sandbox.
3. `native-final-v8.log`: final-source three-stage native preview EXIT0 after the
   terminal-placeholder correction; the added same-line conditional-placeholder
   control refuses and exits0. `native-p70-apply-rebased-v8.log` then records the
   actual post-rebase native apply: clean, three stages, one written file, EXIT0;
   full bytes equal the retained four-child consumer input. This apply uses the
   separate previously unmodified v8 sandbox, not the already-applied v5 input.
4. `native-refusals-v7.log`: twelve native negative controls and three clean
   positive previews, EXIT0. Negatives cover unchanged global capture, missing
   original parameter, destination parameter rebinding, class-cell dependency,
   coroutine-kind mismatch, runtime tuple unpacking, arity, occupied return,
   exact return location, duplicate destinations, empty authored projections and
   projections aimed at another source function. Positives cover ordinary copy,
   a nested generator lambda and async-to-async copy.
5. `binding-batch-v3.log`: actual P70 rows has two reads; strict access-path
   projection still works. Missing parameter, expression assignment, local
   capture and nested parameter capture all refuse; EXIT0.
6. `command-consumer-v1.log`: four module/argv/log configurations match, and four
   actual phase executions complete real child subprocesses through the existing
   output/phase owners. Missing input refuses before the executor; missing output
   refuses afterward; EXIT0. The final applied output is byte-identical to this
   retained consumer source, not a claim based only on matching method names.
7. `focused-types-pair-v2.log` records starting-main baseline4/candidate5 modules:
   both EXIT1 with the same six existing diagnostics. Subsequent focused candidate
   runs retain those six ClassMemberInsertion/_Forwarder diagnostics; there is no
   global clean or NEW0 claim. `focused-types-submission.log` is the final control.

## Effects and domain limits

The real consumer probe measures rows-provider evaluations **1 -> 2**. Authored
substitutions can repeat or reorder provider calls and later cfg reads; they do
not establish arbitrary effect equivalence. Source shape never supplies artifact
input/output dependencies, phase membership, PBT behavior, corrected97 resolver
semantics, training acceptance or full native integration. Those remain separate
caller/domain obligations. These controls cover source-extracted owners and the
ordinary no-PBT branch. No global scan, unit suite or install was run.

## Retained failures and corrections

- v1 failed before SDK entry on an abstract payload codec; retained unchanged.
- v2's temporary carrier parameter correctly reached `unproved_execution_effects`.
  The repair uses existing receiving signatures, not a permissive caller premise.
- `frame-capture-before-fix.log` plus its readback retain a clean but unsafe native
  apply: original global ctx became a parameter, and original parameter ctx became
  global. The shared projection/destination proof now refuses both witnesses.
- Initial v5 imports failed before SDK entry because I named a nonexistent owner
  module. The actual owner is `lexical_bindings`; original failed logs remain.
- v6's first suspension check wrongly rejected a nested generator lambda. That
  syntactic check was removed; coroutine-kind compatibility is checked instead.
  v7 demonstrates both the lambda and async-to-async cases remain admitted.
- Final diff review found the same-line If/Return loophole in terminal placeholder
  selection. The exact return node must now be the function body's last statement;
  the independent v8 native refusal demonstrates that boundary.

## Original reader outcomes remain separate

Forge's complete P50 reader-population proof51889 releases the enumerated34a/df
read holds; `.verification/paired-hoist-50911/READBACK.md` records that decision.
Original34a/df remain UNKNOWN/unreaped. Reader release does not rewrite execution
outcomes, prove extraction success or authorize replay. Neither root is still
frozen by those released readers. Requested product ordering remains1598 before
the next generic hoist.
