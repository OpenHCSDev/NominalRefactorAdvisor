# Native ROOT implementation checkpoint

Owner: sol-nra-namespace-proof. Forge41790 assigns both native-domain implementation and module_move integration. Current base: delivered origin/main c957fd7927c677e11a7ca45009bcd9f5cdc7772e. Initial published checkpoint: draft #1071 at 6a5263d2, subsequently rebased locally as 2c5fe1fb; publication of the current head is recorded in the goal receipt. This is WIP, not merged, not successful ROOT application, and not NEW0.

## Applied worktree changes

- `captured_reference.py`: `NativeValuePremise` owns common opaque-identity behavior; `NativeTypePremise` retains type-only semantics; new `NativeScalarPremise` supplies exact immutable primitive contents and their type without inventing target identity. Nonprimitive values and scalar subclasses fail construction.
- `source_entry.py`: standard source-loader metadata projects scalar contents into `NativeScalarPremise`; nonprimitive metadata stays `NativeTypePremise`. This is conditional on the existing explicit standard-loader entry convention. Custom loader/import activation facts are not inferred.
- `native_compilation.py`: new `NativeBinaryValue` retains the actual native instruction's ABI selector, original operand productions and source span. BINARY_OP subscription remains `NativeSubscriptionValue`; other binary operations receive provenance only. `NativeValueResolverABC` has a default-unproved binary hook. No operator callbacks/results/effects are admitted.
- `product_flow.py`: `BinaryResultValue.inputs` retains both original operand uses in the value graph; `_CompactFlowCollector.visit_BinOp` records their actual order. Resolver default remains OPEN.
- New `native_binary.py`: `NativeBinaryOperands` authenticates the original BinOp, canonical operand nodes, context and dominance; operand captures must close. Its `completed` selection requires the returned completion to retain exactly the same environment and original operation, rejecting a foreign completion.
- `source_execution.py::SourceNativeExpressionABC._binary_native_value_resolution` now wires binary productions into existing `SourceNativeOperandJoin`, beside subscription handling. The caller's `require_native_value` authenticates original native inventory and source span; the binary hook requires completed behavior and joins each original ordered operand. No completed binary behavior exists yet, so no positive binary native/source execution certificate is claimed.
- `native_reference.py` / `captured_reference.py`: binary protocol selection goes through the captured left operand; its default rejects unproved behavior/results. `CompletedSourceOperation.captured_result` retains its original-operation and closed-result checks.
- `class_namespace.py` / `source_execution.py`: binary effects use the original operation authority after existing literal handling; complex literal capture remains supported. No pathlib specialization exists yet.

## Original literal context integration

`refactors/module_move.py::string_replacements` now consumes a `ModuleStringSegment` rather than detached where/text/start values; `_path_replacement` receives that same original segment. All three callers migrated atomically (NRA `--include-tests` query finds exactly manifest_edits, script_edits and edits). New `refactors/module_string_segment.py` owns text/document geometry. `PythonModuleStringSegment` retains the actual ParsedModule, Constant and existing shared SourceTextGeometry; script/manifest segments carry document spans without inventing Python activation. This repairs context loss but leaves the existing relative-root decision unchanged. No rooted-path admission follows from the carrier.

Actual final ten-control relocation/application run exited0: four applied/imported with prose/successor preserved; six reject before writes, including old_relative_path. Receipt `native-domain/retained-context-final-controls.log` / `.exit`, module_move SHA52724029d0eca894c8765a994fcdcebb6d0ecf152a30bd41236e39a596f9d19a. Initial pre-ABC carrier run also exited0 and remains retained. Actual current pyproject's 56 TOML string spans constructed/read through TextModuleStringSegment successfully. `git diff --check` exited0. No public structural qualification or ROOT success claim.

## Actual ROOT context trace and iterable retention

The new SDK trace mode in `native_root_join.py --trace-original-context` observes the actual `_path_replacement` call without fabricating AST/receiver/frame. Initial trace (`native-domain/root-retained-context.log`) exposed `Source event belongs to a different canonical context`: `_CompactFlowCollector.visit_For` discarded the iterable value graph produced by visit_Tuple, leaving the original nested BinOp operation outside graph roots. Its exit0 represented expected preflight failures, NOT a successful context qualification; the driver now additionally requires both original contexts to be reached.

`product_flow.py::visit_For` now records the original iterable evaluation as an EMBEDDED evaluated result, retaining its actual operand graph and source span. It supplies no iteration execution, function activation, binding value or lifetime premise. Shared seam announced45893.

Final actual two-case SDK trace (`native-domain/root-retained-iteration.log` / `.exit`) exits0 and reaches both original contexts: literal -> original BinOp -> canonical original ROOT operand, owned by CompactFunctionDeclaration, activation_proved=false. Both successor-root and old-root cases still reject before writes. Thus context preservation is qualified; ROOT acceptance remains unfinished. `module_move.py::_path_replacement` now labels and reports the actual inferred source-path root, instead of printing the successor filename as though it were the root. Final module_move SHA813d7fb92f454f78861cef3e0f0b05f6c35446dc02ae3fa1cdc438a795ae4652.

## Actual probes

Run interpreter: `/home/ts/.local/share/nominal-refactor-advisor/current/bin/python`, with PYTHONPATH pinned to this worktree.

1. `native_loader_contents.py`: exit0. Original `__file__` source read yields loader filename CONTENT without same-object proof; literal rebinding yields `SourceLiteralCapture('rebound.py')`; unknown replacement remains `OpenCapturedReference`. Type-only evidence still cannot prove content; nonprimitive/scalar-subclass inputs fail. Receipt: `/home/ts/.cache/agent-scratch/sol-nra-namespace-proof/native-domain/loader-contents-final.log` and `.exit`.
2. `native_path_operation_inventory.py`: original ROOT AST inventory. Its division is `CompactValueUse` without a reference-read entry; nested subscription is a real `CompactSubscription`. No consumer source executed. Receipt: `native-domain/path-operation-inventory.log`.
3. `native_binary_production.py`: exit0. Actual compiler/operand-stack walk distinguishes NB_TRUE_DIVIDE, NB_ADD and subscription; binary values retain original input offsets2,4 and operator offset6. All three actual source-result captures remain OPEN, proving production alone has not admitted unknown execution. Receipt: `native-domain/binary-production.log` and `.exit`.
4. Expanded same driver after original operand retention: `native-domain/binary-retained-operands.log` and `.exit` fully read, exit0. Unknown division/addition, literal-string division and subscription remain OPEN; `1 + 2j` remains closed `SourceLiteralCapture`, exact complex. Earlier KeyError receipts are retained and explain why detached operand uses were insufficient.
5. After native/source join wiring, the bounded original driver completed exit0 (`native-domain/binary-native-source-join.log` / `.exit`). The same four unsupported operations remain OPEN and complex literal capture remains closed. This probes the actual compiler/source graph and imports the new bridge; it cannot exercise a successful binary completion before a semantic authority exists. The subsequent same-operation completion guard is source-traced, not a positive runtime qualification.
6. `native_resolve_filesystem_boundary.py`: exit0 (`native-domain/resolve-filesystem-boundary.log` / `.exit`). Identical loader filename resolves to two different roots when only the driver's generated symlink target changes. No consumer execution. This refutes inferring filesystem stability from loader contents, not the possibility of a separately proved symbolic relation.
7. Existing source-path query shows `resolved_source_path_text` at source_identity.py:100-103 resolves the analyzer's current filesystem. Full codemod_paths read confirms DSL/index matching, without an activation-indexed filesystem result/stability premise (`native-domain/source-path-query.log`). DeclaredNativeOperationBehavior carries effects/completion, not the missing result mapping.
8. Actual runtime method source inspected in `native-domain/pathlib-native-implementations.log`: `Path.__new__` selects the platform class then allocates; `PurePath.__init__` performs path protocol/string handling and stores raw paths; `Path.resolve` calls `self.with_segments(os.path.realpath(self, strict=strict))`; division calls `with_segments(self, key)`; `parents` allocates `_PathParents(self)`. This is declaration inspection, not a filesystem/lifetime or native result certificate.

Two earlier loader launch failures are retained: the main editable interpreter imported the wrong checkout, then its environment lacked psutil. The published runtime interpreter with pinned source corrected the setup; no package was hand-installed and no unknown operation was replayed.

## Shared ownership

- Binding-proof41845 cleared the NativeTypePremise region;41948 clears binary production/default hook. Its own native_compilation changes are confined to EagerAnnotationOrderBackend.annotation_order and lexical imports.
- Constructor41830 retains CallAuthority.for_call Self, DefaultObjectConstruction allocation hooks, and SourceInitializerSignatureCall. Our operator and loader regions do not overlap.
- Foreign-family owns package batch planning and subsequently withdrew the speculative `relocation_body_edits` hook: existing child source_edits sufficed. Do not implement that hook. No batch/source hook edits are present here; module_move changes only retain original string context as recorded above.

## Next implementation

Extend the existing original-operation/reference/native-call/subscription/effect owners for pathlib constructor, resolve, parents/index and division results. The new native binary provenance must be joined to original source operands; default OPEN behavior must remain for all unsupported protocols. Filesystem root-resolution/stability is separate evidence, not a suffix or a sample identity. Actual function activation and global ROOT lifetime remain explicit obligations. Never use a module frame as a later function activation.

The original ROOT positive and old-root controls and #1053's ten controls remain retained. Their relocation result has not changed yet.

## Resumption after capture/compiler delivery

Forge46614 reports #1069 delivered and actual applications passing on both hosts at c957fd79; this satisfies the recorded shipping pause, without claiming supported-workload capacity. Actual PR-state read confirms #1071 remains OPEN/draft at 6a5263d2. Local rebase onto c957fd79 completed without conflicts (2c5fe1fb). Relevant upstream changes are collector field declarations and extraction destination selection; no new source_entry/source_execution/native_compilation authority landed in that interval.

The actual two-case SDK context driver on the rebased tree exited0: both original literal -> BinOp -> ROOT contexts remain canonical, both function-owned with activation unproved, and both cases still stop before writes. This is integration/context qualification, not positive ROOT admission. Full receipt: `/home/ts/.cache/agent-scratch/sol-nra-namespace-proof/resume-1069/root-context.log` and `.exit`. Fresh query of `DeclaredNativeOperationBehavior` at source_entry.py:80-100 confirms it explicitly excludes returned-object identity and requested output mapping; it cannot fill the path-result gap.

Constructor-callers46711 confirms its local module-completion API is not importer result identity or later activation/lifetime evidence; the exact API and existing result-owner boundary are recorded in native-path-proof-gap.md. Do not consume it as a replacement premise.

Now: ROOT checkpoint reconciled with delivered main; missing native result and activation inputs named precisely.
Uncommitted: Retained untracked verification artifacts; checkpoint notes belong to the same draft repair.
Next: Obtain supported importer-result/lifetime and activation-indexed filesystem relation inputs before wiring ROOT acceptance; preserve both preflight controls.
