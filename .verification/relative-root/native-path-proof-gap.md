# Confirmed native ROOT proof gap (41167)

The constructor owner confirms no production pathlib result/effect contract exists. This packet distinguishes that from an ABI/signature projection or a source binding inventory.

## Independent original-source probe

Driver: `native_original_root_capture.py`. It rebuilds a normal snapshot from the retained six-file source fixture, uses `snapshot.parsed_module_for_source_path`, constructs `SourceModuleExecution.from_module(parsed)`, and calls its real `capture` API on original AST nodes. No fabricated call/receiver, copied flow, source execution via eval/exec/runpy, UNKNOWN operation replay, or product edit.

Receipt: `/home/ts/.cache/agent-scratch/sol-nra-namespace-proof/relative-root-capture-boundary.log`, exit0 for inspection, **not admission**.

Exact reader SHA256: `03437e225bd665590a0823f5c0a295cc4ef1ec5fd8d3173cedc8673ed20a880d`.

| Original read | Production result | Cause |
| --- | --- | --- |
| `__file__` in ROOT's initializer | OpenCapturedReference / unproved_execution_effects | unadmitted_native_import |
| ROOT's original BinOp builder | OpenCapturedReference / unproved_binding | no closed builder result |
| later ROOT Name inside `read_names` | OpenCapturedReference / unproved_execution_effects | Source activation remains unproved: entry requires its actual flow context |

Do not claim the last row proves an intrinsic failure in a correctly supplied function activation: the probe deliberately has a module activation, and the kernel correctly refuses to use it as the function's frame. That is exactly the frame-identity boundary the refactor must retain.

## Existing API and its limits

- `native_reference.py: NativeReferenceEnvironment.capture(node)` directly calls `kernel.read_source(self.source, node)` and is the correct original-node entry.
- `native_call.py:170`, `NativeCallAuthority`: declaration and signature evidence; `SignatureCallAuthorityABC` explicitly supplies neither body execution nor returned-object identity.
- `source_execution.py: SourceExecutionABC.admit/require_interval_effects`: checks original context ownership and each original operation's effect authority. No skipping the prior imports/calls/operators is allowed.
- `source_entry.py: ImportedSourceModuleEntryPremise.from_source`: a bounded native island of existing cached-library declarations. It does not currently admit ast/pathlib as arbitrary imports.
- `ImportedSourceModuleEntryPremise.from_standard_source_loader`: WIP now records exact primitive contents through `NativeScalarPremise`, retaining `NativeTypePremise` for nonprimitive metadata. The verified loader-content control closes original `__file__` contents under the explicit standard-loader convention; it does not close the original import operation, grant target identity or establish another activation. The table above records the earlier baseline, not the current loader-content result.
- `CapturedReferenceEffectsABC.call_result`, default: open/unproved execution effects, not a general evaluator.

## Required semantic declarations / preserved boundaries

1. **Loader filename content:** establish the source activation's file-location VALUE separately from its string type or an invented initial object identity. Respect standard/custom loader differences and source rebinding.
2. **Native library entry and operation behavior:** exact original pathlib constructor/resolve/property/index/path-division behavior, returned value and permitted filesystem effects. Closing an argument signature is insufficient. Original operator events must not be converted into fabricated call ASTs.
3. **Filesystem root relation:** provide the root/result relation used by `resolve()` and establish which location assumptions remain valid across the source transaction. A source-path suffix is not that relation.
4. **Actual read activation and namespace lifetime:** preserve the original function's global ROOT binding at its read, or keep it open. Module activation is not the function's callback activation; a unique module assignment alone cannot supply missing frame/effect/noninterference evidence.

The module-move integration must retain `(original parsed module, original literal node, original enclosing receiver)` rather than passing only detached text. Once a real path-root result is closed at that original read, relative resolution can compare its successor identity. Unknown imports, custom/shadowed Path, rebinding or missing activation/effect premises must stay open. Raw strings/manifests without a rooted-expression receipt keep the existing relative-root check.

## Current implementation boundary

`NativeBinaryValue` records the compiled selector/operand productions. `NativeBinaryOperands` records original source operands/order/activation prefix and requires any returned completion to belong to that same environment/operation. `SourceNativeExpressionABC._binary_native_value_resolution` now wires these into the existing native inventory/span checks and `SourceNativeOperandJoin`. It requires completed behavior before joining operands or returning a result; no pathlib semantic authority supplies that completion yet. The bounded compiler/source controls still exit0 (`binary-native-source-join.exit`): unsupported operations remain OPEN; complex literal capture remains closed. This is bridge wiring and negative-control evidence, not a successful native binary execution certificate.

Actual installed pathlib source (`native-domain/pathlib-native-implementations.log`) identifies these obligations:

- `Path.__new__`: platform-selected class and actual allocation; not merely the constructor signature.
- `PurePath.__init__`: argument path/string protocol and `_raw_paths` storage; accepted exact contents do not prove safe arbitrary `os.fspath` callbacks.
- `Path.resolve`: `self.with_segments(os.path.realpath(self, strict=strict))`; both method-slot dispatch and the filesystem resolution relation matter. String normalization alone cannot certify symlink resolution or transaction stability.
- `PurePath.__truediv__`: `self.with_segments(self, key)`, with TypeError returning NotImplemented; native binary dispatch must retain reflected-operation behavior when needed.
- `PurePath.parents`: `_PathParents(self)`; indexing still needs its actual sequence behavior/result and lifetime.

## Filesystem distinction witnessed with native Path

`native_resolve_filesystem_boundary.py` exercised only this driver's generated symlink and standard-library Path; no consumer source was imported or executed. It retained one unchanged loader filename, resolved it with its link targeting `first`, changed only that generated link to target `second`, then resolved the identical filename again. Both `resolve()` results and the corresponding `.parents[2] / 'src/comms_client'` roots differ. Full output and exit0: `native-domain/resolve-filesystem-boundary.log` / `.exit`; both target directories and `result.json` are retained under the output's named scratch directory.

This pair refutes deriving filesystem/root stability from immutable filename contents. It does not claim that every path-preservation proof must concretize the root: a symbolic relation could suffice, but that relation must be supplied and preserved rather than assumed from equal suffixes.

The existing source-path authorities do not supply that relation. `source_identity.py:100-103::resolved_source_path_text` executes `Path(path).expanduser().resolve().as_posix()` against the analyzer's current filesystem. `codemod_paths.py::ResolvedSourcePathResolution` uses it to match DSL/indexed paths; it is not an activation-indexed filesystem receipt. Source evidence: `native-domain/source-path-query.log` plus the full codemod_paths declaration read.

The current declared native behavior condition also does not fill this gap: `source_entry.py::DeclaredNativeOperationBehavior` constrains completion/effects for one nominal protocol, explicitly excludes returned-object evidence, and carries no filesystem resolution mapping or stability relation.

Constructor-callers46711 identifies its current local `SourceModuleExecution.completion -> SourceModuleCompletion` API (`source_execution.py:4449` onward on its own rebased7a49d060): `require_closed()`, original `NativeReturn` receipt, and `member(name)` returning a closed capture. It explicitly proves module-body completion only. No importer-result/module-object identity or cross-activation/lifetime API is ready. This local API is not integrated into this checkpoint and must not substitute for those missing facts.

Existing result authority audit after c957fd79: `CompletedSourceOperation` (captured_reference.py:1222-1244) supplies original-operation validation and closed-result validation; subclasses are call and subscription authorities. `NativeCallAuthority` (native_call.py:170-204) binds the real Python function signature; it is not a general native-class constructor law. `NativeObjectConstruction` (native_call.py:238-257) admits exact builtin object allocation/default hooks, not pathlib's platform selection or path normalization. `NativeSubscriptionAuthority` (native_subscription.py:72-160) retains original receiver/index order; its existing members are generic-alias and ClassVar, not path-parent sequence results. `NativeBinaryOperands` retains the original operands and same-operation completion but has no pathlib result provider. These mechanisms are reusable; none declares the missing path behavior. Receipt: `/home/ts/.cache/agent-scratch/sol-nra-namespace-proof/resume-1069/completion-mro.log` plus direct owner source reads.

The integration needs the canonical importer effect/returned-module law from constructor-callers and an explicit supported filesystem/root relation at the source activation. A source-owned unique ROOT assignment alone supplies neither. These are missing native-domain/proof-input capabilities, not existing providers recoverable by another scan or cache. Product provenance WIP exists; successful ROOT relocation is not claimed. The original bounded SDK relocation controls and #1053 controls are retained unchanged.
