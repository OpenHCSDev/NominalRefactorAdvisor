# P91 live-slot handoff to sol-nra-constructor-callers

Consolidation direction: gemini-nra54249/54250. Stop this lane after pushing this owned branch and sending one targeted handoff. Do not create a new goal, PR, or heavy audit.

## Branch and existing draft
- Owned branch: work/sol-nra-qt-recovery--P91--nominalrefactoradvisor
- Owned checkout: /home/ts/wt/sol-nra-qt-recovery--P91--nominalrefactoradvisor
- Base:71b08018f9cfda4f8ce115993774cdad908b95fe.
- Existing draft1033 read via GitHub OPEN/DRAFT at c0d6fc9cba6431176b80f9c7379d92b7aefbb721, head branch work/sol-nra-qt-creation--98d98281c9d648ee98dc29af977b9e4a--nominalrefactoradvisor. No push to that original branch. Continue the same PR when integrating, not a duplicate.
- Original Qt checkout is preserved/read-only. No uncertain request or saved session was replayed.

## Exact code to take
Three product files,131 insertions/3 deletions relative to71b08018:
- native_class_mro.py and class_index.py retain the original complete32+/3- c0d diagnostic patch, including both Python-constructor and ClassCreationOrderProof requirements. There is still NO compiled Qt creation admission.
- native_compilation.py includes the exact39-line INITIAL-native getter from your8041082dffbd0afabb78a26a37a391087994527c, then the live-slot addition. Do not cherry-pick this entire file over your continuing generator work blindly; the shared delta is visible against8041082d.
- New NativeCreationBackend.type_constructor_slot(NativeClassMroDeclaration)->NativeTypeConstructorSlot: default raises; CPython reads PyType_GetSlot with a GIL-held PYFUNCTYPE. Py_tp_new ID is read from this interpreter's installed typeslots.h. Header metadata does NOT authenticate an external library's compiled semantics.
- _type_storage_owner factors your existing actual backend/GIL-build/GIL-mode/type checks for BOTH dictionary and slot reads; dictionary storage's identity, key checks and no-lookup contract are retained. Two error messages now say 'type storage' rather than 'type dictionary'.
- Snapshot retains backend, exact declaration and observed address. require_current re-reads and compares the live pointer only. It proves neither callback semantics nor historical availability, interval preservation, ABA absence, loaded-code behavior or private-state contents. No parallel backend registry or Qt name exemption.

## Actual qualification already completed
Runtime: /home/ts/.local/share/agent-comms/runtimes/core-3be2c697b-lock-637ec8fb0cbcaecc/bin/python, CPython3.14.8 GIL-enabled. PYTHONPATH selects owned source; no runtime activation/shared-worker change.

1. native_controls.py EXIT0 (native.log): actual dictionary identity remains stable; ordinary constructor slot capture/recheck works; invalid operand fails BEFORE C API entry. Actual Shiboken.ObjectType and actual PyQtWidgetMeta slots are read. Replacing the actual Shiboken __new__ changes its native slot; restoring the IDENTICAL Python descriptor leaves the native slot changed and the original snapshot still fails.
2. same_slot_different_hook.py EXIT0 (same-slot-different-hook.log): changing actual PyQtWidgetMeta.__new__ leaves the native trampoline address identical. require_current succeeds as a pointer check while the Python hook differs. This explicitly REFUTES using the snapshot as complete constructor/callback authority. Python descriptor restored in finally; mutations exist only in disposable child processes.
3. All three files, focused mypy134->134 and Ruff57->57; normalized-comparison.json has introduced0/removed0 for both. Both tools exit1 on existing diagnostics. These are NOT clean baselines or public NEW0.
4. Original qualify.py driver exited1 after collecting all logs: it normalized primary diagnostic line locations but missed embedded 'already defined on line N' locations in two unchanged no-redef messages. Retained logs were then compared without rerunning compilation, normalizing ONLY those source locations; paths/codes/all other text equal. Raw driver and failure remain retained. No diagnostic was filtered out.
5. git diff HEAD --check passed. No public self-diff/native full audit submitted by this continuation.

Complete frozen original consumer remains locally at .verification/formbridge-original-1eff7b5: all654 files including620 Python byte-equal to preserved original copy. frozen-copy-manifest.json records the comparison. The two-window/all18-descendant requirement was not narrowed or substituted.

For a fresh independently authorized primitive probe from this checkout:
PYTHONPATH="$PWD" /home/ts/.local/share/agent-comms/runtimes/core-3be2c697b-lock-637ec8fb0cbcaecc/bin/python .verification/slot-binding/native_controls.py
The probe mutates only its private process's actual Qt metaclass; never run it inside a shared worker.

## Next concrete step / unfinished authority
Use the reviewed live-slot reader as metadata in the determining native owner. Actual CURRENT external-library factory/subtype-callback semantics, initial private pending-enum state and its preservation through admitted prefix effects are STILL missing. A matching pointer/header/RECORD/disk hash is not that contract. Join both creation consumers only after those inputs are genuinely supplied. Keep callback, namespace, pending-enum and actual-slot negatives, complete two-window family and QPyTextObject both-placement refusal.

Do not re-run old audit806962e0/718d4aca (terminal exit0/NEW0 for27a2 only), uncertain53731,52287, an incomplete original invocation or failed saved session. There is no outstanding shared audit job from this lane to recover. Bounded local qualification jobs have terminal logs.
