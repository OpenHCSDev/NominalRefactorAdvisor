# SDK producer binding — 55069

## Change

`nominal_refactor_advisor/sdk.py`, `SdkScriptRequest.invoke`: resolve the existing captured package through `ReceiptJournal.source(operation)`. Launch its `sdk_worker.py` and put its package parent first in the isolated child's existing search-path arguments. Saved SDK environment paths, script path, admission, environment, timeout, request encoding and consumer activation stay unchanged. No import shim, alias, environment-variable override or new source store.

Qualified product SHA256: `4c9d666be993aea0c61869170e28c69a0f242ce4c58e7f627523ba029fe256a3`.

## Direct controls

Run `.verification/sdk55069-run-direct.py` once (already run; do not replay its operations). It used the actual published interpreter `/home/ts/.local/share/nominal-refactor-advisor/runtimes/1611ca1e88d74ea49f3c703e0422a702/bin/python` and distinct owned fixture copies, without FIFO/pipe ordering. Each request captured producer and consumer inputs before the driver replaced only that fixture's live `sdk.py` and `sdk_worker.py` with raising sentinels. The original checkout and captured archives were not rewritten.

- Baseline `6297d1193f3a47139719e705acb80443`: real `RunsHere` admission, `LocalCompletedRun`, native exit 1. Traceback names the mutable fixture worker and `LIVE_PRODUCER_CHANGED_AFTER_CAPTURE`.
- Candidate `06bc236eea0f46c7870605fe1d2b452a`: real `RunsHere` admission, `LocalCompletedRun`, native exit 0, empty stderr. Worker entry and imported package both equal the captured archive `operations/sources/4c96b990dc92d0ae/nominal_refactor_advisor`. All 148 actually loaded NRA module files hash-match their captured manifest; the archive's 680 non-bytecode files were checked before launch. The actual source parser reads one captured consumer module with `value: int = 7\n`.

Evidence: `.verification/sdk55069-direct.log`, `sdk55069-controls/{baseline-direct,candidate-direct}/{capture.json,expected-producer.json,terminal.json,driver.log}`, `sdk55069-direct.py`, `sdk55069-child.py`, `sdk55069-run-direct.py`.

These are bounded local execution results, not remote reaping or a structural NEW0 audit. They establish the loaded NRA bytes on this actual path; dependency metadata is not a frozen dependency-byte guarantee.

## Focused checks

Matched fresh-process mypy of `sdk.py` with imported modules followed silently, no incremental cache: baseline 0 diagnostics/exit 0; candidate 0 diagnostics/exit 0. `.verification/sdk55069-typing/{base.log,head.log,comparison.json}`.

Ruff: baseline and candidate retain the same I001, PLW1510, S102 findings (3 -> 3; none introduced). No unrelated formatting or exec-policy edits. `git diff --check` passed; complete two-line replacement/four-line addition diff read.

## Preserved failures and original recovery

OriginalCURRENT13473 remains failed provenance, never replayed. Initial fixture copies failed before admission on documentation symlinks. Fresh v2 operations `1c3c3447277e40d6aebe20a8609b3ecb` and `713b40135d254747adc469caa7d90b3e` captured but explicitly were NOT submitted: their 5b177 interpreter had retired to 3a521. Those logs and inputs remain intact; the direct controls above have new identities.

Read-only original recovery `fd21424744d5401a88b52fdb0adfe7fa`, execution `58d4d21d-d2ec-42b8-94a8-5db85f1cb76a`: complete, ReapedRun, execution_reaped=true, native exit 0, NEW0/GONE0/UNCHANGED10. Evidence `.verification/recovery55672-fd214247.json`; no invoke or replay. Detectors independently recovered it too and merged their separate repair.
