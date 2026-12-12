# Operation status output repair (54638)

## What broke

Core's original tool records distinguish two calls:

- Audit call `call_7064b722dbea4d40b3ab0724f4de1014` started at 1797067303.79 and timed out after 60 seconds. It did not print an AdmittedRun repr.
- Status call `call_5922900133f04896ba438501f4824a92` ran `nra operation 7a0870e6c3134570b2afc11b5ea7d6b4`. Its one-line JSON was truncated to the last 50 KB, hiding the status behind embedded request source.

Recovered both original status outputs: each is 157894 bytes, state `AdmittedRun`, outcome `UNKNOWN`, and contains 151782 bytes of generated request source. These are historical pending observations, not newly executed pending probes. Their hashes and durable scratch copies are recorded in `OUTPUT54638-CONTROLS.json`. Both source fields exactly match the separately retained summaries.

## Owner and change

`operation_receipts.py:RunReceipt.summary` declares `request_source`; `AdmittedRun.summary` extends that common summary. `ReceiptJournal.summary` uses the original runtime/source to read the retained receipt. `operation_recovery.py:main` printed that entire summary as status.

The CLI now removes only `request_source` from the default presentation and explicitly includes the requested operation identity. `--show-request` exports the existing generated source field, without an added newline. The flag is forwarded when the observer switches to the original interpreter. Existing `--show-output`, observation, cancellation, capacity, admission and stored receipt formats are unchanged.

This is an output projection, not a receipt migration or a new execution/reproducibility system. Generated source is not a new guarantee of frozen original execution/dependency bytes. Nothing is backfilled into historical receipts.

## Real CLI controls

Base: `e5a8d828036507cfff10e6eedc130c32e68536fd`.
Product SHA-256: `67df357b0af8d68872c86bd67f89dc2099a0204d93c29f8dd20465937a973593`.
All five real CLI invocations exited 0 (`output54638-live-cli.log`):

1. Installed default status of original `7a0870e6…`: 160142 bytes now that it is complete.
2. Owned-checkout default status of that same original: **3605 bytes**.
3. Owned-checkout status of original `7d836252…`: **3603 bytes**.
4. Original `7a0870e6… --show-output`: exact retained stdout (1863 UTF-8 bytes) and stderr (123 bytes), original exit 0.
5. Original `7a0870e6… --show-request`: exact generated source field, 151782 bytes.

Both current originals are `ReapedRun / complete / execution_reaped=true`. Every other status value is identical; only the expected observer source directory changes between installed and checkout observers. The new operation identity equals the requested identity. No original was submitted, cancelled or replayed.

The recovered report says `Changed Python files: 3 | NEW: 0 | GONE: 0 | UNCHANGED: 10 | TOUCHED-EXISTING: 2`. This is the historical incremental report, **not** fresh/cold diagnostic soundness or native NEW0 acceptance for this change.

Raw controls are under `/home/ts/.cache/agent-scratch/sol-nra-diff-receipt/output54638/`; hashes and comparisons are in `OUTPUT54638-CONTROLS.json`. The shared summary declaration and state-independent CLI projection establish the pending-state behavior; live controls exercised completed originals without manufacturing another pending job.

## Focused checks

Fresh-process matched mypy, `--follow-imports=silent --ignore-missing-imports --no-incremental`, on the changed module: **1 → 1 identical error**, both exits 1. Existing error: `ExecutionStatus` constructor at line 101 lacks four arguments. No constructor/SDK repair attempted.

Ruff: **2 → 2 findings**, both exits 1, no new findings (existing import order and implicit subprocess check argument). Untouched lines were not reformatted. No unit suite, full detector scan or install was run.

## External symbol lookup

Actual query with ArrayPipe as `--root` finds `arraypipe.model_training.autograd.MicrobatchAutograd`, `src/arraypipe/model_training/autograd.py:106-167`. Adding personal-model as `--with` returns both consumer references, at `programmed_trainer.py:1711` and `:1745`.

`query_verbs/base.py` defines sibling lookup for the declarations the query names; `query.py:149` describes `--with` as counting consumer uses. `--with` does not widen declaration lookup. No query-policy change or missing-declaration claim is made.

## Boundaries

Source-qualified CLI repair only. No installed acceptance claim. Receipt37217 and native property-diagnostic evidence, plus the pre-existing progress-document modification, remain untouched.
