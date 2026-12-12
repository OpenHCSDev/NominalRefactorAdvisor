# Missing NRA manifest before submission (56008 / 56279)

## Owner repair

`HeavyRunClient.outcome` now reads the existing `RuntimeRef.running().manifest` before coordinator admission, `ReceiptJournal.default()/prepare`, client construction, connection or execution submission. Native workload keys already require this same manifest later; the change moves that required input ahead of creating an operation receipt.

The existing `RuntimeRef.manifest` owner adds the supported remedy to the original missing-file exception: the published `nra` launcher, or `nra --from CHECKOUT ...` for checkout code. The original `FileNotFoundError` itself is re-raised, retaining its actual filename, errno and traceback; the explanation is an exception note, not another exception wrapper. No copied filename, prefix shim, new environment variable, fallback, wrapper or second metadata parser is added. Other malformed-manifest errors still fail through the existing strict reader.

The terminal/cancel/reaping branch of `HeavyRunClient.outcome` is unchanged. This repair cannot settle any already accepted operation.

## Actual controls

Programs and raw output are retained under `.verification/runtime-entry-56008/`.

1. Run the actual heavy CLI entry (`nra_cli.process_main`) with the real Core interpreter and owned source on `PYTHONPATH`. The probe first requires that the actual interpreter's NRA manifest is absent, so it cannot submit accidentally from a different environment. The final run prints the real Core prefix and required manifest path, then raises at the early manifest read with the launcher/`--from` remedy. Exit 1 is expected. There is no `nra: operation` line. The final note-based control also verifies the real exception retains ENOENT and the exact missing manifest filename. The complete source path proves `ReceiptJournal.default/prepare`, connection and submission are not reached on that failure. No synthetic `sys.prefix` or mocked request/receipt is used.
2. Under that same Core interpreter, the real source query for `RuntimeRef` still exits 0. Lightweight source queries do not pass through the heavy-entry requirement.
3. Under the actual published NRA interpreter, the existing manifest read succeeds, exit 0, returning revision `52a23d8f0efeb931100672aabe22c32bb2f9910a` in the observed runtime. This is a real manifest-reader control, not a new end-to-end heavy worker or installation claim.
4. Focused mypy checks the two changed files: **4 baseline errors -> the same 4 candidate errors**, with messages equal after source-line normalization. Both exit 1. Ruff retains the same three occurrences (I001 twice, B018 once). No new suppression is added.
5. `git diff --check` passes.

`qualification.json` records the observed exits, unchanged diagnostics, absent operation line and present launcher remedy. An initial local formulation used a separate manifest-forwarding method; that uncommitted wrapper was removed so the existing getter remains the single authority. Its earlier raw output is retained separately from the final control.

## Preserved original outcomes

No original source-only scan is replayed, cancelled or relabeled by these controls. Original `51f3a83f` and `6b58b461` remain their existing operations. In particular, the reported FAILED/unreaped `6b58b461` source-release obligation remains with the terminal/reaping owner; early rejection of a different new invocation does not release it. No native NEW0, cold diagnostic equivalence, dependency-source publication or installed-host claim is made.
