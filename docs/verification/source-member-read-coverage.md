# Member-read coverage beside queried source

`nra query symbol NAME --source` now shows the existing stale-member detector's
receiver/family answer beside each ordinary indexed member read. The JSON key is
`member_read_coverage`. `--all-sources` also reports coverage for each displayed
override. Sources outside the index explicitly remain OPEN, as do unresolved
receivers and dynamic/unread families. A family declaration is not a runtime
lookup or complete union-arm proof. No detector criterion or union inference was
strengthened; the existing recorded/deferred receiver resolver is shared.

## Actual Toad consumer

The bad method was reconstructed in an owned copy from Toad base
`817cfd450803005afd59874fbbe93a2c48aaaf2e` and the owner's retained
`inline-message-run/1797093059473282657/app-uncommitted.patch` (SHA256
`94afed09872c055393042be47d46ba75b7aca3b91816cf64368150b7ee7c4a88`).
This qualifies that source body, not a recreation of every original audit input.
Its `qt/virtual_scroll.py` has SHA256
`8e49efd58e5bac6d3375a4f5a1ffdad98b1cc0c5cde2cdf30f011b0ace5312b1`.

The real 628-module query shows:

- `RowDocumentStore._surface_document_changed`, line296: `self.view.viewport`
  is UNDECLARED under the indexed `DetachedCanvas -> ViewportCanvas` receiver/MRO.
- The chained `update` remains OPEN. Distinct union arms are not invented when
  the existing index cannot resolve them.
- On the owner's corrected current consumer, `self.view.rows_repainted` reports
  FAMILY DECLARES through the same detector. That is not a whole-program proof.
- Parent/candidate ordinary query payloads are identical. Both source/class
  payloads remain identical after removing only the new coverage block; the
  complete old stale-member findings are identical.
- The real `ViewportCanvas.row_painted --all-sources` query reports zero reads
  in the indexed base and nine reads in the displayed `QtHistoryWindow` override.
  The zero-read base is indexed, not misreported as an external source.

The first `ViewportCanvas.rows_repainted` override selector was absent on both
parent and candidate; its exit1 is retained and is not counted as verification.

## Type and execution receipts

Three-file paired mypy against NRA parent
`ed38035a1beb5b0de6e1ea2328a37605c17e8885`: **2 -> 2 existing errors, introduced0**.
Both exits are1, not falsely reported as clean. Commands used the same runtime,
`--follow-imports=silent --ignore-missing-imports --no-incremental`, and selected
`query_index.py`, `query_verbs/stale_members.py`, and `query_verbs/structure.py`.

Raw receipts and the real-source query driver remain in the author's
`.verification/member-coverage-*` artifacts. Public CLI runs used `nra --from`
for the owned source; paired programmatic queries retain loaded module paths and
hashes. No unit suite, provider call, install, or replay was used. Native audit
status is reported separately; these receipts do not claim NEW0 or reaping.
