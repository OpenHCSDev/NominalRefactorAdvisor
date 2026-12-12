# P90: observation and captured-record owners

This follows `p90-audit-owner-followup.md`. Original 08e1's NEW108 remains
visible. Source-level repairs below do not retroactively change that report or
establish a changed-head native verdict.

## Observation sequence

`NamespaceContentsABC.member` owns admission before optional-member lookup.
Initial records and current inventories supply only their lookup operation.
The normalized root-class view still rejects its key **before** admitting the
observation, then delegates through the same admission sequence. Native copied
namespaces retain their existing higher-priority namespace implementation and
native lookup; their copy protocol is not rewritten.

`AdmittedNamespaceContentsABC` owns admission before deriving names for the
three admitted view implementations. The inventory's public `names` remains a
cached property under exactly the same cache key; initial and normalized-root
views remain uncached public properties. Consequently an inventory admits its
first observation once, while those other views admit each observation. Native
copy-call key caching is unchanged. Real source controls assert inventory cache
identity and absence of a public `names` cache in the root view, in addition to
existing key/value, retained-alias and rejected-release behavior.

## Captured record capability

Three entry creators supplied the same captured-value record lookup. They now
compose `CapturedRecordedNamespace`, which specializes `RecordedNamespace` to
`Mapping[NativeDictionaryKey, CapturedReferenceResolution]` and owns `_member`.
The module, prepared class body and source function retain their original
record creation, admission, frames, initial-key cache and availability proofs.
No dictionary is fabricated and no native function is recast as source-created.

The raw `NativeNamespace` remains separate: its recorded values are native
objects and its existing conversion is unchanged. The covariant class-result
contract is likewise a different responsibility, not copied into this record
capability. Constructor-callers57122 and Forge57125 confirmed no overlapping
entry-record edits before this change; native locals may reuse this owner later
without acquiring any activation or installation claim here.

The focused roster is expanded from twelve to thirteen files by adding
`source_entry.py`; both sides of the paired comparison include it, and the
owned-import preflight authenticates all five product files. No old file or
case is removed. All nine actual controls pass. The expanded paired mypy
comparison is 188→159/introduced0; all thirteen Ruff inventories are unchanged
(including source_entry.py's two existing diagnostics). These totals differ
from the earlier twelve-file 186→157 because the roster grew, not because the
old baseline was silently replaced. Actual output is retained in
`.verification/p90-audit-repair/captured-record-qualification.log`.

## Reviewed contract and remaining work

Forge57068 reviewed the actual property, typed callers and five negative-shadow
errors, and dispositioned retention of the narrowed `SourceCreatedClassCapture`
answer. Body-only deletion loses required typed answers. This rejects that
specific deletion prescription, not every possible future generic factoring;
its finding stays visible and is not renamed a false mypy result.

Three original product leads remain: native enum interpretation, the original
argument/frame identity join, and the lifetime transport identity join. Those
guards are unchanged. Their proofs must not be weakened to shorten conditions.
A distinct changed-source full native audit and independent delivery review
are still required. CURRENT migration, private rename equivalence and generated
runtime/installation acceptance remain outside this proof.
