# P90: original audit and bounded owner follow-up

## Actual audit, not NEW0

Original operation `08e1dcf16ac74ac4bb02c7d75e4e11bc`, execution
`9d248932-b9a2-4485-a4a3-5e3b7edd50ca`, is independently
complete/ReapedRun/reapedtrue/native0. Its report is NEW108/GONE3,
UNCHANGED171/TOUCHED-EXISTING15. Nine NEW findings concern product source;
99 concern verification scripts, fixtures and historical source archives.
Neither group is excluded or silently accepted.

Four type-error findings represent seven introduced mypy diagnostics. Forge's
review `56866-87823f9ae260` independently compiled/executed the exact retained
and released class fixtures. Six diagnostics at three rebinding sites are
expected input-language diagnostics: valid Python class-name rebinding is
outside mypy's narrower declaration language. They are not false mypy results
or product errors. Keep the exact fixtures and all six diagnostics visible.
The seventh diagnostic was real driver tuple inference; the job schema now
honestly permits either text stdin or no stdin. No casts, ignores, checker
weakening or rewritten-away rebinding cases were used.

## Two owner repairs

- Native normalization consumes the existing `implicit_instance_members`
  declaration instead of duplicating its roster. Sorting retains the previous
  insertion order for the two declared native descriptor names.
- Raw class-argument identity is dispatched to the compared capture family.
  The default leaves identity unproved without admission. A source-created
  class admits the original left capture, then the right capture, then compares
  creator identity, preserving the previous order and its native-production
  obligations. This does not assert decorated identity or current retention.

All nine focused controls pass after these repairs, including new real identity
checks for same creation, another actual source creation, a captured native
class and an unresolved capture. Paired twelve-file mypy remains
186→157/introduced0; all twelve Ruff inventories remain unchanged. The updated
driver itself passes mypy. These results are recorded in the latest
`owner-qualification.log`, not inferred from the older audit.

## Qualification authority and retained failure

The first local follow-up launch omitted the owned-root import path. The
import-cycle control failed on installed code's overwrite behavior; its output
is retained as `import-cycle-unbound-launch.log` and
`owner-qualification-unbound-launch.log`. A separate import observation from
the script directory resolves that interpreter's product to its installed
`site-packages`, not the owned checkout. This is not a product regression
verdict or a passing qualification.

The corrected invocation explicitly selects the owned checkout with
`PYTHONPATH="$PWD"`. Before controls, the driver authenticates all four product
module paths and hashes against the selected files; it refuses a different
source authority. `owner-import-preflight.json` records those imports. The
first corrected run passed all nine actual controls, paired twelve-file mypy
186→157/introduced0, and unchanged Ruff inventories for all twelve files.
The driver-specific mypy check is separate. Nonzero existing tool inventories
are retained; these figures do not mean full-root typing or NEW0.

Earlier output files were preserved before reuse in
`/home/ts/.cache/agent-scratch/sol-nra-binding-proof/p90-08e1-before-owner-requalification.tar.gz`.
The old `original-terminal-summary.json` describes **8aa8**, not 08e1; see
`.verification/p90-audit-repair/RECEIPTS.md`. Neither raw receipt was rewritten.

## Earlier follow-up checkpoint

See `p90-observation-record-owners.md` for subsequent owner repairs and review.
At this checkpoint, seven original product findings still need repair or reasoned review: two
namespace-content sibling steps, native enum interpretation, crossing entry
capabilities, two transport/lifetime identity guards, and the covariantly typed
cached `created_result` override. In particular, do not delete the latter on a
body-only comparison without accounting for its narrowed source-class result
contract. Do not weaken any transport guard merely to shorten a condition.

A negative static-contract control removed only the covariant property from a
scratch mypy shadow, leaving all product files unchanged. The same twelve-file
check went 157→162: five new missing-attribute errors, one in product code and
four in the real identity controls, because inherited `SourceDefinitionResultABC`
does not expose the concrete class-argument API. This supports retaining the
narrowed contract rather than deleting the override based on identical bodies;
it is not a claim that a future generic redesign is impossible. Evidence:
`without-covariant-property-summary.json` and its raw mypy log. Independent
review of this proposed disposition is still requested.

No changed-source full native audit, readiness, CURRENT migration verdict,
private-rename equivalence, generated installation or runtime acceptance is
claimed by this follow-up.
