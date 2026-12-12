# Early fresh type diagnostics: work in progress

Parent: 015a4c8f34fd3b8881e121b930eda1fb9a8091a0. Branch: work/sol-nra-early-diagnostics.
Four product files, +85/-29 at this stage. No unit suites, install, merged change, or speedup claim.

## Change

The existing diff report captures/project its baseline and calls the existing type_errors_written before head/base structural analysis. It retains that exact tuple for the existing final finding conversion; there is no second diagnostic computation/cache/parser. Source scope, rename comparison, exclusions, ForkPointKey and TypeErrors.options policy remain unchanged. Head/base timing fields exclude the moved diagnostic computation and attribute baseline projection to baseline time.

TypeErrorsReadyProgress carries the existing TypeErrorsWritten objects. It lives beside that diagnostic owner, so importing the lightweight progress base does not import the scanner. HeavyRunProgress binds its worker-local publisher at Zygote._fork. ReportedProgress is another member of the existing WorkerEvent family and forwards through ProgressedJob -> HeavyRunServer.job_progressed -> receipt/progress stream -> HeavyRunClient._show_progress. It never reaps or declares completion. Standalone progress writes stderr; final JSON stays stdout. The full report memo remains outside the factory: cache hits return the complete report through existing DiffReportKey.reused, without compiling to manufacture an early event.

## Actual consumers so far

- Four-file focused mypy, --follow-imports=skip --no-incremental: parent1/candidate1, both EXIT1, same existing RunningJob | None assignment in Zygote._deliver (704 ->717). No introduced error under this scope. Full outputs retained.
- Published nra --from OWN_SOURCE over a retained two-file Git project: operation9cde3e57f2764aa6a5283fa6f69efeca, native0/ReapedRun/complete/reapedtrue. Explicit no-auto-context scope scans only changed api.py; progress correctly reports zero introduced errors. This does not prove caller coverage.
- Adding explicit --context-root . includes the unchanged caller: original651768db8101414ba4fab9371d6e7aae, native0/ReapedRun/complete/reapedtrue. Real CLI streamed TYPE_ERRORS_READY with caller.py:3 argument str/expected int, before remaining structural report. Final JSON retains that same new finding. EARLY-DIAGNOSTIC-context-source-proof.json independently matches all4 product files against captured f837dda0b8806d73.
- Parent-context-complete CLI also exits0. Every final finding/count/structural/touched-family field compared exactly equal; captured head/base identity, files, config, analysis roots, declarations and Git facts equal. EARLY-DIAGNOSTIC-consumer-parity.json retains the comparison and FAILED cache-equality assertion described below.

## Failed attempts retained, not relabelled

1. First help probe passed argv to cli.main(), which takes no positional arguments. Corrected invocation reads sys.argv. No analysis ran in that failure.
2. Direct CLI through pinned14a runtime was stopped before submission by CoordinatorDraining because published runtime was5b1776fb. Both raw failures retained; switched to the published launcher rather than weakening admission.
3. Parent source archive initially omitted root docs/examples needed by package skill symlinks; capture failed before submission. Completed the archive from the SAME015a Git tree, not with stubs or ignored dangling links.
4. Candidate cache-equality assertion failed: first report used5b1776fb, later report bff188d6 after another owner's runtime replacement. ReportEnvironment is part of the determining key, so this is a required cache miss, NOT a cache regression or hit proof. Raw reports/stderr and failed assertion retained. The replacement sequence3072961e completed EXIT0 with ALL THREE reports on bff188d6. Parent/candidate findings, counts, structural/touched-family fields and captured input identities are exactly equal. The second candidate report is wholly JSON-equal to the first, including timings/environment, and its actual stderr says answered from an identical run without TYPE_ERRORS_READY or a diagnostic build. EARLY-DIAGNOSTIC-current-parity.json retains these complete comparisons.

## Remaining

Same-runtime actual consumer/cache-hit qualification passed as above. Run the native four-file diff audit; preserve original operation on client timeout. Cancellation/error propagation and final exact-source join still need qualification before delivery. No PR/commit/NEW0/latency-saving claim yet.

Follow-up54986 is queued AFTER this overhaul lands: trace original54869 single-file-fix4.66GiB fork-floor forecast at its existing capacity owner; do not switch mid-PR or replay its original operation.

Now: Implemented earlier same-source fresh diagnostics and typed readiness through the existing worker progress channel; qualification running.
Uncommitted: Four product files plus retained untracked verification artifacts; no source edit while submitted operations run.
Next: Read consecutive same-runtime consumer results, native audit and failure/reaping controls, then commit/open one coherent PR and deliver.
