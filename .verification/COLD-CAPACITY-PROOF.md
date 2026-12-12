# Constrained query capacity — source qualification in progress

Parent720de9bc; branch work/sol-nra-constrained-query-capacity. Startup PR1121/head4ccb7ec4 is separate and unchanged for its review.

## Required behavior and one owner

At child ceiling1, ReceivingAnalysisWorkerPlan.map previously passed1 to _fork_map_batches, which runs inline and launches no child. The ordinary plan supplies parent+1 admitted child. Query-specific receiving should retain parallel child transport whenever that exists, but not discard the one child slot by falling inline.

worker_plan.py changes ParentBatchAllocation.parent_batch_count from a ClassVar to a read-only property (base answer1 unchanged); _fork_map_batches obtains its unchanged default from a base instance. ReceivingAnalysisWorkerPlan overrides the property with int(not self.uses_process_pool). Thus the original child/memory arithmetic remains authoritative: zero capacity stays inline; one child slot gains parent+1child; existing parallel receiving remains unchanged. No memory ceiling, admission, analysis callback, deadline, executor, diagnostic or cache identity changes.

NRA owner/caller query COLD-CAPACITY-callers.stdout identifies six direct helper calls; shared analysis callbacks/default1 are unchanged. This is a targeted semantic edit, not an applied relocation/codemod proof. The skill provides method-to-classvar but no classvar-to-computed-property recipe; no new surgery engine was written.

## Actual evidence

- Actual budget/plan probe COLD-CAPACITY-PROBE.json establishes the original lost lane, not throughput.
- Existing actual filesystem/ordering/empty/missing-file/interruption/reaping consumer parent/candidate EXIT0, COLD-CAPACITY-process-{parent,candidate}.json: parent FileNotFoundError remains loud and zero children remain after interruption.
- Focused explicit-file typing parent and final narrowed candidate0→0 with skip imports, both exit0; final log COLD-CAPACITY-mypy-final.stdout. Not full-package or native diagnostic certification.
- Real unchanged486-module RepositoryQueryIndex.load at600000KiB process-local admitted cap, actual previously measured per-cwd worker costs: v3 boundary observes ceiling1 on both, original inline1lane versus candidate2lanes/1child. Both cold486/warm486, no children remain. Raw boundary-observed times28.477/14.108s are NOT unprofiled saving claims.
- Complete cold/warm summary fields and public captured identities equal, all source input hashes/cap equal: COLD-CAPACITY-v3-comparison-v2.json. ModuleSummary's record_factory is a functools.partial; equality checks its full constructor/args/keywords plus every other dataclass field. Plain callable identity comparison failed and is retained, not hidden.

## Rejected experiments and remaining delivery

V1 shared cwd worker-cost history gave unequal capacities; rejected timing comparison. V2 equal5child slots exposed parent collection delay (6.03 versus7.50s boundary-observed); REJECT the broader parent-when-below-desired variant. Original patch, driver versions, complete payloads and outputs retained.

Unprofiled timing929d3bdc completed EXIT0 but does NOT qualify the intended one-child speedup: candidate's actual remembered worker cost647872KiB exceeds the600000KiB cap, so it falls inline with no child. Cold samples candidate19.737/19.742s versus parent19.402/21.372s are retained, not promoted as a capacity improvement. All runs cold486/warm486 and no children remain. Corrected v4 original4a6feb9e completed EXIT0 with the SAME actual worker-cost directory for both variants and1200000KiB cap; first both observed ceilings were1/lanes1vs2, then unprofiled candidate,parent,parent,candidate. Cold original18.708954/19.784294s, candidate10.678116/12.027375s: medians19.246624→11.352746s (7.893878s/41.0% reduction), TWO samples per variant. This is a constrained-budget486-module index result, not default-user throughput or a2–3s absolute latency claim. Parent CPU samples18.574834/19.624405→10.503038/11.344499s; no total job-memory saving claim. Every run compiled486 cold, hit486 warm and reaped all children; all input hashes equal. Complete cold/warm summaries and public identities compare equal for BOTH unprofiled pairs (08730a23 EXIT0; COLD-CAPACITY-v4-pair{1,2}.json). Summary COLD-CAPACITY-v4-summary.json retains raw values and actual before/after worker-cost history. Native diff audit, exact-head review, PR, merge and installation are unfinished. Early diagnostic streaming remains a separate join after Forge's fresh producer; no retiring incremental endpoint was added.
