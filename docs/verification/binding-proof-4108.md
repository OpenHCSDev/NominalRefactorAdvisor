# Bounded source-initializer / parameter-binding repair

This increment adds guarded source initializer activation/receiver ownership, authenticates original class-cell attachment separately from current contents, and scopes parameter declaration/call-site computation without changing the source universe. It does **not** prove complete CURRENT settings migration, arbitrary descendant/custom MRO, native import/noninterference, generated initializer installation, or actual type-dictionary birth.

## Native self-diff

Original operation `41080075cb1c4924bfd7a90fde994ab4`, execution `8a0aafca-1c8b-49a4-95a3-bdf17a681e22`: **ReapedRun / complete / execution_reaped=true / native EXIT0**.

Five changed product files; **NEW0 / GONE3 / UNCHANGED195 / TOUCHED-EXISTING20**. Requested `origin/main` was `71b08018f9cfda4f8ce115993774cdad908b95fe`; reported fork point `8bd05bd0`. Wall215.03s, head87.31s/base30.31s. Executing runtime `7a30e99f7caa4eb89b57b9e14585073e`,632 captured modules/16,653,981 bytes. This is a dirty-candidate audit of the five exact bytes below, not an installed or exact-commit audit. All five hashes independently matched after reaping.

| File under nominal_refactor_advisor | SHA256 |
|---|---|
| captured_reference.py | ab0e5af71e5a5831e1afa0cf34c5f0c744a880dac82891f79e59f822e1cac9f2 |
| native_call.py | 2c0d541f80e795361aec7e5457676fa6b985a8ecbb49d059f660ea18340a3d09 |
| native_compilation.py | 0413b1f184bc8d0b8efe9d3ef1fba007c0d4d8e4f7d2505edf7f20fcb2f142e4 |
| refactors/parameter_rename.py | 0fc17318cf420aa43b68046f67f4fc094ae57764db1da50d27fbcb3e5596a00c |
| source_execution.py | 16e2b8c25cda16a838b1afd40fed46f29d77dfac8b101b16bc5380e4c5b4e71e |

Complete native stdout/stderr, summary and original argv/hashes: [audit artifacts](../../.verification/binding-audit-54087/).

The older original706 audit was native1/reaped/NEW9. Its retained findings drove owner-level refactoring;4108 is a distinct changed-candidate audit, not a replay. No finding suppression or source exclusion was added.

## Focused controls and limitations

- Actual CPython3.14.8 cold/warm controls demonstrate initializer args and original class callee need not survive through the body; receiver retention is separately authenticated. Exact None/native transfer/caller cleanup remain mandatory.
- Actual class-cell controls cover same-class sharing, separate classes/admissions, cell-free/outside-class refusal and real cell_contents mutation. Builder comparison is PAST, never a current cell read.
- Actual super controls cover descendant receiver, custom non-C3 MRO, class-cell mutation and __bases__ mutation changing destination. Defining owner is never substituted for destination.
- Real12-module eager/scoped lookup parity covers15 original sites, missing-target refusal and distinct files with ambiguous import names; exact target projects one owner while keeping the repository.
- Full frozen CURRENT declaration/signature query retained all3229 modules/4077 pins and projected one target owner. Original-super binding stayed OPEN on actual-flow activation context; this is not a full rename judgment.
- Complete class-cell-owner driver0: all retained native/source controls0, mypy173/173 and Ruff83/83 introduced0 (tools retain existing exit1). Binary-identity pre-import-sort controls also all0/mypy173/173; one Ruff import-sort diagnostic was corrected. Final focused Ruff83/83 introduced0. The subsequent exact-final full-driver command left no result and was **not retried**; do not label that cohort complete. Public4108 independently qualifies the exact final product bytes for NEW0.

No pytest/unit suites run. Native probes and bounded checker comparisons are separate evidence, not substitutes for missing execution authorities. Representative retained driver receipts: [class-cell owners](../../.verification/class-cell-owners-53917/driver.log), [binary identity pre-sort](../../.verification/capture-identity-53977/first-final/driver.log).

## Review follow-up: raw-site indexing

Review54397 identified a K-receiver by C-call rescan despite cached projections. The follow-up caches raw occurrences once per requested file/span, preserving owners, order and duplicates, then resolves only selected candidates. An actual1200-call source/profile control records one raw-owner scan with zero resolutions, then1200 selected resolutions with zero further scanner-owned projection visits; complete eager/scoped results agree. Resolver-transitive projection work is separate and is not claimed eliminated. Existing12-module/15-site ambiguity/missing controls pass; focused parameter-file mypy0/0 and Ruff1/1 introduced0. Two overbroad instrumentation assertions are retained/corrected, not product guard changes. This is no end-to-end timing claim.

Review54547 additionally identified the K-file by M-module metadata traversal. One file-to-ordered-modules metadata index now precedes lazy span buckets. An actual120-file/120-module source/line-profile control records120 metadata visits, not14400;120 requested raw projections, zero resolutions. No module is projected while building the metadata index; owner order and multiplicity are retained. The1200-site parity control and focused mypy0/0, Ruff1/1 introduced0 remain passing. Committed controls/logs: `.verification/module-site-index-54547/`.

**4108 predates these review follow-ups.** The table remains its exact older inputs; its NEW0 is not silently promoted to the changed parameter file. The separate CURRENT13473 archive matches the table, but terminal recovery55033 disproved the assumed worker import binding: SDK imported the mutable checkout instead. See `binding-proof-1123-disposition.md` for the material correction; archive preservation was not executing-producer preservation.

## Remaining consumer work

An explicitly authorized ONE fresh complete frozen CURRENT experiment, changed-producer operation `13473b92be954d969d03cc6d672017ca`, was already submitted before this bounded shipping request. Initial status was QUEUED on shared memory capacity. Original-only recovery55033 established complete/ReapedRun/reapedtrue/native1, empty stdout: producer preflight failed on the live parameter file before snapshot/rename. No semantic verdict or migration acceptance. The archived five bytes stayed unchanged, not the package actually imported. Old53021/180-second records are preserved and not replayed.

Original private `_tag_set` failure used default auto_context=True. Its complete original working-tree/untracked roster and exact installed revision are unavailable from located evidence. Historical5cab success and later explicit-root controls do not establish original-input equivalence.

The native application namespace API includes exact peer47213948 contract/factory-parent repair; default namespace remains OPEN. Newer initial-native getter8041082d, source-born dictionary P90, Qt live-slot laws and source effects remain separate and are **not integrated** into this increment.
