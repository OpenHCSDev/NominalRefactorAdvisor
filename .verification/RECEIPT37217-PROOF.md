# Receipt37217: retain the actual submitted selections

Base: a13958840f872755325ed43e9a70a574c1320b5c. Qualified product hashes: `receipt37217-qualified-sources.json`.

## Outcome

Three real `run_diff_base_analysis` reports serialize successfully: empty, restricted and expanded. For both nonempty runs, a read-only Python profile observer retains the actual `DiffReportKey` from the returning function's frame. Serialized invocation, source policy, all 19 detector-config fields, Git-untracked roster and head/base report boundaries equal that key's actual values. No mock or replacement implementation is used.

- Empty: untracked test/outside paths remain explicitly excluded; head/base source captures are null.
- Restricted: include_tests=false; src/new.py selected; tests/test_extra.py and outside/other.py excluded.
- Expanded: include_tests=true; all three untracked paths selected. The non-default threshold changes from 7 to 9 and survives serialization.

The actual consumer and output are `receipt37217_consumer.py` and `receipt37217-real-consumer-v1.log`. Full JSONs remain in owned `.verification/receipt37217-consumer-v1/`. To repeat without replacing those originals, copy the unchanged consumer script into a fresh owned verification directory, then run with the declared runtime and this checkout on PYTHONPATH. It authors its own small Git fixture and selects one existing detector; it is not an original-request replay or full detector audit.

## Ownership

`DiffReportContext` inherits existing `SubmittedDiffSelectionFields` and `_DiscoveredDiffScope`; both receipt producers supply their actual submitted fields. DetectorConfig moves from a key-only declaration to that shared context; the key's duplicate scope declarations go. PythonSourcePathPolicy and DetectorConfig inherit existing SemanticRecord so existing JSON projection reads their own declarations. No parallel settings schema or codec is added.

`untracked_paths` is the captured Git Python roster. Head/base files are submitted report boundaries; selected/excluded untracked paths derive from that head boundary, not changed_files or current defaults. They are not the complete frozen reader corpus. Initial invocation selectors, resolved analysis roots, parsed-source signatures and retained reader bytes remain distinct.

Existing environment fields are report-process interpreter/distribution metadata, not a native compiler-options snapshot, dependency bytes or an import-resolution proof. Existing retained corpus access was traced separately; this report is not a replay archive. Historical receipts are not backfilled or relabelled.

## Qualification

- Qualified PatchTargetOperation preview/application through the owned `codemod_cli.py`: `receipt37217-native-apply.log` and `receipt37217-serialization-apply.log`, both EXIT0. Drivers retained beside them. This intentional metadata extension is not a class-move behavior-equivalence certificate; the rejected cross-module namespace experiment remains untouched.
- Actual settings-record JSON projection: `receipt37217-actual-records.log`, EXIT0.
- Real report/serialization controls: `receipt37217-real-consumer-v1.log`, EXIT0.
- Matched fresh-process compiled mypy 2.4.1: four explicit changed modules, follow-imports=silent, ignore-missing-imports, no-incremental. Original four module bytes supplied through shadow-file for baseline. **87 errors -> 87; introduced 0 and removed 0 after mapping actual unchanged source lines through Git hunks; both compiler exits 1.** Raw outputs remain in `receipt37217-typing-v1/{base,head}.log`; normalized result is committed. The raw line-set comparison is retained too and is not the introduced-error verdict. This is not native NEW0 or a whole-repository clean claim.
- Ruff: 177 warnings on original four modules and 177 on head; both checks exit1. Existing import/style warnings were not turned into unrelated reformatting.
- Complete four-file diff read; git diff --check EXIT0. No unit suite, install, full detector scan, historical253 comparison or diagnostic-policy edit.

Assumed: public callers provide the declared DetectorConfig/PythonSourcePathPolicy values and existing JSON-compatible option values. No frozen-dependency, native inference admission, timing improvement or installed acceptance is claimed.
