# Retained compiler providers: positive byte binding, not fresh resolution closure

`TypeCheckerSession.capture_compiler_providers(corpus, graph, filesystem)` builds a **new** corpus using mypy's actual `State.path/source_hash` and `FileSystemCache.read_cache/hash_cache`. It does not mutate a submitted request or receipt. It recomputes mypy's digest of the observed bytes, requires both that digest and the cache hash to match the graph, and revalidates newly added providers' current bytes, file identity/metadata and path association before the successor capture. A changed provider refuses rather than acquiring the old compiler's identity.

Compiler graph/cache interpretation lives at the existing `TypeCheckerSession` owner, not the corpus boundary. `submission_inputs.py` has no mypy import, guarded import, dynamic compiler import or compiler annotation; it retains the same ordinary input records and byte projection. No compiler record wrapper or alternate capture store is introduced.

The returned corpus uses the existing `SubmittedModule`/`FileStat` records, including `.pyi` providers. At the compiler boundary, `PythonModulePathIdentity.from_compiler_path` recognizes PEP 561 stub-package geometry: module `pkg` may come from `pkg-stubs/__init__.pyi`, and `pkg.mod` from `pkg-stubs/mod.pyi`. `PythonStubPackageModulePathIdentity` owns that physical relative path while retaining the compiler's import and relative-import namespace. The existing association check still rejects unrelated module names; ordinary provider geometry is unchanged. No second options, resolver or capture schema is introduced. Existing corpus identity hashing includes these additional provider paths, module identities, bytes and stats. Provider records do not widen the original scanner root roster. `PythonModulePathIdentity` retains the real `.py`/`.pyi` suffix, including package stubs.

`PythonModuleInputs.compiler_sources()` projects retained records into mypy's existing byte/hash/stat caches. The receiver and error-build entry points, including both fine-grained seeders, consume this projection; their explicit candidate source overlays still take precedence. Ordinary filesystem input remains ordinary filesystem input. No imported-provider effect, Python execution or runtime module identity is inferred.

## Actual local compiler evidence

On the owned checkout's `c957fd79` base, the bounded application `.verification/compiler_provider_owner_application.py` executes actual mypy builds against an editable `provider.pyi` outside the primary source roster:

1. The original `value: int` provider yields no assignment error.
2. Actual compiler observations produce a successor corpus retaining 55 source/provider files.
3. Changing the provider to `value: str` makes capture from the **old** graph refuse.
4. The retained corpus continues compiling its original `int` bytes; a fresh compiler sees the genuine `str` assignment error.
5. A fresh successor capture has a different existing request-memory key, while the original corpus remains unchanged.
6. The actual `TypeErrors._built` entry point also distinguishes the retained and successor provider bytes.
7. Default unsupported admission returns `None` without invoking the corpus loader.

The current-owner application exited 0. Its complete retained log is `.verification/compiler-provider-owner-v1.log`, SHA256 `e5836c59bc201a076b2dc205c3d713493ecc3f4ab188ecb48170edf4f24489cf`. The historical corpus-owned application and log remain separately retained. Initial failures are separately preserved: stub path projection, comparing access-time-changing full stat tuples, and a keyword-only `FileStat` call. None is relabelled successful. AST and diff checks pass; baseline-aware Ruff comparison introduces no diagnostic signatures (the four files retain 89 baseline diagnostics). No queued job, SDK scan, full repository compiler qualification or public NEW0 is claimed.

Two further actual applications qualify the moved seam:

- `.verification/compiler_provider_serialization_application.py` captures the actual compiler's 55 provider/source files, serializes the existing corpus with `pycodify`, mutates the live provider, then reconstructs the corpus in a **fresh process**. Its retained old bytes and module count survive, and neither corpus import nor reconstruction imports any mypy module. No import blocker, compiler substitute or alternate record is used. Exit0 log `.verification/compiler-provider-serialization-v1.log`, SHA256 `65c88e3027177222f5e58559da006484bfe120f1e60888ae522475b1c552e6a7`.
- `.verification/compiler_resolution_owner_application.py` compiles an actual `.py` provider, captures its positive reads, then introduces a higher-priority `.pyi`. The real compiler using retained inputs now selects that new stub and reports the genuine assignment error. This is evidence **against** fresh-resolution closure, not an acceptance result. The same application mutates cache bytes while preserving the original graph/cache hashes: the recomputed digest rejects this malformed observation. The original missing-guard failure is preserved as `.verification/compiler-resolution-boundary-v1.log`; the current-owner application exits0 in `.verification/compiler-resolution-owner-v1.log`, SHA256 `c13a906e876c776c6fb88bc74802766813d37b127a4695d69db41d1c954dcd71`.

## Fresh-interpreter type-error transport

`TypeErrors.in_child` now includes the **same active `PythonModuleInputs` authority once** alongside all candidate text states in its existing pickle request. The existing child entry point activates that authority before entering its isolated scan and compiling the states. This preserves candidate source overlays and retained outside-provider bytes together; it does not build another provider map or discovery mechanism. Ordinary filesystem inputs use the same protocol.

`SubmittedSourceCorpus.__getstate__` derives its transported fields from the dataclass declaration, excluding derived parser/query caches. Captured identity records, bytes and stats remain the original records. This prevents warming the parent parser from shipping its AST cache into the compiler child. Compiler directory entries are merged once per directory, rather than searched once per provider.

Actual qualification source and fixtures are preserved under the owned `/home/ts/wt/sol-nra-binding-proof--7f8bf5fdc2704869a7f756bd28893013--nominalrefactoradvisor` checkout, **not a temporary directory**:

- Source: `.verification/compiler_provider_child_application.py`, SHA256 `1ff7e20a61264116fb03dd7e374cc7df2b84346b3c9cfd91eb89bcfa3a7f16b6`.
- Original failure: `.verification/compiler-provider-child-v1.log`, SHA256 `d61dd92b8049c1cf7032382e44ec4e80cf330c22ccb712ac2fc261c43bf6b3bb`. Its separate `compiler-provider-child-v1/` fixtures and captured corpus remain unchanged. With a captured `int` provider mutated live to `str`, the original child incorrectly read `str`.
- Repaired application: `.verification/compiler-provider-child-v2.log`, SHA256 `8a5195405f961d49dd00c98f90efe990520cda3656a4f9857103ee173f7d1620`, exit0. Its `compiler-provider-child-v2/` directory retains original and candidate client text, original and mutated provider text, live files and the actual 55-file captured corpus pickle (`04c9c7550285a5300b687f1bfc08d06660d515f53d89dcf267ac08e49b914d63`).

The repaired actual `TypeErrors.in_child((original, candidate))` reports **no original error and a genuine candidate assignment error** under the retained `int` provider. A fresh child under the primary-only corpus sees the live `str` provider and reports the opposite: **original error, no candidate error**. The parent input context is restored, primary bytes remain unchanged, the original corpus still contains one file, and the retained corpus still reads its old provider bytes. The application warms the primary parser before serializing and verifies the restored corpus has no derived AST cache. A further actual child with the default filesystem authority reports a genuine overlay error. No compiler mock, admission grant, old receipt rewrite, SDK request or queued scan is involved.

## Integration qualification

On fresh main plus the three provider commits and the field/directory cleanups, Forge ran the same actual child application in its own checkout. Run `sol-nra-forge-7c778c22` exited 0: retained `int` provider gave a clean original and a genuine candidate error; live `str` provider gave the opposite. The 55-file corpus excluded derived AST caches, and default filesystem inputs and candidate overlays passed. Source and fixtures remain at `.verification/compiler_provider_child_application.py` and `.verification/forge-provider-child-v1/` in the Forge checkout; log `/home/ts/.agent-comms/logs/sol-nra-forge-7c778c22.log`. This qualifies the integration's child transport, not fresh import closure or an installed runtime.

## Stub packages and the marker-content counterexample

The installed compiler's actual PEP 561 lookup first exposed an identity defect: successor capture rejected `forge_marker_provider-stubs/__init__.pyi` as the provider of `forge_marker_provider`. The original application and failure remain at `.verification/compiler-marker-resolution-v1/` and scratch `compiler-marker-resolution-v1.log`; they are not successful capture evidence.

With the identity repair, `.verification/compiler_marker_resolution_application.py` executes actual builds using a retained venv fixture, not a replacement resolver. Run `compiler-marker-resolution-v3` exits 0 and captures 57 Python providers, including both stub-package `__init__.pyi` and `declared.pyi`. Their physical associations and logical package names survive the existing corpus pickle. A still-unrelated module name refuses. Recompilation before mutation preserves the genuine assignment diagnostic.

Changing **only** the stub package's `py.typed` from `partial` to empty then removes that diagnostic under the same retained Python corpus: mypy no longer falls back to the runtime package's `api.py`. The marker was read by the original compiler but is not a Python-provider record. No Python provider bytes or directory entries changed. This refutes closure from positive providers plus directory names; marker content is a separate required input. The complete output is scratch `compiler-marker-resolution-v3.log`. The existing real provider-child application also exits 0 after this repair (`provider-child-stub-identity.log`), preserving its retained/fresh reverse controls, 55-file pickle and default-filesystem/overlay behavior. These are checkout qualifications, not installed delivery of the identity repair.

The remaining filesystem work cannot merely freeze directory listings: mypy's `FileSystemCache.isfile_case` calls `isfile`/`stat_or_none` first, and an uncached stat reads live disk. Its package finder also reads `py.typed` existence and content. Both observations must belong to the input authority before claiming fresh-resolution closure; neither this geometry repair nor a completed build retroactively supplies them.

## Fresh-resolution closure — still unsupported

This is an actual **positive-provider transport** repair. Its successor-capture method is available to an owner already holding a completed compiler graph and filesystem cache; no production caller is allowed to treat those past observations as a fresh import closure. It does **not** implement the missing pre-admission availability/association bridge. A memory forecast is not that closure certificate.

A previously unseen domain has no compiler read set yet. Negative lookups, newly appearing shadow providers, mutable search-path/editable associations, plugins/generative readers, and changes in uncaptured providers can alter resolution. Capturing positive provider bytes does not certify those cases. Existing cached-result/fine-grained engines are not thereby certified for cross-domain reuse. SDK/Lean and unsupported domains remain conservative fallback. Successor capture does not prove fresh-resolution closure, and an original operation is never retroactively re-keyed.

A fresh-resolution certificate must bind the **resolution surface and absence observations** through the existing input/compiler authority. That obligation remains open; no second resolver or full compiler runs before admission to manufacture a forecast.

## Native workload forecasts

`SubmittedNativeCliExecutionOptions` (ordinary source scans and diff audits) and `SubmittedCodemodExecutionOptions` inherit `NativeExecutionOptions`. Other CLI commands keep the existing `SubmittedCliExecutionOptions` repository fallback; the command capability selects the original options class without copying its fields. The native base supplies the running `RuntimeManifest` and existing `SdkEnvironment` to the existing `AnalysisRequest` workload identity. The same identity already includes the normalized request/options, resolved scope, complete admitted reader-root roster and retained source bytes/stats. No options map, source roster or receipt schema is copied. Enclosing repositories remain readers, including with `--no-auto-context`.

The server computes that identity once from the retained corpus and carries it through the existing `RunJob`/`QueuedJob` fields. Native requests therefore select `WorkloadMemoryCost`; unsupported requests retain `HeavyJobMemoryCost` without loading a forecast corpus. Original operation identities, receipts and queued requests are not rewritten.

The existing forecast policy is unchanged: the greater of 120% of current parent residency and this workload's remembered high-water mark. A cold native cohort consequently uses that existing cold-start estimate, **not the repository's largest unrelated historical job**. Completed observations update both the cohort and repository high-water marks monotonically. Repository fallback, host reserve, memory accounting, concurrency limits and execution scope are unchanged.

These are memory-history cohorts and estimates, not hard peak bounds, compiler-result reuse permission or proof that mutable external providers and absence observations are closed. Changing a runtime or retained workload starts a different cohort. Live capacity relief requires the actual consumer's terminal outcome; installing the selector alone proves no queued operation completed.
