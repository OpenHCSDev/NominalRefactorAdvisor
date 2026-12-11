# Retained compiler providers: positive byte binding, not fresh resolution closure

`TypeCheckerSession.capture_compiler_providers(corpus, graph, filesystem)` builds a **new** corpus using mypy's actual `State.path/source_hash` and `FileSystemCache.read_cache/hash_cache`. It does not mutate a submitted request or receipt. It recomputes mypy's digest of the observed bytes, requires both that digest and the cache hash to match the graph, and revalidates newly added providers' current bytes, file identity/metadata and path association before the successor capture. A changed provider refuses rather than acquiring the old compiler's identity.

Compiler graph/cache interpretation lives at the existing `TypeCheckerSession` owner, not the corpus boundary. `submission_inputs.py` has no mypy import, guarded import, dynamic compiler import or compiler annotation; it retains the same ordinary input records and byte projection. No compiler record wrapper or alternate capture store is introduced.

The returned corpus uses the existing `SubmittedModule`/`FileStat` records, including `.pyi` providers. No second options, resolver or capture schema is introduced. Existing corpus identity hashing includes these additional provider paths, module identities, bytes and stats. Provider records do not widen the original scanner root roster. `PythonModulePathIdentity` retains the real `.py`/`.pyi` suffix, including package stubs.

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

## Pre-admission boundary — still unsupported

This is an actual **positive-provider transport** repair. Its successor-capture method is available to an owner already holding a completed compiler graph and filesystem cache; no production caller is allowed to treat those past observations as a fresh import closure. It does **not** implement the missing pre-admission availability/association bridge or enable precise CLI forecasts.

A previously unseen domain has no compiler read set yet. Negative lookups, newly appearing shadow providers, mutable search-path/editable associations, plugins/generative readers, and changes in uncaptured providers can alter resolution. Capturing positive provider bytes does not certify those cases. Existing cached-result/fine-grained engines are not thereby certified for cross-domain reuse. SDK/Lean and unsupported domains remain conservative fallback. Do not enable a CLI memory opt-in merely because this successor capture succeeds, and do not retroactively re-key an original operation.

The remaining capacity repair must bind the **fresh resolution surface and absence observations before admission** through the existing input/compiler authority. This patch deliberately leaves that obligation open rather than inventing a second resolver or running a full compiler before its own admission.
