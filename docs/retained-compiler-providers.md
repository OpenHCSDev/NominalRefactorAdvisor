# Retained compiler providers: positive byte binding, not fresh resolution closure

`SubmittedSourceCorpus.with_compiler_providers(graph, filesystem)` builds a **new** corpus using mypy's actual `State.path/source_hash` and `FileSystemCache.read_cache/hash_cache`. It does not mutate a submitted request or receipt. It requires observed bytes and graph hashes to agree, and revalidates current provider bytes, file identity/metadata and path association before the successor capture. A changed provider refuses rather than acquiring the old compiler's identity.

The returned corpus uses the existing `SubmittedModule`/`FileStat` records, including `.pyi` providers. No second options, resolver or capture schema is introduced. Existing corpus identity hashing includes these additional provider paths, module identities, bytes and stats. Provider records do not widen the original scanner root roster. `PythonModulePathIdentity` retains the real `.py`/`.pyi` suffix, including package stubs.

`PythonModuleInputs.compiler_sources()` projects retained records into mypy's existing byte/hash/stat caches. The receiver and error-build entry points, including both fine-grained seeders, consume this projection; their explicit candidate source overlays still take precedence. Ordinary filesystem input remains ordinary filesystem input. No imported-provider effect, Python execution or runtime module identity is inferred.

## Actual local compiler evidence

On the owned checkout's `c957fd79` base, the bounded application `.verification/compiler_provider_entrypoint_application.py` executes actual mypy builds against an editable `provider.pyi` outside the primary source roster:

1. The original `value: int` provider yields no assignment error.
2. Actual compiler observations produce a successor corpus retaining 55 source/provider files.
3. Changing the provider to `value: str` makes capture from the **old** graph refuse.
4. The retained corpus continues compiling its original `int` bytes; a fresh compiler sees the genuine `str` assignment error.
5. A fresh successor capture has a different existing request-memory key, while the original corpus remains unchanged.
6. The actual `TypeErrors._built` entry point also distinguishes the retained and successor provider bytes.
7. Default unsupported admission returns `None` without invoking the corpus loader.

The final local application exited 0. Its complete retained log is `.verification/compiler-provider-entrypoint-v1.log`, SHA256 `15fc86e2a0f396011f382b64becefc7dc71a2f062a4364bf8980bc5323795abd`. Initial failures are separately preserved: stub path projection, comparing access-time-changing full stat tuples, and a keyword-only `FileStat` call. None is relabelled successful. AST and diff checks pass; baseline-aware Ruff comparison introduces no diagnostic signatures (the four files retain 89 baseline diagnostics). No queued job, SDK scan, full repository compiler qualification or public NEW0 is claimed.

## Pre-admission boundary — still unsupported

This is an actual **positive-provider transport** repair. Its successor-capture method is available to an owner already holding a completed compiler graph and filesystem cache; no production caller is allowed to treat those past observations as a fresh import closure. It does **not** implement the missing pre-admission availability/association bridge or enable precise CLI forecasts.

A previously unseen domain has no compiler read set yet. Negative lookups, newly appearing shadow providers, mutable search-path/editable associations, plugins/generative readers, and changes in uncaptured providers can alter resolution. Capturing positive provider bytes does not certify those cases. Existing cached-result/fine-grained engines are not thereby certified for cross-domain reuse. SDK/Lean and unsupported domains remain conservative fallback. Do not enable a CLI memory opt-in merely because this successor capture succeeds, and do not retroactively re-key an original operation.

The remaining capacity repair must bind the **fresh resolution surface and absence observations before admission** through the existing input/compiler authority. This patch deliberately leaves that obligation open rather than inventing a second resolver or running a full compiler before its own admission.
