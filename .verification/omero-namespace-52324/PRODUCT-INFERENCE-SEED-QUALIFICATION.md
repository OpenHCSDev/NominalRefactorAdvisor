# Incremental inference seed and whole-scan preparation — uncommitted WIP

This continues draft PR1124, whose pushed head remains2987c961. It does NOT qualify native delta application, alias retirement, split/speculative lifecycle, diagnostic correctness or OMERO acceptance. No original operation was replayed.

## Product changes after the first commit

- FineGrainedTypeChecker.seeded now consumes CompilerNamespaceSources.prepared. The engine retains that owner and its actual filesystem, rather than constructing a second independent source-seeding loop.
- Constructor receiver states are selected by canonical namespace and keyed by original path, not by compiler-only State.xpath.
- FineGrainedTypeChecker.options owns the existing inference-mode native flags. The flags are unchanged; the whole-scan rebuild uses fresh original options rather than accumulating a smaller closure's virtual search roots.
- Whole-scan rebuilding frees the old manager first, prepares the actual original current canonical entries/retained filesystem through the same owner, then rebuilds the native graph. Canonical receiver state keys stay original.
- Canonical-state selection accepts an optional named subset, so split extraction visits only touched modules rather than rescanning the entire canonical catalog. The split selector is traced but the complete split lifecycle is not qualified.

## Executed controls

`product-source-control-v5.log`: EXIT0 / PROCESS_EXIT0, native mypy2.3.0/core40d runtime. Actual parsed SourceTexts from retained original files reaches the real incremental seed, obtains distinct short/full native Token objects and the same original-span fully qualified receiver answer as cold. Direct actual whole-scan rebuild retains that answer. Current source bytes for this execution are archived under executed/product-source-v5 (the product bytes match executed/product-source-v4); the v5 driver is separately archived.

`product-source-control-v4.log`: retained EXIT1. The probe incorrectly passed TextState to the SourceTexts-only seed API; it failed at sources.modules before native seeding. Corrected the probe through existing SourceModule.from_path_identity(...).parse(), not through a product shim, cast or fabricated AST. v4 executed sources/driver are archived.

`product-source-control-v6.log`: EXIT0 / PROCESS_EXIT0. Exact executed bytes/driver archived under executed/product-source-v6. This adds forty real source files under a separate captured root, each parsed from its own original file and module identity.

- Original actual Python imports still yield three distinct Token classes.
- Native explicit source preparation (with the original explicitly supplied host search root) still produces three distinct native Token TypeInfos, exact retained Latin-1/CRLF/captured nanoseconds at virtual-only addresses, and original-path assignment diagnostics.
- Actual cold error builder and whole/requested receiver consumers still return the original-path results.
- Actual incremental receiver defaults load TWO distinct short/full Token TypeInfos and return the original-span fully qualified Token. The third alias is not asserted for these different native options. No missing-import flag was weakened or new package exception added.
- Whole-scan engine rebuild returns the same original-span receiver answer.
- A separate real AskedFilesRequest(registry.py) seed holds none of the forty unrelated native modules. Available retained providers therefore do not become entries.
- Its actual _grow_to_whole_scan follows the existing >32-unbuilt rebuild branch. The forty entries become actual native graph states. The real original isolated0.py ast.Call resolves to isolated0.Edge; the registry's original-span fully qualified Token answer remains unchanged.
- The live original views.py still contains the deliberate raising mutation at completion: retained compiler bytes, not the changed live original, served these builds.

v6 hashes:

- type_checker_session.py:87a3b1be19951bdbba07f54cae15968eb69ebde3cee1f57f96fbf7438bce9911
- compiler_source_paths.py:0ab0f3dadfaf0854a9b0b3311b83c3f57d487661afe56f0316d2e24ea489d862
- driver:75724e460fa58632b3f31a4a92878dbc5e17275228d5ff87abf3527370001f71
- full log:5d8ea41ca8ea4483e4bdbe7021d2a1d0ea01752b5bd5ab4955f5a9ac679b8f96

Scoped Ruff still reports the same13 old-module sites and zero in the new module (exit1). No focused typing/full native diff audit/NEW0 claim. This qualifies no other runtime/backend.

## Next integration, not an accepted endpoint

_apply_delta_and_touched still supplies original paths directly to native updates and does not propagate one original edit to every available/active alias. It must consume the same path owner, invalidate canonical original-path caches without alias overwrites, and distinguish actual proposed provider removal from native instance retirement. Scope growth/new or rebound canonical source names must extend native lookup/address ownership from original geometry, not guess aliases or inherit a private projected search root. Native dependency/ancestor reachability must retire unreachable graph instances/namespace-only parent bindings while keeping still-available providers.

SourceTexts.sync_overlay explicitly changes only its provided subset; SourceTexts.sync_corpus removes canonical modules absent from its full source state. Those caller semantics must survive the integration. Existing capture_compiler_providers still reads compiler paths as originals and needs the same original-address authority before it can consume projected graphs. NRA currently indexes zero product callers of that capture helper; do not treat it as active admission evidence.

Forge owns retiring incremental/shared diagnostic verdicts; preserve his fresh-state cold flags at the join. No new diagnostic update endpoint is part of this work.
