# Product alias edits and native instance lifetime — WIP on draft1124

## Actual small requested-scope growth: product-source-v11

The new v10 control exposes a missing native state at the real receiver_types -> _build_asked -> _apply_delta_and_touched path: a newly selected secondary-root entry had a planned compiler address but no available file there. Its AST fallback answer alone would have hidden this. v10 exits1 with the retained original-path KeyError, log SHA256 d9a40acdfb14f41cdd24edc5863a5a5bd81b135921f4173761f960348b15f696.

One owner call now materializes built_names through CompilerNamespaceSources.materialize before native update. v11 exits0 / PROCESS_EXIT0: asking for the actual isolated0.py call loads its canonical native state, supplies a native raw type at its original AST span, returns isolated0.Edge, and leaves the other39 entries absent. The previous full bounded controls also pass. No generated receiver or AST-fallback substitute counts.

- type_checker_session.py SHA256 1ed6dae950872d321eb9c7b7c9a2775a5a8a651bf73e283188effe9c1b66a3a4
- unchanged compiler_source_paths.py SHA256 0ab0f3dadfaf0854a9b0b3311b83c3f57d487661afe56f0316d2e24ea489d862
- driver SHA256 4731ac481db21b5b15aec6d2d2e11f935a51922653cd96d0320eda78a45cf86f
- product-source-control-v11.log SHA256 66f402fca61ad5c4cba933684da7c953b2f3d0474cd7697742f2491109049f8e

Ruff comparison below is the v9 run, not a new v11 typing/structural claim. New names, provider deletion and split/speculative paths remain open.

## Fresh-diagnostic join: product-source-v9

Rebased onto main015a4c8f, qualified product commit7d8533b89fd70eca9b6244a601e223b9b29dfd59. The v9 native control exits0 / PROCESS_EXIT0 with the same bounded outcomes below, including actual cold TypeErrors._built. It uses TypeErrors.options(); FineGrainedTypeErrors and its diagnostic view stay deleted. Conflict resolution retains native retirement and both update batches' touched modules/targets, not the retired diagnostic invalidator or error accumulator.

- type_checker_session.py SHA256 13ed4253cbd1256108821104845f726238e0298fe3b06640401c577a11b6e72f
- compiler_source_paths.py SHA256 0ab0f3dadfaf0854a9b0b3311b83c3f57d487661afe56f0316d2e24ea489d862
- current driver SHA256 4678b3d8ae89399e05b25244410f06765dbaec5b4732c8f780b9fc5249e10488
- product-source-control-v9.log SHA256 015dc0db8755c0fef1f56faaef9dd8df28431b31040eb95621505ec2f07735b6

Fresh-join Ruff is12 findings in the existing module, matching all12 on main015a4c8f; the new module has zero. Both runs exit1. This is no new scoped Ruff finding, not a full NRA NEW0 or typing claim. The rebuild/grow controls still call the existing inference helpers directly; they do not establish a live diagnostic consumer. OMERO acceptance and the remaining source-catalog/split paths remain unproved.

## Earlier qualified producer

Product-source-v8 actual native control exits0 / PROCESS_EXIT0 under mypy2.3.0/core40d, not another runtime. Executed product sources and driver are retained under executed/product-source-v8; full output is product-source-control-v8.log.

- type_checker_session.py SHA256 d3920b152f67e560e49de36807ff3cc7492ed9e29cb5736531bb21714545dc42
- compiler_source_paths.py SHA256 0ab0f3dadfaf0854a9b0b3311b83c3f57d487661afe56f0316d2e24ea489d862
- driver SHA256 e9d4b021312f97e5ca95ca7769dde26ce30fef16d403a7daec34748840e02ab0
- complete log SHA256 e08a4118593089d0cf7154856c7fc4a9703fd6d09a8fee7a683b3b008964b4f4

v7 (before graph retirement integration) also exits0 and has its own executed source/driver snapshot. Historical v3/v5/v6 claims remain pinned to their own producer bytes.

## Product owner changes

CompilerNamespaceSources.materialize is now the one cache projection routine for initial granted views and refreshes. It copies exact original bytes/hash/stat and clears address read errors. Directory entries are registered only when an address first enters the byte cache, not appended again on every edit. refresh_original refreshes only already-available views; it does not grant unselected canonical namespaces.

The actual receiver _apply_delta_and_touched writes the original source, refreshes its available views, supplies native address pairs for changed canonical entries plus active imported aliases, and invalidates each touched original receiver file once. Canonical state cache refresh never substitutes a different imported namespace at the same file span. Actual source-removal handling addresses the associated views as well, but provider deletion/new binding/catalog changes are NOT qualified by this control.

_retire_unreachable_instances uses existing DirectedGraph once per native batch over actual State.dependencies/ancestors, rooted at the existing ScannedBuild-held canonical entries. It invokes native FineGrainedBuildManager.update([], retired) without deleting provider files/cache bytes. It does not parse imports or add another resolver. This retains the existing monotonic ScannedBuild entry policy; it does not redefine requested roots or admission.

## Actual application controls, not schema assertions

The v8 driver retains all previous cold/seed checks, then:

1. Parse a proposed original views.py through SourceModule.from_path_identity(...).parse(); change marker from str to annotated int. Real sync_overlay updates BOTH active short/full native Token definitions. Actual native marker types become builtins.int, exact Latin-1 bytes/stat objects are shared across available views, and addresses remain virtual-only. Restore original source through the same API; BOTH native types become builtins.str. Distinct native class objects/fullnames remain distinct in each state.
2. Add a real short.Token() call to original registry.py. The actual original AST supplies its span. Real receiver API returns plugin_pkg.views.Token, and the actual native raw-type table contains that call/type. The original-path state cache points to the canonical native registry state at its compiler address. Restore the registry through sync_overlay.
3. Remove full-qualified imports from actual proposed registry.py and urls.py. The native graph retires host_pkg.plugins, host_pkg.plugins.plugin_pkg and host_pkg.plugins.plugin_pkg.views. Available unchanged provider-view bytes remain byte-identical.
4. A separately fresh native seed of the same proposed full source state has the EXACT same graph-name set and canonical host_pkg parent symbol names. The proposed registry's real original call yields the same receiver answer in updated and fresh engines. No complete diagnostic-equivalence claim is made.
5. Restore ONLY the original importing registry/urls sources. Native import reintroduces the original graph-name set and original receiver answer, without provider reseeding or physical compiler-view files. Provider bytes remain unchanged.
6. The pre-existing whole rebuild/40-secondary-file closure-to-whole helper controls still pass at these bytes; their production relevance must be rechecked against Forge's freshly merged diagnostic cut. Do not resurrect a helper retained only by a deleted diagnostic view merely to keep this historical driver running.

The separate explicitly supplied host-root build still checks THREE native Token identities; default receiver options check TWO short/full identities. These are different options, not equivalent import/admission evidence. Missing-import options were not weakened.

Scoped Ruff remains13 existing old-module findings, new module0, exit1. git diff --check passes. No full typing/native structural NEW0/merge/install/OMERO acceptance; no original operation replay, fake AST/receiver, cast, package exception or peer edit.

## Remaining before the coherent PR is ready

Native metadata/layout must follow new/rebound canonical names and actual provider deletion using original search geometry and stable available views. Existing-catalog small requested-scope growth passes v11 above. _path_by_module changes must not accidentally turn canonical namespace reselection at the same original into provider deletion. Split/speculative paths and provider capture still need reconciliation; encoding-changing proposed edits, no-projection builds and final package/stub/selective policy controls remain. Actual OMERO acceptance remains open.

Forge's fresh diagnostic cut015a4c8f (#1127) is joined and separately qualified by v9 above. The old proof programs keep their historical imports/bytes; v8 remains evidence only for its original producer.
