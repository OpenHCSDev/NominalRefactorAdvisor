# Catalog frontier: new bindings need fresh native preparation

Qualified source: parent da137decea86b7d6f4e4a60413336af983b994d2 plus the two-file catalog-frontier change. Runtime `/home/ts/.local/share/agent-comms/runtimes/core-40d4b1fb8-lock-2009848b013fef07/bin/python`, mypy 2.3.0.

## Change and actual consumer result

`CompilerSourcePaths.reselected` returns no selection for a new name or changed name-to-original binding. `_apply_delta_and_touched` returns the documented different-corpus result before changing its held catalog, text, paths or graph. This is not an import-error suppression: native source preparation and the actual fresh builder must still succeed. Existing-name reselection keeps its current route.

`catalog-frontier-control.py product-source-v17` ran the existing native product driver, then exercised:

- A new `brandnew` name and original file carrying real `Added()` source.
- Existing `isolated0` rebound to that new original file.

Both `sync_corpus` calls returned None with identical before/after held engine path/text/catalog/graph observations. `TypeCheckerSession.started` then returned real BuiltTypeChecker answers `brandnew.Added` and `isolated0.Added`. Each answer is present in the native `inferred` map, not merely returned by AST fallback. The new original remained virtual, absent on disk. Terminal output: `CATALOG_FRONTIER_EXIT=0`, `PROCESS_EXIT=0`.

The same run requalified the earlier alias-edit, graph/parent retirement, reimport, canonical-reselection, native requested-growth and whole-build controls. This does not enlarge those earlier controls' scope.

Control SHA256: `7c69bb497e3f46d80dae43406b77877b7ae608cd5572fbc06ed92e29900a487e`.
Log `catalog-frontier-v17.log` SHA256: `b929918b817cd2e9efdd55d65b33c961a53ec6d8754ebb339979edbc67bfb66e`.
Path-owner mypy: one file, no issues, exit 0 (`catalog-frontier-mypy.log`).

## Retained failures and unproved boundaries

`catalog-frontier-v16.log` reached the first new-name native answer, then failed because the probe incorrectly accessed `_compiler_sources` on BuiltTypeChecker. v17 checks its actual native exported-answer map instead.

`provider-removal-v18.log`: removing the canonical views entry, while retaining the submitted provider, leaves updated/fresh native graphs disagreeing on `host_pkg.plugins.plugin_pkg.views`.

An attempted retention change used the input authority's `is_file`, not entry selection, to preserve providers. `provider-removal-v20.log` then showed updated-only `plugin_pkg.views`: the fresh registry dependency list lacked that name while the updated list retained it. Original native source-set geometry changes with entry removal; preserving every old granted name is not a certificate for the new roster. That attempted product change was removed. Physical-provider removal was not reached. No passing provider-removal claim.

The repair still needs entry-roster-dependent native grant recomputation and physical-provider removal, then split/speculative lifecycle qualification and current-main integration. PR1124 remains draft. No full structural NEW0, OMERO/PyQt acceptance, installation, or original-operation replay is claimed.

## Additional real consumer failure

Read `/home/ts/.cache/agent-scratch/sol-comms-formbridge/feedback-pyqt-committed-audit.txt` without replaying operation `bbc9d8d07e8d425fafa63de6474b0d70`. Runtime `3a521bfb2063496cbf00925d94eabd53` reaches `new_type_errors.type_errors_written -> ForkPointTypes.compared -> _cold_head -> TypeErrors.in_child -> TypeErrors._built -> mypy.build`. The retained exception names `src/pyqt_reactive/__init__.py` as both `pyqt_reactive` and `src.pyqt_reactive`. This establishes another affected cold diagnostic consumer, not acceptance of this branch on PyQt.
