# Dependency-source publication repair — 55415 item 1

## Result and owner

One standard-library source checker joins the archived project's `tool.uv.sources`, its export-generated `uv.lock`, and fresh installed-distribution PEP 610 provenance. Equal package versions do not satisfy repository/commit identity. `RuntimeRef` owns the existing artifact/source paths; no second source roster or persistent manifest was added.

The checker runs before the builder imports native compiler dependencies, inside `runtime_probe`, and in `RuntimePublication.check` before script controls or pointer publication. Existing environment-receipt hashing remains intact. No alias, import shim, fallback or admission-policy change.

Existing `audit.project` includes opaque direct_url text in its environment digest; that digest cannot recover a repository/commit. `agent_hook` reads NRA's own installation origin, not dependency-source authority. Neither supplies this typed dependency comparison.

## Real isolated chain

Final qualified source revision: `84993b604b55bbbc278881d2abb4b1f3f859b582`. Actual qualified runtime: `/home/ts/.cache/agent-scratch/sol-nra-publication-55415-qualified/home/runtimes/ead83d72872c46aa99ca314c6ccf8d31`.

`.verification/publication55415-qualify.py` invokes the real `RuntimeBuild.build` and `RuntimePublication.publish` with an isolated home, cache and launcher directory:

1. Real Git archive/wheel/uv export/pip installation/pip inspect/native probe succeeds. All three declared Git dependencies validate. Native compilation and its installed mypy probe pass; declared console scripts load.
2. Install the real PyPI `metaclass-registry==0.5.2` wheel into that unpublished candidate, keeping the old environment receipt and manifest untouched.
3. Actual publication exits 1 at `metaclass-registry: declared Git source has no installed PEP 610 provenance`. The isolated current pointer does not exist. The unchanged receipt hash alone would not have caught this substitution.
4. Uninstall that negative dependency, restore from the builder's exported exact Git requirements, and run normal publication. All three Git identities validate; 12 console scripts and normal CLI controls pass; only then is the isolated pointer published.

Terminal result: `/home/ts/.cache/agent-scratch/sol-nra-publication-55415-qualified/result.json`. Full retained output: `.verification/publication55415-qualified.log`. Earlier complete rehearsal and its pre-correction typing diagnostics remain preserved. No live pointer was moved, no laptop SSH was run, and no historical or uncertain operation was replayed.

After rebasing, all four product files byte-match the final qualified installed wheel. Exact SHA256 values live in `.verification/publication55415-qualified-product.json`.

## Checks and limits

Matched focused mypy: baseline 0 diagnostics/exit 0, final four-file head 0 diagnostics/exit 0. Ruff: new checker passes; whole touched surface retains the same four pre-existing findings (I001/I001/B018/I001), none introduced. The initial candidate's two local-name typing errors were corrected and preserved; final terminal statuses and product hashes are in `.verification/publication55415-qualified-checks.json`.

The complete four-file product diff was read; `git diff --check` passes. No full detector audit, unit suite, live installation or native NEW0 claim.

This validates declared/resolved Git provenance metadata, not cryptographic verification of every installed dependency byte. Current NRA declarations use Git sources with optional branch/tag/revision; unsupported source declarations/options fail loudly rather than silently evade verification. Receipt integrity and source identity remain separate checks.
