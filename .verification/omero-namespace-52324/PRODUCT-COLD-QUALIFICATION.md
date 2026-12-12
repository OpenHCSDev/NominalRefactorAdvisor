# Compiler namespace integration: cold consumers

## Status

First productive commit of ONE continuing namespace-source integration overhaul. Cold error and receiver consumers are wired. Incremental receiver seeding/rebuild/update/retirement, split/speculative paths, complete caller migration and full consumer qualification are still unfinished. Do not merge or claim OMERO acceptance from this commit. Forge owns retirement of unsound incremental diagnostic policy; this change does not replace that decision.

Owned branch: work/sol-nra-compiler-namespaces, based on 71b08018f9cfda4f8ce115993774cdad908b95fe. Fetched origin/main is a13958840f872755325ed43e9a70a574c1320b5c; it has no intervening change to type_checker_session.py. No original operation was replayed and no peer/consumer tree was edited.

## Product changes

- CompilerSourcePaths separates a native module name, original provider path and compiler-only address. Canonical receiver selection never folds an imported alias onto the same original ReceiverSpan. Original diagnostic keys merge values rather than overwrite another alias's messages. The native graph and TypeInfo fullnames are not relabelled.
- CompilerNamespaceSources prepares the existing native build's sources/filesystem. Original explicit entries determine search geometry; extra QName/provider pairs require original FindModuleCache path equality. Available providers do not become entries. Different namespace instances get separate virtual addresses, not different source births. Virtual roots preserve original package/typeshed policy-root containment. No second parser, import resolver or native build engine is added.
- Retained bytes/hash/stat observations are aliased directly in FileSystemCache, without a physical compiler-address file or decode/re-encode of a provider. Unchanged SourceState text preserves original encoding/newlines/stat; actual text changes use Python's declared source encoding. Captured mtime_ns is retained explicitly in the native stat observation.
- TypeErrors._built and TypeCheckerSession._built now use this preparation. AllBuiltExpressions and RequestedSpanExpressions select native canonical states but emit original source spans.

The existing optional-mypy import guard remains: these are foreign optional dependency annotations, not a newly introduced internal import cycle. No new guard, import alias, compatibility facade or fallback branch was added.

## Native real-consumer qualification

Command (from owned checkout; uses a fresh retained fixture directory):

```sh
PYTHONPATH="$PWD" timeout -s INT 60 python .verification/omero-namespace-52324/product-source-control.py product-source-v3
```

Executed source hashes, interpreter and backend are printed in product-source-control-v3.log:

- type_checker_session.py SHA256 5e7defbc40210e7c64c91ac47699754a1b3a8e5f0a0c9b36289b65ea6ad66412
- compiler_source_paths.py SHA256 830e0c248826c7f9ed1f936fddf00e158070ab43cd482abf3ac6bc2102257e72
- Native backend: mypy 2.3.0, Python from core-40d4b1fb8-lock-2009848b013fef07. This does not qualify another runtime/mypy version.
- Driver SHA256 2222cb6740ba5e37bf95cba19b20315d118a0403a424af4d545e2a7da5a2360b
- Full log SHA256 bdd044a4b15361bc74e0dc0ea82a69e26688b883595c0d3e2214755f9d5120cc

Result: EXIT0 / PROCESS_EXIT0.

1. Actual Python imports create three distinct original Token classes.
2. Retain original Latin-1/CRLF provider, then replace its live original with raising code.
3. Actual product preparation + native build produce three distinct Token TypeInfos with the three exact native fullnames.
4. Every alias reads exact retained bytes, captured nanoseconds and the original stat object. Compiler addresses are VIRTUAL ONLY: their paths do not exist on disk.
5. The expected incompatible assignment between short and fully-qualified Token is reported at original registry.py.
6. Actual TypeErrors._built returns that original-path diagnostic.
7. Actual TypeCheckerSession.started and TypeCheckerSession.answers return the same fully-qualified Token at the actual original ast.Call span. No fabricated AST, receiver, native State or TypeInfo was used.
8. Live original raising code remains untouched at completion.

Earlier driver versions and their logs are retained separately. The v2 executed product bytes/driver are archived under executed/product-source-v2 with hashes matching its log. The older prototype retained-byte driver is archived under executed/bytes with its historical hash; it does not inherit product qualification.

## Other evidence and limits

The path-owner metadata control checks ten retained address-file hashes and four negative cases (collapsed addresses, ambiguous canonical receiver file, conflicting edits to one original file, imported alias promoted to canonical edit). It is not native graph evidence.

Scoped Ruff: original module 13 findings, first product module check 13 findings, new path module zero; both old-module invocations exit1. No lint-clean, focused typing, full native diff-audit or NEW0 claim. Final imported-caller, source-encoding edit cases, selective-entry, package/stub shadowing and original-path diagnostic-policy controls must run against the completed product, not inherit prototype results. The new package-policy grouping has not received general whole-domain qualification.

Native FindModuleCache success is compiler-address evidence only. Earlier package controls show original mypy accepting two imports actual Python rejects; this code must not be used as runtime import, source birth, installed dictionary or constructor admission evidence.

## Next same-PR work

Wire one persistent source/address/filesystem owner into the inference engine's seed and whole-scan rebuild. Keep canonical catalog, explicit entry roots, available providers and active namespace graph instances separate. Apply one original edit to all active alias addresses; grow entry scope without making available aliases entries; retire native graph instances and namespace-only parents without deleting retained providers. Reconcile split/speculative caches and original-path provider capture. Keep the fresh diagnostic route with Forge. Then qualify actual OMERO compilation without replaying its original operation.
