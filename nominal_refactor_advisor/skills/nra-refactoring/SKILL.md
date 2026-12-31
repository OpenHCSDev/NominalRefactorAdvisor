---
name: nra-refactoring
description: "Use NRA before reading, grepping or editing Python: query owners, MROs, callers, fields and imports; preview admitted migrations; rank projected refactors with bounded search; and inspect new findings plus actual consumer behavior. Keep source discovery, native proof, search scores and apply authority distinct."
---

# NRA: understand, change and check Python without reading it line by line

NRA's structural queries parse target source without importing it. Warm queries reuse the index; a cold load must build it. Use `--timing` for the running build's actual load/cache measurements, not a blanket sub-second promise. Native proof and real runtime values are separate evidence. Use NRA **first**: open a file or grep for what its structural answers do not establish (string contents, comments, non-Python files, live state).

The query CLI flushes elapsed phase notices to stderr while loading sources/cache, checking summaries, compiling misses, publishing the root cache and resolving the query. JSON stays on stdout. Compilation and per-module cache writes interleave; phase notices are not separate timings, successful results or worker-reaping evidence. Programmatic queries stay quiet outside an explicit CLI progress scope.

Use `nra query --help` and `nra codemod --help` for the complete inventory of the **running build**. These lists come from registered command declarations; the tables below are selected workflow recipes, not a second verb roster. Use each verb's `--help` for its actual arguments and output options.

## Understand code before you read or grep it

| You want to know | Run |
|---|---|
| Before editing a file: its classes, MROs, duplicated siblings | `nra query file-context path/to/file.py` |
| What is this class? MRO, overrides, subclasses | `nra query mro ClassName` |
| Where is X, who calls it, show its source | `nra query symbol Class.method --source` |
| Show a known declaration without indexing the whole repository (references are file-scoped) | `nra query symbol EnvironmentStep.apply --root tools/live_training_vm.py --source` |
| Find a named function inside a method | `nra query symbol Class.method.local_function --root path/to/file.py --source` |
| Which entry points (`__main__`, `__main__.py`, pyproject scripts) reach X, by which chain? | `nra query reachers Class.method --entry-points` |
| Who reads or writes this field? | `nra query field name --receiver ClassName` |
| Does something already do this? | `nra query owners "group items by twin key"` |
| Which tests can my change reach? | `nra query affected . --diff-base origin/main --include-tests --in tests` |
| What does this module drag in? | `nra query closure pkg.mod`, `nra query deps pkg.mod`, `nra query external-deps --pkg torch` |
| Reads of members that no longer exist | `nra query stale-members .` |
| Where is the biggest payoff in this repo? | `nra query leverage .` |
| Which cross-file families or state owners collapse? | `nra query parallel-paths .` |
| Which classes share members to hoist into a base? | `nra query shared-members .` |
| How do I cut a layer boundary in one shot? | `nra boundary . --lower L1 --upper L3` |
| Hot loops calling `.item()`/`.cpu()` | `nra query calls item,cpu . --in-loop` |
| How do I carve this monolith? | `nra query slice pkg.monolith` |

Batch targets in one call (`nra query mro A B C`), add `--include-tests` to index tests, and use `--in SUBTREE` where the verb's help offers filtering. Every query accepts `--root ROOT` before or after its verb; conflicting named roots fail. Use `--root FILE` for a single-file root: symbolic batch queries do not infer it from a positional file. `file-context` and `closure` accept files as targets. An explicit root keeps directory-shaped batch tokens as targets. With `nra-mcp` attached, call `nra_query` / `nra_query_batch` instead of the CLI.

Named functions nested inside function or method bodies are indexed under their lexical paths, such as `Class.method.local_function`. Bare names preserve ambiguity across scopes; qualify the name or select a file root to narrow it. These are source identities, not importable-attribute or callable-binding proofs. Reference counts cover indexed sites, not complete caller discovery or deletion safety.

`symbol ClassName` and `mro ClassName` share indexed bases, record flags and MRO field evidence. Their JSON `value_summary` is source text, not a required/optional verdict: `field(kw_only=False)` and `field(metadata={})` still lack defaults, and explicit `MISSING` is not a default either. Both views mark constructor requiredness **unproved**. Use the actual constructor authority before assembling arguments or choosing a record-copy mechanism; a decorator label or stored-field list is not a generated dataclass or Pydantic signature.

`mro` also exposes original direct class-receiver calls in inherited methods (including receiver names other than `cls`). These are factory candidates, with their actual source locations and constructor binding **unproved**—not a verdict that the factory accepts or rejects the queried descendant. The compiler's existing flow supplies the observations; alias coverage, native descriptor identity, selected-descendant activation and generated initializer binding remain separate obligations. Native query consumers share `RepositoryQueryIndex.module_parsed_source(module_name)` and its retained fact/family batches; method observations use the demand-indexed original contexts, not another parse per class. `--method` restricts these observations too; an empty list does not certify factory safety.

`query field NAME` counts indexed declarations and attribute accesses. Constructor-keyword caller coverage is **unproved**, including zero-site results and typed receiver filters. A keyword such as `ProcessPathWalk(query_options=...)` can require migration without appearing among those attribute sites; do not treat the count as a complete caller search or deletion proof.

## Rank possible next moves without writing source

`nra path/to/small/package --search-refactors --search-depth 1 --search-width 1 --search-max-targets 8 --search-workers 1 --analysis-workers 1 --json` runs bounded lookahead over projected states. These are example bounds, not defaults or a cost guarantee. Inspect the running help for budget controls derived from `SearchBudget`; this can still be memory-intensive.

Search rankings, evidence-cluster/frontier slices and native executable evaluations are different products. `RefactorPlanFrontier.from_scan(scan, root)` joins an existing scan to its own source-backed native plan; zero certified savings does not itself make a recipe unready. Scores and preview commands never grant permission to apply. Read [search and frontier evidence](references/search-and-frontier.md) for the API, source/finding identity checks and readiness boundaries before using the result as a work plan.

## Change every site at once, proved first

Read each operation's configured proof and every resulting diff before applying it. A clean preview establishes those preflights, not universal caller coverage or behavior preservation. Operations normally preview until `--apply`; migrate the admitted callers without compatibility shims or re-exports. Constructor-call coverage has the specific open boundary described below.

| You want to | Run |
|---|---|
| Rename a member across its family, typed callers and `getattr` | `nra codemod rename-member FILE Class old new` |
| Rename a module-level class, function or name | `nra codemod rename FILE old new` |
| Rename a parameter, its overrides and keyword calls | `nra codemod rename-param FILE func old new` |
| Make an `= None` parameter required | `nra codemod require-param FILE func param` |
| Add a keyword-only parameter and migrate proved calls | `nra codemod add-param FILE func name --at-callers EXPR` |
| Give selected nested closures their shared owner | `nra codemod closure-to-owner FILE func --closures a,b --owner Owner` |
| Copy returned tuple elements into declared owners without adding fake receiving arguments | Native SDK [tuple-owner recipe](references/consumer-capabilities.md#copy-returned-tuple-elements-into-declared-owners); inspect binding and evaluation-count limits before selecting it. |
| Move a module or package, rewriting importers | `nra codemod move SRC DST` / `move-package SRC_DIR DST_DIR` |
| Carve symbols out of a monolith | `nra codemod extract SRC DST --roots A,B` |
| Delete a facade, retargeting its importers | `nra codemod dissolve SRC --successor DST` |
| Correct an import namespace without moving the provider | `nra codemod requalify-module-imports pkg/provider.py --from old_namespace` |
| Delete a whole top-level declaration, including decorators | Native `DeleteTargetOperation` + `SourceRewriteTarget`; see the [catalog](docs/source/api/codemod_catalog.rst). `delete-member` selects a class member instead. |
| Give a family a shared base or mixin | `nra codemod hoist-base FILE Cls BASE_FILE Base` / `adopt-mixin` |
| Move one class's selected members, or factor identical members from several classes, into a new mixin | `nra codemod extract-mixin --members a,b --from A --to FILE:Mixin` (use `--from A,B` for identical peers) |
| A base subset several classes list, as one composite base | `nra codemod compose-bases --bases X,Y --from A,B --to FILE:Composite` |
| Swap one base class for another | `nra codemod rebase-class FILE:Cls --from a:Old --to b:New` |
| Bind a leading argument into a **copied** receiver, after admitting its identity/state semantics | `nra codemod bind-leading-arg FILE Class param` |
| Turn overrides that only return a constant into a ClassVar | `nra codemod method-to-classvar FILE Base method` |
| Merge a strict getter and its lenient twin into one fact | `nra codemod merge-fact-pair FILE Class strict lenient new` |
| Inline a method that only forwards one call | `nra codemod inline-forwarder FILE Class method` |
| Fold constructions copying `source.field=...` into one factory | `nra codemod fold-kwargs FILE Class --from source` |
| Turn a free function's parameter pile into an object | `nra codemod introduce-param-object FILE func NewClass` |
| Make `if TYPE_CHECKING:` imports real | `nra codemod promote-guarded-import FILE` |
| Rewrite an expression shape everywhere | `nra codemod replace-pattern 'json.dumps($X)' 'dump($X)'` |

### Already-inherited bases and companion imports

`hoist-base` also handles a target that already inherits the selected base. It leaves that target unchanged and prunes redundant direct bases and unused imports from its scanned descendants. A valid original MRO must remain identical. An inconsistent original C3 order can be repaired only when the projected ancestry and class-creation order are proved; missing declarations or creation evidence still refuse. Removing a redundant base is not permission to change a valid lookup order.

`replace-pattern --add-import` proves projected C3/class creation for classes in the selected modules and their declared descendants before applying. Binding a previously unresolved base can expose an invalid order even when the expression text stays unchanged. A clean text replacement alone does not prove that the resulting class can be created.

### Select read paths; keep proof coverage separate

Shared codemod `--root` selects source files or directory roots to read (repeatable; default `.`). On the CLI, automatic context is always enabled (`auto_context=True`) and can expand those selections to enclosing package roots (there is no `--no-auto-context` CLI flag; only the Python SDK's `auto_context=False` parameter disables that widening). The source snapshot retains declared child readers beneath its selected analysis roots without adding an enclosing admission reader to its selected files. Native admission separately captures enclosing repositories as reader inputs, even with `auto_context=False` in the Python SDK; that capture can be broader than the source snapshot. These controls do not establish the complete set of observers whose behavior must survive. Neither a single-file root nor disabled widening certifies complete observer/member coverage or guarantees lower capacity requirements. Include the context needed by the operation's proof and keep missing evidence OPEN.

`extract-mixin` accepts one real source. It proves that the selected declarations can move, creates the provider, proves any relocation/import changes, then proves composition into every selected source. Additional sources must declare the selected members identically. When `--to FILE:Mixin` names the anchor's existing module, it skips relocation only: outside-observer obligations and member/C3/dataclass composition proofs remain. A same-file destination does not establish narrow completeness or capacity relief. The SDK uses the same selection constructor:

```python
from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation

operation = ExtractMixinOperation.from_sources(
    sources=(SourceRewriteTarget(file_path="pkg/model.py", qualname="Model"),),
    member_names=("LIMIT", "read"),
    mixin_name="History",
    docstring="Own the history reads.",
    home_module="pkg.history",
)
result = run_codemod(operation, paths="pkg", apply=False)
print(result.unified_diff())
```

Review the patch and every remaining obligation before selecting `apply=True`. Method-promotion diagnostics name the original declaration and [the missing evidence](references/consumer-capabilities.md#interpret-method-promotion-evidence); a namespace-sensitive dunder is not necessarily a `super()` finding. This explicit-source operation does not need an overlap-discovery candidate; lower-level `MixinCreation.require` still does. Neither path invents native activation, effects or consumer behavior. A new destination module must have an admitted package home; do not add a fake second source to satisfy an unrelated discovery contract.

`bind-leading-arg` shallow-copies the receiver. If `visit` increments `self.count`, `reader.at(ctx).visit()` changes the copy's count rather than the original reader's count; referenced mutable objects can still be shared. Admit those identity/state semantics before selecting it. A clean preview does not make that rewrite behavior-preserving for an observed mutable accumulator.

### Constructor signature changes: discover, preview, bind

Before changing `Base.__init__`, include direct construction and inherited construction through `Sub`:

```bash
nra query reachers Base.__init__ Sub --root . --limit 0
nra query mro Sub --root .
```

Keep the full, untruncated caller cohort. `--entry-points` is an additional endpoint view, not a replacement. Then distinguish three separate claims:

1. **Discovery:** the reachability/MRO graph identifies possible callers and which initializer a subclass inherits.
2. **Migration preview:** inspect every original construction site, including direct and inherited keyword calls, against the proposed signature and diff.
3. **Binding:** prove those original sites bind to the changed declaration, and exercise the actual constructors with their required inputs.

Decorator labels in source/query output are nominal syntax, not proof of the native descriptor constructor actually invoked: a class-local alias can select a different constructor. Use the actual binding evidence and its owned receiver count; do not recreate a zero/one count from the decorator's spelling.

**Known OPEN boundary:** `add-param` and `rename-param` can return a clean preview while missing ordinary class constructions, including direct or inherited keyword callers. Do not treat a clean preview or exit0 as complete constructor migration. Keep the unproved sites OPEN and report the missing caller evidence to `#nra`; do not add a default to hide a missing migration. The constructor/caller repair owns this gap; reachability alone does not repair it.

### Repair callers after an already-completed module cutover

`ReplayGitModuleImportsOperation` discovers moves recorded as Git renames within one provider repository. Caller and provider trees may overlap: historical provider snapshots remain read-only while current callers are rewritten.

A deletion in one repository and addition in another is not a Git rename. Supply that intended cutover explicitly with immutable source records, rather than guessing from basenames or recreating the deleted module:

```python
from nominal_refactor_advisor.codemod import (
    GitModuleSource,
    RecordedGitModuleMove,
    ReconcileGitModuleImportsOperation,
    run_codemod,
)

operation = ReconcileGitModuleImportsOperation(
    caller_root="/work/core",
    moves=(
        RecordedGitModuleMove(
            before=GitModuleSource(
                "/work/core", "OLD_COMMIT", "src/old_package/model.py"
            ),
            after=GitModuleSource(
                "/work/registry", "NEW_COMMIT", "src/registry/model.py"
            ),
        ),
    ),
)
result = run_codemod(operation, paths="/work/core", apply=False)
print(result.unified_diff())
```

Each record freezes its revision and reads the tracked module and package identity from Git. Both operations use the same caller import-binding rewrite. Missing source/target bindings, ambiguous namespace pairs and historical star imports remain refusals. Review the full patch and exercise the real imported consumer before applying. The supplied pair declares the intended cutover; name availability and a clean rewrite do not prove arbitrary provider initialization, registration effects or runtime identity equivalence.

For a split provider, use `ReconcileGitDeclarationImportsOperation` instead of declaring a whole-module move. Each `RecordedGitDeclarationMove` pairs `GitDeclarationSource(module=GitModuleSource(...), name="SessionOperation")` endpoints. Only that recorded name moves; neighboring imports remain owned by their original modules. Several names from one source can have separate recorded destinations.

Both endpoints must own one unambiguous declaration with the same name. Imported aliases, missing declarations, duplicate cutovers, overlapping namespaces and historical stars fail loudly. Declaration renaming is outside this operation. It reuses the whole-module operation's immutable source snapshot and the existing selective import surgery; it does not establish provider execution or registration equivalence. Exercise the actual target consumer after its source lease is released; a successful private-copy rewrite is not that acceptance.

### Correct an import namespace without moving files

`requalify-module-imports eval/llm.py --from llm --root . --diff` declares that
imports naming `llm` should use the indexed provider `eval/llm.py`. It preserves
bound aliases and original import execution points through the shared import
redirect machinery; it does not rename the provider file. Use it only when that
provider choice is the intended correction. An unindexed old namespace remains
unresolved, not proved absent or identical to the chosen module at runtime.

The current provider must supply every referenced binding. A conflicting indexed
old provider, unsupported star import, ambiguous module identity or unsafe
package-cycle transition still needs its existing proof input. An unaliased dotted
import binds its package head rather than the selected module object; it needs a
source-level package-binding change instead of a partial member-read rewrite.
Explicit module aliases and bare one-component module bindings retain their names.
The operation does not prove arbitrary provider initialization, registration or
runtime-identity equivalence. Preview the whole caller surface and exercise its real consumer.

### Batch against the right source state

Passing a list or tuple of operations to `run_codemod` creates **one reindexed stage per operation**, not one recipe against one snapshot. Later selectors see earlier projected output; application still writes the combined result transactionally:

```python
from nominal_refactor_advisor.codemod import (
    run_codemod,
    extract_symbol_closure_operation,
    relocate_module_operation,
)

result = run_codemod(
    [
        extract_symbol_closure_operation("pkg/big.py", "pkg/wire.py", ("WireCodec",)),
        relocate_module_operation("pkg/wire.py", "pkg/sub/wire.py"),
    ],
    paths=".",
    apply=False,
)
print(result.unified_diff())
```

Inspect the returned patch, not the result's count-only repr. This example previews without writing; select `apply=True` only for the admitted source and reviewed operations. Record the actual imported SDK/engine `__file__`, its code revision and the input revision beside a native proof: an installed engine's result does not prove a different edited checkout.

To keep operations in one recipe against the same source index, put them in `RefactorRecipe(recipe_id=..., operations=...)`, wrap it in `CodemodPlanDocument(recipes=(recipe,))`, and pass that document to `run_codemod`. Passing `recipe.operations` instead makes separate stages. Use the list/sequence form when a later selector must see an earlier projected declaration or alias. Stage boundaries affect name lookup and insertion positions, not just performance; a sequential run does not prove same-recipe edit coalescence. See the maintained [batching guide](references/batching.md).

For a focused change on an owned copy of frozen source, select the destination's qualified declaration with `PatchTargetOperation`; do not trust a textual hunk to choose between identical sibling methods. The [qualified-transplant recipe](references/qualified-transplant.md) retains the archive and unrelated peer bytes and exercises the actual consumer. A successful apply is not a class-ownership or arbitrary behavior-preservation certificate.

Check cold family registration after an extraction or move. Rewriting a consumer's only import of a module can also remove the initialization that registered a different family member. Lexically clean callers do not prove that effect survives. Preserve the required initialization edge; neither an alias nor a blanket old-import insertion proves it.

**When a codemod needs input, read its `file:line` explanation.** Supply the missing evidence rather than guessing:

- *"a receiver typed by no declaration"*: annotate that parameter or variable (the fix belongs in the code; it makes the next refactor provable too).
- *"lies outside the scanned roots … add `--root DIR`"*: rerun with that root.
- *"shown not to look the member up by name"*: inspect the reported text surface before choosing its admission. A matching docstring is not evidence of reflective lookup; keep documentation, comments, annotations, exports and actual lookups distinct. Keep an unclassified surface OPEN rather than blindly rewriting strings.

If the explanation is wrong or the operation is unsupported, retain the exact original source/recipe and post a short repro in `#nra`. Keep the missing proof OPEN. A separately authorized targeted product edit is not an applied codemod receipt and does not prove the original transformation; do not fabricate a shim or another refactoring engine.

## Check new findings and actual behavior

| You want to know | Run |
|---|---|
| Which new findings does this diff introduce? | `nra PATHS --diff-base origin/main --fail-on-new` |
| Fix one finding (every gate `fix:` line points here) | `nra fix FILE:LINE` (dry run; `--apply` writes; `--pick NAME=VALUE` supplies an owner pick it asks for) |
| Did my refactor change behaviour? | `nra verify --diff-base origin/main --probe probe.py` |
| Clear a whole pattern class at once | `nra PATHS --class P37 --expect-zero` |
| Preview executable finding-backed recipes | `nra PKG --codemod-synthesize-plan` (inspect actual evaluations before selecting `--codemod-apply`) |
| Every finding, cached | `nra PATHS --raw-findings [--json]` |

Admission, a completed result and process exit are separate observations. If a client times out, recover its existing `nra operation ID`; do not replay an uncertain request. `UNKNOWN` is not `NEW: 0`. A structural receipt does not replace actual consumer use, and a real run does not invent a missing structural receipt.

`--diff-base` also catches what a test run misses: names that would raise `NameError`/`UnboundLocalError` (F821/F823), strings standing in for declared types, reads of members no class declares, and construction protocols a new caller skips. Its `FAMILY CONTEXT` lines name the family you touched so a fix lands on the owner, not a leaf.

## The loop

1. **Find the biggest collapse first** with `nra query leverage .`, `nra query parallel-paths .`, `nra query shared-members .`, or `nra boundary .` — then drill into the owner, callers, and family with `nra query` before editing.
2. **Change** with `nra codemod` (dry run, read the plan, then `--apply`); hand-edit only what no verb covers. Avoid negative-MDL intermediate base splits and local `_helper` salami-slicing.
3. **Prove** with `nra --diff-base origin/main --fail-on-new --require-compression` (`NEW: 0` plus genuine structural compression: `GONE > 0`, `class_delta < 0`, or certified MDL savings), or enable `require-compression = true` under `[tool.nominal-refactor-advisor]` in `pyproject.toml` (with `--allow-zero-compression` for pure feature/bugfix PRs). Add `nra verify` when behaviour must not move.

Design to two rules: consumers never switch on kinds (`isinstance`, kind strings) outside one boundary decoder, and the next case is one new class, never an edit in several places. When a finding points at a missing base or family, declare it once and migrate every caller in the same change.

## Deep references

- [Current consumer capabilities: query costs/cache identity, installed-build observation, nested readers and tuple-owner extraction](references/consumer-capabilities.md)
- [Theory → evidence → migration](references/theory-to-workflow.md)
- [Anti-pattern → owned-structure cookbook](references/pattern-cookbook.md)
- [Action-dispatch batching example](references/action-batch.md)
- [String dispatch → whole plan](references/source-backed-dispatch-planning.md)
- [Heuristic leads → trajectory](references/heuristic-to-trajectory.md)
- [Bounded search, frontier evidence and existing action discovery](references/search-and-frontier.md)
- [Getting started](docs/source/api/getting_started.rst), [codemod catalog](docs/source/api/codemod_catalog.rst), [public API](docs/source/api/public_api.rst), and [semantic derivation protocol](docs/source/development/semantic_derivation_protocol.rst) ship with the installed guide. The build includes the maintained source files, not another authored copy.
