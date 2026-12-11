---
name: nra-refactoring
description: "Use NRA (`nra query`, `nra codemod`, `nra verify`, `nra --diff-base`; warm via `nra-mcp`) BEFORE reading, grepping or editing any Python: it answers structure questions (MRO, callers, fields, imports, which tests a change reaches, whether an owner already exists) in under a second without importing anything, changes every site of a rename/move/hoist/fold in one proved step, and gates a diff to NEW: 0."
---

# NRA: understand, change and gate Python without reading it line by line

NRA is a cached static compiler for Python repositories. It never imports the code, so a torch- or Qt-heavy repository answers in under a second (milliseconds through `nra-mcp`). Use it **first**: open a file or grep only for what NRA cannot answer (string contents, comments, non-Python files, live runtime values).

Use `nra query --help` and `nra codemod --help` for the complete inventory of the **running build**. These lists come from registered command declarations; the tables below are selected workflow recipes, not a second verb roster. Use each verb's `--help` for its actual arguments and output options.

## Understand code before you read or grep it

| You want to know | Run |
|---|---|
| Before editing a file: its classes, MROs, duplicated siblings | `nra query file-context path/to/file.py` |
| What is this class? MRO, overrides, subclasses | `nra query mro ClassName` |
| Where is X, who calls it, show its source | `nra query symbol Class.method --source` |
| Which entry points (`__main__`, `__main__.py`, pyproject scripts) reach X, by which chain? | `nra query reachers Class.method --entry-points` |
| Who reads or writes this field? | `nra query field name --receiver ClassName` |
| Does something already do this? | `nra query owners "group items by twin key"` |
| Which tests can my change reach? | `nra query affected . --diff-base origin/main --include-tests --in tests` |
| What does this module drag in? | `nra query closure pkg.mod`, `deps pkg.mod`, `external-deps --pkg torch` |
| Reads of members that no longer exist | `nra query stale-members .` |
| Where is the biggest payoff in this repo? | `nra query leverage .` |
| Hot loops calling `.item()`/`.cpu()` | `nra query calls item,cpu . --in-loop` |
| How do I carve this monolith? | `nra query slice pkg.monolith` |

Batch targets in one call (`nra query mro A B C`), add `--include-tests` to index tests, and `--in SUBTREE` to filter. With `nra-mcp` attached, call `nra_query` / `nra_query_batch` instead of the CLI.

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
| Move a module or package, rewriting importers | `nra codemod move SRC DST` / `move-package SRC_DIR DST_DIR` |
| Carve symbols out of a monolith | `nra codemod extract SRC DST --roots A,B` |
| Delete a facade, retargeting its importers | `nra codemod dissolve SRC --successor DST` |
| Give a family a shared base or mixin | `nra codemod hoist-base FILE Cls BASE_FILE Base` / `adopt-mixin` |
| Members several classes declare identically, into a new mixin | `nra codemod extract-mixin --members a,b --from A,B --to FILE:Mixin` |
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

**Known OPEN boundary:** `add-param` and `rename-param` can return a clean preview while missing ordinary class constructions, including direct or inherited keyword callers. Do not treat a clean preview or exit0 as complete constructor migration. Keep the unproved sites OPEN and report the missing caller evidence to `#nra`; do not add a default to hide a missing migration. The constructor/caller repair owns this gap; reachability alone does not repair it.

### Batch against the right source state

Several steps over one parse, atomically:

```python
from nominal_refactor_advisor.codemod import run_codemod, extract_symbol_closure_operation, relocate_module_operation
run_codemod([
    extract_symbol_closure_operation("pkg/big.py", "pkg/wire.py", ("WireCodec",)),
    relocate_module_operation("pkg/wire.py", "pkg/sub/wire.py"),
], paths=".", apply=True)
```

A `CodemodPlanDocument` applies its ordered operations against one source index. Use a reindexed `CodemodPlanSequence` when a later selector must see a declaration or alias inserted by an earlier stage; insertion order is not a substitute for reindexing. See the maintained [batching guide](references/batching.md).

**When a codemod needs input, read its `file:line` explanation.** Supply the missing evidence rather than guessing:

- *"a receiver typed by no declaration"*: annotate that parameter or variable (the fix belongs in the code; it makes the next refactor provable too).
- *"lies outside the scanned roots … add `--root DIR`"*: rerun with that root.
- *"shown not to look the member up by name"*: a reflective lookup whose name could spell the member; narrow it or annotate its receiver.

If the refusal is wrong, or NRA lacks the verb you need, post a short repro in `#nra`; don't route around the tool.

## Prove it before you merge

| You want to know | Run |
|---|---|
| Can I merge? (must say `NEW: 0`) | `nra PATHS --diff-base origin/main --fail-on-new` |
| Fix one finding (every gate `fix:` line points here) | `nra fix FILE:LINE` (dry run; `--apply` writes; `--pick NAME=VALUE` supplies an owner pick it asks for) |
| Did my refactor change behaviour? | `nra verify --diff-base origin/main --probe probe.py` |
| Clear a whole pattern class at once | `nra PATHS --class P37 --expect-zero` |
| Apply every finding NRA can prove | `nra PKG --codemod-synthesize-plan --codemod-apply` |
| Every finding, cached | `nra PATHS --raw-findings [--json]` |

`--diff-base` also catches what a test run misses: names that would raise `NameError`/`UnboundLocalError` (F821/F823), strings standing in for declared types, reads of members no class declares, and construction protocols a new caller skips. Its `FAMILY CONTEXT` lines name the family you touched so a fix lands on the owner, not a leaf.

## The loop

1. **Ask** with `nra query` until you know the owner, the callers and the family.
2. **Change** with `nra codemod` (dry run, read the plan, then `--apply`); hand-edit only what no verb covers.
3. **Prove** with `nra --diff-base origin/main --fail-on-new` (`NEW: 0`), plus `nra verify` when behaviour must not move.

Design to two rules: consumers never switch on kinds (`isinstance`, kind strings) outside one boundary decoder, and the next case is one new class, never an edit in several places. When a finding points at a missing base or family, declare it once and migrate every caller in the same change.

## Deep references

- [Theory → evidence → migration](references/theory-to-workflow.md)
- [Anti-pattern → owned-structure cookbook](references/pattern-cookbook.md)
- [Action-dispatch batching example](references/action-batch.md)
- [String dispatch → whole plan](references/source-backed-dispatch-planning.md)
- [Heuristic leads → trajectory](references/heuristic-to-trajectory.md)
- [Getting started](docs/source/api/getting_started.rst), [codemod catalog](docs/source/api/codemod_catalog.rst), [public API](docs/source/api/public_api.rst), and [semantic derivation protocol](docs/source/development/semantic_derivation_protocol.rst) ship with the installed guide. The build includes the maintained source files, not another authored copy.
