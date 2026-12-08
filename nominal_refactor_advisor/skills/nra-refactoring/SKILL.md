---
name: nra-refactoring
description: "Use NominalRefactorAdvisor (`nra` / `nra query`) BEFORE `read` or `grep` whenever exploring, debugging, tracing, editing, or refactoring any Python codebase: sub-second cached static compiler queries (`mro`, `symbol`, `deps`, `external-deps`, `field`, `calls`, `slice`) with zero runtime import tax, proof-checked repo-wide codemods, and `--diff-base` pre-merge self-audits."
---

# NRA: Reason, Trace, and Edit Python Codebases

## Everyday Reasoning & Editing Loop: `nra` Before `read`/`grep`

Do **not** burn 40 `read` slices and 12 `git grep` calls trying to reconstruct class hierarchies, callers, field writers, or third-party import leaks by hand. `nra` is a **sub-second static Python compiler/tracing CLI** (`0.20s–0.26s` warm on 568–1,078 module repos via sharded stat-validated cache under `~/.cache/nominal-refactor-advisor/shared/query-index/`, **zero** runtime `torch`/package import tax) **and** a **proof-checked repo-wide codemod engine**.

Use this 4-step loop on **every** Python task (bug fix, feature edit, architecture trace, or refactor):

1. **Trace structure with `nra query` first (1–3 calls instead of 40 `read`/`grep`s):**
   ```bash
   nra query mro StageContext /path/to/repo                    # C3 MRO, every override owner, MRO dataclass fields, all subclasses
   nra query symbol StageCheckoutReceipt.resumed_argv /repo    # exact file:line, signature, lexical deps, all cross-repo callers
   nra query symbol StageCheckoutReceipt.resumed_argv --source /repo  # print the exact declaration source directly (no separate read)
   nra query field stage_dir /repo                             # every cross-repo declaration, write, and read (--in, --in-loop)
   nra query calls item,tolist,nonzero,cpu /repo --in train_offbox/stages --in-loop  # external/tensor calls & dotted probes ranked by loop depth
   nra query deps train_offbox.specs.pbt_spec /repo            # upstream/downstream modules + import cycles
   nra query external-deps train_offbox.specs.pbt_spec /repo   # transitive 3rd-party roots + shortest import chain
   nra query external-deps --pkg keystone /repo                # every module pulling in `keystone` and the exact shortest chain
   nra query slice train_offbox/compact_prune_stage.py         # intra-module declaration SCCs & extractable monolith closures
   nra query adoption-matrix train_offbox/ --consumers train_offbox/stages/ --capabilities "*Capability,*Policy,*Mixin,*Controller"  # 0-caller suitcase capabilities + Capability x Consumer adoption skew matrix
   nra query producers LayerProgram /repo                      # every @classmethod/@staticmethod factory, external `-> LayerProgram` producer, and consumer-module breakdown
   ```
   Pass `--include-tests` to include `tests/` / `test_*.py`, `--json` for structured output, or `--no-cache` to bypass disk cache. Use `python -c` only when you need live runtime values, `__subclasses__()` of dynamic registrations, or real object dumps; reserve `git grep` strictly for string literals, comments, and non-Python files.

2. **Read ONLY the exact `file:line` spans `nra query` gave you** — or pass `--source` to `nra query symbol` so you never slice a 2,000-line file in 150-line windows.

3. **Let NRA execute mechanical & repo-wide edits directly (never hand-nibble 40 call sites, never round-trip through `/tmp/*.json`):**
   - Carve monoliths, relocate modules, dissolve facades, or hoist shared capability bases directly from the CLI (dry-run by default; add `--apply` to write; zero `TIME-3` re-export shims):
     ```bash
     nra codemod extract pkg/monolith.py pkg/wire.py --roots WireCodec,parse_wire --apply
     nra codemod extract pkg/teachers.py pkg/cache.py --roots FeatureCache --stop FeatureTeacher --apply
     nra codemod move pkg/flat_helper.py pkg/subpkg/helper.py --apply
     nra codemod dissolve pkg/old_facade.py --successor pkg/new_owner.py --apply
     nra codemod hoist-base pkg/base.py SharedBase pkg/cap.py SharedCapability --apply
     ```
   - Compose multi-stage carves + relocations in native Python with one shared parse snapshot and zero JSON files:
     ```python
     from nominal_refactor_advisor.codemod import (
         extract_symbol_closure_operation,
         relocate_module_operation,
         run_codemod,
     )
     run_codemod([
         extract_symbol_closure_operation("pkg/big.py", "pkg/wire.py", ("WireCodec",), stop_at=("Base",)),
         relocate_module_operation("pkg/wire.py", "pkg/sub/wire.py"),
     ], paths=".", apply=True)
     ```
   - Synthesize and apply proved ownership/decoding/mixin folds in one shot:
     ```bash
     nra PKG --codemod-synthesize-plan --codemod-apply
     ```
   - Live receipts:
     - `OpenHCSDev/personal-model#2676`–`#2682`: **14,946L across 3 monoliths + 25 flat modules nested into 3 acyclic packages**, `0` shims, `NEW: 0` in ~30 min (`media_gallery.py`: `7,897L -> 152L` across 9 acyclic modules in one shot).
     - `OpenHCSDev/personal-model#2643` (`ffdee584`): **153 flat files -> 22 strictly acyclic packages + 11 monoliths (up to 10.9k lines) -> 65 modules + 300 synthesized ownership/decoding folds (`182` rewrites across `164` files)** in ~6 minutes of machine time, `659/659` `py_compile`, `0` compat shims, `0` import regressions.

4. **Self-audit every diff before committing:**
   ```bash
   nra . --diff-base origin/main --no-structural-overlap --no-cache --raw-findings
   ```
   Require `NEW: 0` before pushing.

**The agent does the ownership investigation and proposes the refactor**, then
lets NRA manage deterministic source transformations and intermediate states.
Do not hand the practitioner an unfilled checklist as the result. Optimize for
collapsing semantic surface area: independent authorities, repeated decisions,
forwarding layers and duplicated implementation. Stage count and fewer lines
are useful observations, not the objective or proof of correct factoring.

## Architectural objective: polymorphism maximalism

For behavior-bearing domain families, **prefer an ABC and concrete subclasses**
over enums plus case switches, handler tables or detached configuration maps.
Co-locate each case's related declarations, data, invariants and behavior on its
class; put common algorithms on the public parent and leave only irreducible
hooks on leaves. Compose overlapping nominal capabilities through inheritance
and meaningful MI instead of copying implementation or externalizing selection.
Derive discovery/lookup from the declared family where needed. A consumer should
invoke the public contract, not repeatedly recover which concrete case it has.

An enum needs a specific value-only/boundary justification; it is not an equally
preferred endpoint when other code still interprets its members. Maximize
polymorphic ownership and shared derivation, **not class count**. The agent
proposes and justifies this architecture against the user's supplied domain rules and task-authorized
specifications/declarations; source patterns do not independently establish
business meaning. Resolve routine source questions yourself, and surface genuinely
missing or contested domain decisions. NRA must separately check the chosen
migration's binding, MRO, effects and behavioral obligations.
Do not turn an unresolved proof into a reason to praise the existing mirror:
record the blocker and work toward proving or refining the nominal design.

## The front door: count, declare the family, hoist to `edit locations = 1`, let NRA fold it

Two laws govern every nominal refactor (Paper 1 Theorem 4.6, Theorem 4.14, Corollary 6.2):
1. **Collapse `m × n -> m + n` (eliminate consumer case awareness):** a consumer that knows which subclass it has is under-abstracting. Every `isinstance`, `match` class pattern, or member comparison outside the family's own decoder restates a case decision the family should answer once.
2. **Hoist to `edit locations = 1` (eliminate leaf-level memory tests):** inheritance at the wrong hoisting level is still slop. If adding the next stage, sidecar, or subclass requires remembering to attach a capability mixin onto the leaf (`partial_sibling_capability_inheritance`), overriding a hook in `>1` sibling, or adding the new class to a `_ = (SubA, SubB, ...)` import suitcase (`subclass_import_suitcase`), then `edit locations > 1` — the first sibling that forgets silently drops the capability at runtime while `NRA` or tests stay green. Every proposed fix must answer: **"Does adding the next case/stage/sidecar take `edit locations = 1`?"**
   - Audit capability reach and 0-caller "suitcase" capabilities in ~0.2s with `nra query adoption-matrix ROOT --consumers PATH --capabilities "*Capability,*Policy,*Mixin,*Controller"`.
   - Before a fix that adds a profiler, cache, envelope or any always-on mechanism to one consumer, ask who already has it and how: `nra query adoption-matrix ROOT --consumer-entry LABEL=MODULE.py ... --capabilities GLOBS [--hops 2] [--html out.html]`. Each cell says whether the consumer `declares` the class, `inherits` it, reaches it in `N hop`, wires it `by hand`, or lacks it. The `INHERITED BY SOME, WIRED BY HAND BY OTHERS` section is the restated wiring: construct-by-hand in one consumer of a class another consumer gets from its MRO. A fix that lands in one consumer's module shows up here as one more `by hand` cell; the owner fix makes the row read `inherits` across.
   - Before writing any new function or method returning a domain type (`LayerProgram`, `StageContext`, etc.), run `nra query producers TypeName ROOT` to inspect every existing parametric factory and consumer adoption pattern (`--diff-base` gates new 0-caller capability methods, duplicate consumer factories, and `BOUND-4` `format_then_parse` string roundtrips directly).
   - Hoist shared capability mixins onto the owning base atomically (proving C3 MRO, cycle freedom, same-file declaration order, and stripping redundant leaf bases + imports) with `nra codemod hoist-base BASE_FILE BaseClass CAP_FILE CapabilityMixin --apply`.
   - When fixing `threaded_absence`, check first whether all callers already pass non-optional `T` (narrow `T | None` -> `T`) or pass literal `None` (split into two non-optional methods) before introducing a held/absent family.

1. **Count first.** `python -m nominal_refactor_advisor PKG --count-member-awareness
   [--json]` lists, per family (foreign modules such as
   `ast`, declared `ForeignFamily`/`ForeignAdapter` families, enums), every consumer
   that tests two or more members **on the same subject**, grouped by member set,
   and which of them bypass an owner that already exists. Largest bypassing group
   first. Tests on `x` and `x.value` are a structural path, not a case branch,
   and do not count. Then run the full scan (`--json`, budget 600, `complete`, zero
   omitted): its restated-fact detectors (string dispatch on a kind, attribute by
   name, exact key sets, foreign absence probes, forwarding facades, legacy paths,
   dead modules) each report the fact restated, the owner that should hold it and the
   factoring; a finding whose recipe names an operation is fixable now, the rest are
   the codemod backlog. They are findings, never "leads": a restated fact is slop by
   definition, and only its fix can be unproved.
2. **Pick the owner shape** for the top group:
   - consumers only ask *which nodes are in the set* → a `ForeignFamily`
     (`foreign_family.py`, e.g. `FunctionDefinition`): `within(nodes)` is the
     one type test;
   - consumers ask the members *different questions* → a `ForeignAdapter` family
     (e.g. `AssignmentStatement`): one adapter per foreign class keyed on
     `adapts`, `decoded(node)` is the one type test, siblings keep only
     irreducible differences. A null member (`adapts = object`) replaces
     `None` checks at call sites. When the old owner is a bag of static
     projection methods (e.g. the deleted `AstExpressionProjection`), name the
     family's properties after its methods: concept `static_projection_adapter`
     then rewrites every `Projector.question(x)` to `Family.decoded(x).question`
     and the bag is deleted;
   - our own enum read as cases outside the enum → a class family on the enum's
     owner.
   Never a one-element `within((x,))` or one-member set: that is a disguised
   predicate.
3. **Fold through the goal search, never by hand.** Each fold ships as detector
   + operation + recipe + concept. Dry run, then apply:
   `python -m nominal_refactor_advisor PKG --codemod-refactor-goal CONCEPT
   --codemod-goal-detector DETECTOR --codemod-apply --json`.
   `CONCEPT` is the concept key (class name minus `Concept`, snake case: e.g.
   `foreign_family_routing`, `foreign_adapter_bind_chain`). The fold must prove
   each site (e.g. AST-equality of each arm's expression to the adapter
   property's body) and name the input any site it cannot prove still needs;
   each such site is the next widening, not a reason to hand-edit.
4. **CI is the behaviour proof.** Commit the applied diff alone, with the command,
   wall time and stop reason in the message. Re-run the census: the group must
   shrink.
5. **Every refactor also improves NRA.** A script you needed becomes an NRA
   command, a dodge an agent used becomes a detector, a site that needed more
   input becomes a proved widening, two near-copies you touched collapse
   into a shared base. A refactor that leaves the tool unchanged left the next
   one just as expensive.

Verify subagent work from the diff and by re-running the command yourself; a
report is a claim.

## Running a sweep: what the agent-comms sweep taught (2026-11-11)

- **Fill the plan, simulate once, apply once.** Compose every plan with
  `--codemod-compose-sequence A.json B.json …` and simulate the whole sequence
  from the branch head. A simulate per slice is the incremental loop. Inside
  that one simulate, a record whose `needs` names `operation` is the only
  evidence that an operation is missing. Every synthesis record carries
  `needs`, typed by who supplies it: `owner_pick` (a picker, in
  `--codemod-owner-picks`), `source_change` (the target code, changed before
  the move), `proof` and `operation` (NRA itself), `untyped` (a check whose
  reason is still free text: type it). Group one scan by `needs` and supply
  each kind in one pass.
- **`needs_operation` does not mean no operation.** Before calling something a
  gap, grep the registered operations and the ones nothing constructs.
  `CreateMixinOperation` + `ComposeExistingClassOperation` was the
  extract-new-base that people kept asking for, and
  `KeywordizeConstructionOperation` existed for a whole night with no
  synthesis branch that built it. Sort rejections by their stated reason
  first. The reason names the real gap.
- **Authored plans are not blocked by the unproved horizon.** Only synthesized
  one-shot export is. When the planner cannot prove a decision, author it with
  existing operations (`patch_target`, `insert_before_target`,
  `compose_existing_class`) and let each operation's preflight prove its site.
  A hand edit is worse than an authored op, never better.
- **Select by declaration in plans that chain.** Synthesized recipes select by
  `target_id` from the scan that made them, and those ids go stale once an
  earlier plan rewrites the file. Use `file_path` + `target_qualname`, or
  regenerate from a scan of the tree the plan will run on.
- **A stage that deletes members says what each class keeps.** Deleting a
  class's only member with `patch_target` leaves an empty body, and parse
  validation refuses it. `compose_existing` writes `pass` (or keeps the
  docstring) on its own. When deleting an override, put the new parent first
  in the base list so every deleted member still resolves to the same winner.
- **Scan with every consumer.** `dead_module` and `dissolve_module` only see
  the scan. Pass `--context-root` for each sibling repository that imports the
  package (agent-comms: Toad) before deleting a module. Scan from the
  repository root so `[project.scripts]` counts.
- **Check which NRA you are running.** Installing the target package into the
  NRA venv can replace an editable NRA with the target's pinned wheel. After
  any `uv pip install`, print `nominal_refactor_advisor.__file__`.
- **Results travel; caches and checkout-bound `authority_id`s do not.** Finding ids hash detector, pattern,
  summary and evidence, not the engine build — so picks posted as JSON match across agents. Synthesized plan `authority_id`s, however, hash the absolute `file_path` (`codemod_runtime.py:AuthorityClaimSourceIndexResolver`), so never synthesize a plan on one checkout path and `--codemod-apply` it on another (even rewriting `file_path` strings in JSON fails preflight). Always synthesize directly against the target worktree path, and `git grep "^class NAME"` every new class name before submitting a pick.
- **Carve monoliths and cut import cycles BEFORE synthesizing ownership/decoding folds (2026-12-06).**
  Run `RelocateSymbolClosureToNewModuleOperation` (zero `TIME-3` shims, rewrites external callers; use `ExtractSymbolClosureToNewModuleOperation` only when intentionally preserving public re-exports), `package_move --package-destination-table`, and `hidden_import_cut`/`promote_guarded_import` first, then synthesize and apply the ownership/decoding folds on the post-carve tree in the same overhaul PR. Carving first avoids stale `target_id`/`authority_id` hashes AND breaks monolith-induced module cycles that otherwise block `semantic_mirror_without_descent` and `hidden_import_cycle` folds. Keep new package `__init__.py` files thin so pure-stdlib callers importing a lightweight submodule don't pull in heavy deps (`torch`, `datasets`, `formbridge`); NRA's `SourceModuleImportGraph.introduced_external_roots` guards `mapping_read_decode` automatically, not hand-written `__init__.py` re-exports.
- **Watch `--codemod-synthesize-plan` vs `--codemod-apply` `include_tests` parity (`cli.py:2466-2487`).**
  `--codemod-synthesize-plan` defaults `include_tests=False`, while `--codemod-apply` forces `include_tests=True` (`exact_recipe_execution`) so class/field rewrites don't silently break `test_*.py`. When a synthesized batch contains carrier/field moves (`replace_fields_with_carrier`) and `test_*.py` has unannotated attribute reads, either synthesize with `--include-tests` or filter those recipes before applying the batch.
- **Do not pass `--no-structural-overlap` during full synthesis** (use it only for fast `--diff-base` self-dogfood runs). Cache defaults to `<target_repo>/.nra_cache`; use `--no-cache` for final apply and closure checks, and delete `.nra_cache` before committing.
- **A string that must fail by name stays a string.** Evidence that a class
  does not exist yet (`ClassDeclared("Name")`) cannot be written as a
  reference. Every other string standing in for a type is slop, and is work
  for this plan.

## Start with worked transformations

Read [theory → evidence → migration](references/theory-to-workflow.md) for the
shared Paper 1 anchor: intended answers govern the relation, the agent performs
the investigation and design reasoning, and NRA checks supported source/proof
obligations. The guide includes a worked #60 settings-and-capabilities migration.

Use the [anti-pattern → owned-structure cookbook](references/pattern-cookbook.md)
for concrete declaration, ABC, shared-algorithm, registration, MI and state moves.
For a complete executable trajectory, read the
[action-dispatch batching example](references/action-batch.md): it uses the existing
DSL, includes a new-case maintenance experiment and tests changed-source rejection.
The example is an authored exact-fixture migration, not automatic async extraction.
For a current source-backed string-dispatch lead and a full migration-closure
receipt, read [string dispatch → whole plan](references/source-backed-dispatch-planning.md).
The lead preserves intervening unmatched guards and has no executable recipe.
For cheap long-condition and repeated-literal-roster leads, and the way to
turn clustered source questions into one admitted multistage trajectory, read
[heuristic leads → trajectory](references/heuristic-to-trajectory.md).

## Establish the actual source and contracts

Resolve the requested checkout, branch, dirty work and Python import location
before using examples or cached results. Multiple NRA worktrees and installed
versions can coexist. Do not silently analyze one and apply to another.

Use the current NRA checkout as the API authority:

- `docs/source/api/getting_started.rst`: CLI, ordered plans and insertion rules.
- `docs/source/api/codemod_catalog.rst`: declaration-generated operation catalog.
- `docs/source/api/public_api.rst`: shared proof and execution contracts.
- `docs/source/development/nominal_architecture_playbook.rst`: architectural reasoning.
- `nominal_refactor_advisor/codemod_runtime.py`: recipes, plans and ordered stages.
- `nominal_refactor_advisor/codemod_architecture_guards.py`: guards.
- `nominal_refactor_advisor/codemod.py`: public Python exports.

Inspect `python -m nominal_refactor_advisor --help` in the intended environment.
Discover operations through their registered declarations and generated catalog;
selected source/registrations outrank stale catalog prose. Do not maintain a
second operation inventory in this skill. Read the applicable
operation's constructor, preflight and proof scope before adapting a recipe.

## Aggressive Execution Protocol: use NRA's `action_frontier`, never hedge or defer

**Every restated fact is slop (Paper 1 §1, Corollary 4.10).** Never hedge with "tradeoffs", "it depends", "prefer composition", "provisional `R*`", "exploratory plan", or "asking for explicit decision authority" on slop you can already see in source. If a theorem or finding does not apply at a site, name the single failing hypothesis in one sentence; otherwise execute now.

Run one synthesis scan and drain its `synthesis_report.action_frontier` in strict order:

1. **Apply every proved codemod immediately (`ready_to_apply_count > 0`)**:
   ```bash
   python -m nominal_refactor_advisor PKG --codemod-synthesize-plan --codemod-apply --json
   ```
   Never hand-edit sites NRA already has a proved recipe for.
2. **Drain `owner_pick` in one pass (`owner_picks_count > 0`)**:
   ```bash
   python -m nominal_refactor_advisor PKG --codemod-synthesize-plan --emit-owner-picks-template picks.json --json
   ```
   Review and fill the class/method names and one-line docstrings in `picks.json` (set `"owner": null` with a concrete `"because"` only when a site has a named counterexample), then apply every pick in one shot:
   ```bash
   python -m nominal_refactor_advisor PKG --codemod-synthesize-plan --codemod-owner-picks picks.json --codemod-apply --json
   ```
3. **Widen NRA on `proof` / `operation` / `untyped` (`nra_backlog_count > 0`)**:
   A missing operation, overly narrow proof, or bare `ValueError` refusal (`untyped`) is work in **NRA**, not a reason to hand-nibble around the tool (Paper 1 Corollary 6.2). Use the failing site as the fixture, build/widen the NRA proof or operation, verify live `--codemod-apply` on a clean clone, merge it, and apply across the target repo in one batch.
4. **Land `source_change` as one coherent overhaul (`source_overhaul_count > 0`)**:
   Declare the owning ABC, `DeclaredFamily`, or multiple-inheritance capability once, migrate every consumer, and delete every restated branch, helper/forwarder, compatibility shim, alias, and silent fallback in **one** overhaul. Never salami-slice into 5 micro-PRs, never leave "legacy" paths beside their replacement, and never keep dead code "for safety".

### Banned deferral patterns (catch and delete on sight)

| RLHF flinch | Why it is wrong | Do this instead |
|---|---|---|
| "Write a provisional `R*` receipt / exploratory plan and ask for approval" | Committee ceremony; zero lines of slop deleted | Trace the owner in Python, commit to the clean family, execute and prove live |
| "Keep the old helper/alias for backwards compatibility" | Creates a second writable copy (Paper 1 Thm 4.7, TIME-1/TIME-3) | Migrate every caller in the same change and delete the old path outright |
| "Prefer composition / a parent class feels heavier" | Leaves at least `d_down > 0` pairs outside at every crossing (Paper 1 Thm 4.6, Cor 4.12) | Inherit the parent / compose mixins via multiple inheritance |
| "Ship a small Wave 1 nibble first" | Leaves two mechanisms live in the tree so the next edit copies the old one | Fold the whole defect class in one coherent overhaul |
| "NRA said `needs_input` / `source_change`, so I'm blocked" | `needs_input` names *who* acts next (`NeededInput.supplied_by`), not a stop sign | Follow `synthesis_report.action_frontier.next_steps` in order |

### Evidence bar (trace + real object probe + real run)

Prove every refactor without writing throwaway unit-test ceremony:
- **Trace** the declaration, MRO, and every consumer in Python (`cls.__mro__`, `cls.__subclasses__()`, `DeclaredFamily.members_with(...)`).
- **Verify** the rewritten tree directly (`py_compile`, parallel baseline-vs-post-apply subprocess `importlib.import_module` via `ThreadPoolExecutor(max_workers=8)` in the target repo's venv confirming `0` new import regressions against a clean base checkout, `ruff check --select F821`, zero relative imports, and focused live Python object probes exercising the rewritten paths on real objects).
- **Rescan** with NRA `--no-cache --raw-findings` after `--codemod-apply` and confirm `0` remaining findings on every rewritten target.

Only stop and ask the user when a genuinely irreconcilable external/product contract choice cannot be decided from source, runtime behavior, or git history — and even then, state your concrete default and why.

## Engine gaps found during the sweep (2026-11-11, evening)

1. **Narrowed composition moves (852ca705).** `candidates_touching` rebuilt
   three repo-wide indexes per virtual snapshot to look up ~3 classes. Now
   ClassUseIndex resolves references lazily by terminal name, overlaps start
   from the asked classes' own holders, and inheriting pairs start from the
   classes inheriting their identities. 93.9 → 84.0 s on the 30-pick goal,
   identical JSON report. Also fixed a latent bug: the cached and uncached
   paths filtered verdicts by different keys, so a ComposeExisting verdict
   owned by a third class came or went depending on cache state.

2. **Every refused recipe in one run (b29c899b).** `require_clean` now raises
   `CodemodPlanPreflightError` with every failed report, and `edit_batch_for_recipes`
   collects each recipe's refusal instead of stopping at the first. A 5-recipe
   batch with 4 refusals went from 4 runs to 1.

3. **Stored-row refusal (752f143a).** Deleting a class or enum member that a
   stored record's field can hold (classes below `durable-bases`) refuses,
   naming the field. Prevents the CHECK constraint failure that broke install
   88e245f7.

4. **Module-level alias binding (9c4559a6).** `sb = source_bindings_module`
   followed transitively is now a binding of the source module. Its reads get
   rewritten; its assignment is not a use.

5. **Silent no-op refusal (eb339dbc).** `remove_import_names` with
   scope=RUNTIME on a name bound under `if TYPE_CHECKING:` now refuses
   instead of producing zero edits and preflighting as passed.

6. **Guard blank lines (abe5641d).** An emptied guard block goes through
   `for_statement_span`, absorbing its separator lines.

7. **Package-init cycle edges (0ce90a1d).** The import graph now includes
   ancestor package edges: importing `a.b.c` triggers `a` and `a.b` through
   `known_import_targets`, and `import_would_create_cycle` checks every
   triggered module. The importing module itself is excluded (a package init
   importing from its own submodules is normal Python). Without this,
   `promote_guarded_import` approved 107 promotions on openhcs where 14 failed
   at runtime through package-init cycles.

8. **TypeCheckerSession-per-method (99cbdf5d).** `InlineForwarderOperation`
   spawned a fresh mypy session per forwarded method's string-name check.
   4 findings × ~3 sessions/method = ~12 sessions, explaining the 10 GB /
   8 minute forwarder_inline goal. Now builds one session at the top and
   threads it through `answering_calls()` and `_MethodNameStrings.require_none()`.
   20 inline_forwarder tests pass in 31.56 s.

9. **Trajectory search collision (874c54b3, f76a3b8e).** Five bare
   `ValueError`s on the simulation path escaped the trajectory search's
   `PhysicalSourceEditConflictError` catch block and crashed the run:
   same-span-different-source and overlapping spans in
   `replacements_in_span`, plus "both edited and carried", "read different
   texts" and "overlap at offset" in `TextFileChange.rewrites` /
   `TextFileEdit.folded`. The line-span counterpart at
   `_coalesced_group:729` already raised the typed error; these five
   were the oversight.

10. **Scoped class reads (2026-11-16).** Class references resolved every name
    through the module's import aliases, so `from pkg import Point as P` inside
    a function made `P(...)` no read of `Point`, and the keyword-only guard let
    a positional construction behind a local import break at runtime (the
    agent-comms P39 batch, 13 failures). `ScopedImportBindings` now answers what
    an inner scope's own imports bind, and the resolver asks
    `ModuleNodeIndex.binder_of` first: a scope's own import names the class, its
    own parameter or local names none. Check: probe a module whose only import
    of the class sits inside a function.

11. **Member rename (2026-11-16).** `rename_class_member` (target the class, `member_name`, `new_name`) renames a method, property, field or enum member across its family's declarations, `super()` reads and every read typed to the family by `AnsweredMethod`'s receiver typing; it names what it needs (untyped receiver, MRO collision, a string read, an unseen dataclass construction, a stored record) instead of editing.
