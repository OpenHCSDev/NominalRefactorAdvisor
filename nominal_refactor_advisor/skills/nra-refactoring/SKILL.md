---
name: nra-refactoring
description: "Use NominalRefactorAdvisor (`nra-mcp`, `nra query`, `nra codemod`, `nra --diff-base --class-complete`) BEFORE `read` or `grep` whenever exploring, debugging, tracing, editing, or refactoring any Python codebase: warm `<10 ms` MCP & sub-second cached static compiler queries, 9 proof-checked repo-wide codemod verbs, and class-complete pre-merge gates."
---

# NRA: Inspect, Refactor, and Gate Python Codebases

## The 4-Step Everyday Loop (use NRA before `read_file` or `grep`)

Do **not** slice 2,000-line files or run `git grep` chains to guess MROs, callers, field writers, or import leaks. NRA is a **cached static Python compiler** (`<10 ms` warm via `nra-mcp` stdio server, `0.2s` warm CLI, **zero** runtime `torch`/Qt import tax) and a **proof-checked repo-wide codemod engine**.

### 1. Inspect structure first (`nra-mcp` or batch `nra query`)
Prefer the warm MCP tools (`nra_query`, `nra_query_batch`, `nra_codemod` via `nra-mcp` on `PATH`) when attached; otherwise batch multiple targets in one CLI call:
```bash
# Before your first edit to a file: see every class's MRO, sibling-duplicated methods & MRO-1 peers
nra query file-context path/to/file.py [ROOT]

# C3 MRO, override owners, MRO dataclass fields, and all subclasses (batchable)
nra query mro BaseA BaseB [ROOT]

# Exact file:line, signature, lexical deps, receiver-typed callers, installed external bases & inline source
nra query symbol Class.method DeclaredFamily.member_named [ROOT] --source --include-tests

# Cross-repo declarations, writes & reads filtered by static receiver type
nra query field declared_name [ROOT] --receiver ChatRole

# Dict literals, frozensets & colliding sibling families restating a family's keys
nra query family-keys ChatRole [ROOT]

# Graph, third-party leaks, loop hotspots, producers, adoption skew & monolith carving slices
nra query deps pkg.mod [ROOT]
nra query external-deps --pkg torch [ROOT]
nra query calls item,tolist,cpu [ROOT] --in pkg/stages --in-loop
nra query producers LayerProgram [ROOT]
nra query adoption-matrix pkg/ --consumers pkg/stages/ --capabilities "*Capability,*Policy,*Mixin"
nra query slice pkg/monolith.py
```
Pass `--include-tests` to include `tests/` / `test_*.py` and `--json` for structured output. Reserve `python -c` for live runtime values / dynamic `__subclasses__()` and `git grep` strictly for string literals, comments, and non-Python files.

### 2. Refactor repo-wide with proof-checked codemods (dry-run by default; add `--apply`, zero `TIME-3` shims)
Never hand-rewrite 40 call sites or leave backwards-compatibility re-export aliases:
```bash
# Carve & Move (cross-repo safe, acyclic, zero shims)
nra codemod extract SRC DST --roots Sym1,Sym2 [--stop BaseSym] [--apply]
nra codemod move SRC DST [--apply]
nra codemod move-package SRC_DIR DST_DIR [--apply]
nra codemod dissolve SRC [--successor PATH] [--apply]

# Rename & Structural AST Rewrite
nra codemod rename-member FILE ClassName old_name new_name [--apply]
nra codemod rename-param FILE func_or_Cls.method old new [--annotation T] [--add-import "from m import T"] [--apply]
nra codemod replace-pattern '$X = time.perf_counter()' '$X = PassClock.stopwatch()' --paths pkg/ [--bound-from 'time.perf_counter()'] [--apply]

# Hoist & Collapse
nra codemod hoist-base BASE_FILE BaseClass CAP_FILE CapabilityMixin [--apply]
nra codemod introduce-param-object FILE func_name NewClass [--base Base] [--apply]
```
For multi-stage carves/moves across one shared parse snapshot (zero `/tmp/*.json` plan files), compose in native Python:
```python
from nominal_refactor_advisor.codemod import (
    extract_symbol_closure_operation,
    relocate_module_operation,
    relocate_package_operations,
    run_codemod,
)
run_codemod([
    extract_symbol_closure_operation("pkg/big.py", "pkg/wire.py", ("WireCodec",), stop_at=("Base",)),
    relocate_module_operation("pkg/wire.py", "pkg/sub/wire.py"),
], paths=".", apply=True)
```
For automatic ownership/decoding/mixin folds:
```bash
nra PKG --codemod-synthesize-plan --codemod-apply
```

### 3. Gate every diff & zero whole defect classes (no salami-slicing)
```bash
# Pre-merge gate: requires NEW: 0 AND 0 package survivors for every pattern class you touched
nra [PATH ...] --diff-base origin/main --fail-on-new --class-complete

# Standalone whole-class zero gate (escape hatch: --class-complete-allow PATTERN:file:line)
nra PATH ... --class P37,P24 --expect-zero

# Full cached raw findings (<0.5s warm via compact cache — do NOT pass --no-cache routinely)
nra PATH ... --raw-findings
nra PATH ... --raw-findings --json
```
`--diff-base` automatically prints `FAMILY CONTEXT` and `TOUCHED-SYMBOL EXISTING` for every class/symbol you touch so you never silently paste copy #20 onto an existing family.

### 4. Design to two laws (Paper 1 Thm 4.6, Thm 4.14, Cor 6.2)
1. **Collapse `m × n -> m + n`:** consumers never test `isinstance`, `match` class patterns, or kind strings outside the boundary decoder (`ForeignFamily.within`, `ForeignAdapter.decoded`, `DeclaredFamily`, `FieldCodec`, `MroDispatch`).
2. **Hoist to `edit locations = 1`:** if adding the next stage/case requires remembering a leaf mixin (`partial_sibling_capability_inheritance`), repeating a sibling method (`sibling_method_duplication`), or adding to an import suitcase, hoist onto the owning base (`nra codemod hoist-base`) so adding the next case takes **one** class declaration.

## Execution Discipline & Action Frontier

Drain `nra PKG --codemod-synthesize-plan --json` (`synthesis_report.action_frontier`) in strict order:
1. **`ready_to_apply_count > 0`:** run `--codemod-apply` immediately; never hand-edit sites NRA already proves.
2. **`owner_picks_count > 0`:** emit `--emit-owner-picks-template picks.json`, fill class/method names once, apply with `--codemod-owner-picks picks.json --codemod-apply`.
3. **`nra_backlog_count > 0` (`proof` / `operation` / `untyped`):** fix or widen NRA directly (or post a 5-line repro to `#nra` / `@nra-forge` immediately instead of routing around the tool).
4. **`source_overhaul_count > 0`:** declare the owning ABC / `DeclaredFamily` / MI capability once, migrate every caller, and delete every copy/shim in **one** coherent overhaul PR.

### Operational Gotchas
- **Carve monoliths before synthesizing folds:** run `extract`/`move`/`move-package` first so monolith-induced cycles break and synthesized `authority_id`s don't go stale.
- **Keep package `__init__.py` thin:** avoid eager imports that drag heavy deps (`torch`, `PySide6`) into lightweight callers (`nra query external-deps` proves it).
- **Scan with sibling consumers:** pass `--context-root` for sibling repos importing the package before `dissolve` or deleting a module.
- **Verify without unit-test ceremony:** trace via `nra query` / Python MRO -> `py_compile` + cold import check + live object probes -> `nra [PATH ...] --diff-base origin/main --fail-on-new --class-complete`.
- **Check active NRA install after `uv pip install`:** print `nominal_refactor_advisor.__file__` to ensure you didn't overwrite the current runtime with a stale wheel.
- **Never hedge or keep shims:** no `TIME-3` re-exports, no "legacy" copies, no Wave 1–5 salami-slicing, no `--no-cache` unless debugging cache corruption.

## Deep References
- [Theory → evidence → migration](references/theory-to-workflow.md)
- [Anti-pattern → owned-structure cookbook](references/pattern-cookbook.md)
- [Action-dispatch batching example](references/action-batch.md)
- [String dispatch → whole plan](references/source-backed-dispatch-planning.md)
- [Heuristic leads → trajectory](references/heuristic-to-trajectory.md)
- API & operation catalog authority in NRA checkout: `docs/source/api/getting_started.rst`, `docs/source/api/codemod_catalog.rst`, `nominal_refactor_advisor/codemod.py`.
