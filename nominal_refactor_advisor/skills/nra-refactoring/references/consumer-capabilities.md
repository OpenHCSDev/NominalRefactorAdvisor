# Use the current query, capture and extraction capabilities

Read the running build's `nra query --help` and `nra codemod --help` for its registered verbs. This guide describes source capabilities and their evidence limits; check the installed build separately before attributing them to a live runtime.

## Query only what the question needs

Start with the [query recipes](../SKILL.md#understand-code-before-you-read-or-grep-it). A file root limits reference coverage to that file; it is useful for inspecting a known declaration, not proving repository-wide caller coverage. Nested functions use lexical paths. For inherited factory candidates, select the original method with `mro --method` and keep its constructor binding unproved until the separate binding authority closes it.

Member access views now select requested members before receiver inference. Reference lookup indexes original occurrences once and selects exact/dotted descendants without expanding each occurrence into ancestor copies. Consumers keep using the same query verbs: do not add their own receiver-inference pass, rescan every target ancestor, or reinterpret indexed occurrences as complete runtime callers. These demand-index changes do not eliminate a cold source compilation or certify arbitrary query latency.

Native query integrations reuse `RepositoryQueryIndex.module_parsed_source(module_name)` for its authenticated parsed source and `module_product_flow_contexts(module_name)` for demand-indexed original contexts. Use the original method's module/context when examining an inherited body, not a synthesized descendant method or another parse per class. The [factory and field evidence limits](../SKILL.md#understand-code-before-you-read-or-grep-it) still apply.

### Identify a cold load before calling it a cache miss

Elapsed CLI notices go to stderr; keep stdout intact when consuming JSON. Their scope and limits are described in the [query introduction](../SKILL.md#nra-understand-change-and-check-python-without-reading-it-line-by-line). Use `--timing` for actual load/cache observations. Cache-read notices count record lookups and their elapsed read time, separately from the number of summaries needing compilation. A lookup is not a miss or a compilation; zero compilations does not mean zero cache-read work.

Module cache identity includes source digest, import/package identity, reader roots, producer revision and interpreter identity. Interpreter identity uses resolved executable, resolved prefix and Python version; producer identity includes the builder's transitive source closure. Identical target bytes alone do not imply the same cache address after a runtime or producer change.

When reporting suspected reuse failure, retain the exact command/root, loaded provider path and code revision, resolved interpreter/prefix/version, and the original timing/cache output for both observations. A mutable launcher path or a later runtime observation cannot reconstruct an earlier invocation's identity. Do not launch an unrelated whole-tree compile merely to fill that historical gap.

## Observe the installed build, not a neighboring checkout

An integrating application can use the shared installed-runtime provider:

```python
from nominal_refactor_advisor.runtime_observation import observe

observed = observe(ObservationRecord)
```

`ObservationRecord` is the caller's own constructor accepting keyword arguments `repository`, `revision` and `prefix` (`pathlib.Path`). `observe` reads the running runtime manifest and checks that the runtime provider itself was imported from that runtime. Run it inside the intended installed NRA environment. Importing provider code from a source checkout is not an installed-build observation and fails that check rather than borrowing a nearby manifest.

This API supplies build identity, not application acceptance, operation completion or worker reaping. Record those outcomes from their actual owners; do not infer them from a manifest revision.

## Keep report boundaries, readers and import namespaces distinct

Use the [read-path controls](../SKILL.md#select-read-paths-keep-proof-coverage-separate) to choose report paths and context. The submitted capture retains the primary reader alongside explicit context readers. Duplicate lexical root spellings normalize; nested readers remain because a parent's Git roster can omit a submodule. Distinct symlink spellings are not collapsed into one source identity.

Checkout-relative cache addresses retain reader slots, and cache identity retains nested-root geometry. This makes overlapping reader addresses reversible without treating a parent directory as the nested repository's file inventory.

`snapshot_from_paths` also retains declared child readers beneath the selected analysis roots when a parent Git roster omits them. It does not use an enclosing admission reader to widen a selected file into its whole repository. Selected source files, broader native admission capture and Python package identity remain separate questions.

These are source-selection/capture/cache guarantees, not proof of a destination's Python import name. After a cross-root `move`/`extract`, inspect the rewritten consumer imports against the destination's declared package roots. A preview containing a filesystem prefix such as `external.kernel.src.kernel...` where the package is `kernel...` is not an accepted namespace migration. Retain that preview without applying it and report the exact root/layout/command to the namespace owner. Adding the primary root a second time is not a general workaround.

## Interpret method-promotion evidence

Method promotion reports the original qualified method, file and line alongside each missing requirement. Read those requirements separately rather than treating every failure as a `super()` problem.

`direct_namespace_sensitive_method` is selected by the method's dunder spelling, independently of its body. Moving `__init__` changes the directly declared class namespace and can change generated constructors even when the moved body is a constant assignment. That namespace/generated-member obligation needs its own proof; a short body or a same-module destination does not discharge it.

`super_reference` and `class_cell_reference` instead concern the binding, current class cell and receiver/MRO lookup. Source-level composed ancestry is not a certificate for current runtime cell contents or MRO. Preserve unsupported cases as OPEN; do not whitelist `__init__`, invent a class-cell premise, or infer extraction acceptance from the improved diagnostic. The namespace and runtime obligations remain independent.

## Copy returned tuple elements into declared owners

The SDK exposes `CopyReturnedTupleElementsOperation` and `CopyProjectedReturnedTupleElementsOperation` from `nominal_refactor_advisor.codemod`. There is no new CLI verb implied by those class names. Use the running catalog/help for the available operation surface.

Build the extraction as explicit source stages:

1. Declare the destination functions/methods with the receiving signatures the consumer actually uses. Each destination must end in the explicit placeholder `return ...`.
2. Select the original function with `SourceRewriteTarget`, its exact `return_line`, and one ordered, distinct destination per element of a nonempty literal tuple. Use `CopyReturnedTupleElementsOperation` when the original binding roles already fit. Source and destinations must be in the same module and have the same coroutine function kind; runtime tuple unpacking and original class-scope dependencies need additional evidence and are not guessed.
3. If reads must change, use `CopyProjectedReturnedTupleElementsOperation` with explicit `projections` targeting that original function. Its destinations must share the same declared argument frame. `ProjectFunctionLocalExpressionOperation` selects authored local-expression substitution; strict parameter-access projections retain their separate checks. Do not add a fake carrier argument to receiving methods to make an old expression appear bound.
4. Rebuild the aggregate from the extracted owners using the actual consumer's intended order and domain inputs. Run later selectors against earlier projected output with the [staged batching API](batching.md); a sequence of operations reindexes each stage.

The operations reject changes to unchanged parameter/global binding roles, accidental destination capture, implicit cross-owner receiver substitution, duplicate destinations and occupied/nonterminal placeholders. Equal names do not establish equal receivers. Keep unsupported class-cell or binding cases OPEN rather than converting them into source-only assurances.

Authored projection is not arbitrary effect equivalence. The qualified four-child consumer retained its existing `build_commands(self, ctx)` signature, but rows-provider evaluations changed **1 → 2**. Inspect and admit evaluation count/order, mutable state and later configuration reads separately. Extracted source shape does not infer artifact dependencies, phase membership, PBT behavior, training acceptance or domain metadata.

Review the complete native patch, then exercise the actual consumer. A matching source result, a native apply, installed availability and successful domain execution are separate receipts. Preserve original failures and recover uncertain operations by their existing IDs; never replay UNKNOWN work as a documentation check.
