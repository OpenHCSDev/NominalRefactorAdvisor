# Native function input observation — constructor work 51787

This is an input-observation checkpoint in draft PR1112, not generated-initializer admission.

## Product change

`NativePythonFunctionSource` continues to own physical source/code matching. Its new `inputs` observation retains the actual code object, positional-default storage, keyword-default storage and the existing `NativeParameterDefault` associations. The source cache does not acquire mutable-default state.

`NativePythonFunctionInputs.require_current` checks storage/code identity and parameter-to-value identity. It does not call default values' equality methods. Keyword dictionary insertion order is irrelevant: the same associations in a different order remain valid. Replacing the dictionary, even with the same associations, invalidates the retained storage observation.

Native call binding revalidates the observation after the existing shared binder and argument inspection. Dataclass factory closure validation retains one observation across its checks. Two hand-written default-selection loops are deleted; both consumers select through `default_for`. The unused `python_defaults` alias is replaced by the consumed `python_inputs` projection, with no compatibility alias.

Global/builtin lookup retains its existing separate owner. A default change does not by itself invalidate a global/builtin binding proof.

## Executed controls

Artifacts remain under the owning checkout's `.verification/` directory.

- `probe_dataclass_builder_defaults_51787.py` runs the actual baseline and changed dataclass applications. Changing only `_FuncBuilder.add_fn.__kwdefaults__['unconditional_add']` replaces the explicit keyword initializer with the generated positional initializer. The old keyword raises `TypeError`; the generated constructor runs and produces7.
- Retained inputs reject that in-place reassociation and reject replacement of the keyword-default dictionary. A fresh observation sees the changed value. Reversing the same dictionary's insertion order preserves the observation and the actual baseline application.
- Restoring the original storage/associations makes the current observation valid again. **That is not a no-mutation-history or earlier-cut proof.**
- `probe_native_body_lookup_cut_51787.py` exercises the original field-query fixture, helper/global reads, builtin fallback, rebound global rejection and changed-code rejection. Generated namespace and constructor ABI admission remain OPEN.
- An additional real `@dataclass(kw_only=True)` fixture exercises the factory path and the native shared-binding guard. The original fixture is not edited.

Final retained outputs use the published NRA runtime interpreter `runtimes/6fa18eb15b294cb982107f34f8e4558d/bin/python` with `PYTHONPATH="$PWD"`. The earlier main-checkout venv invocations lacked `mypy`, `ruff` and `psutil`; their failed logs remain, and establish no product verdict.

Focused cold mypy for `native_call.py` (`--follow-imports=silent --ignore-missing-imports --no-incremental`) reports15 errors before and the same15 diagnostic messages after. Ruff reports the same8 findings. Comparison: `dataclass-51787-entry-inputs-with-ruff-comparison.json`. These are bounded comparisons, **not native NEW0 or whole-head qualification**.

## Remaining obligations

This observation supplies no original activation cut, created local frame, closure-cell contents, helper-body completion, emitted-source/code birth, generated class-member installation, availability, lifetime or noninterference. The physical compiler still rejects a generated `<string>` initializer as a physical-source function.

`SourceFunctionActivationABC` and `SourceFunctionEntry` still require a genuine source-created callee. No native helper is disguised as one. Binding-proof owns the shared captured-entry namespace factoring; this checkpoint does not edit that seam. The next join must establish an actual initial-native-function activation using those shared owners before constructor keyword callers can be admitted.
