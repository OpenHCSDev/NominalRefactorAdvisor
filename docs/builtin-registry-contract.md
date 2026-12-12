# Builtin-call registry contract

`BuiltinCall.__registry__` is installed by `AutoRegisterMeta` and belongs to the builtin-call family. Its declaration describes the existing mapping from `(callee spelling, positional arity)` to a `BuiltinCall` subclass. `BuiltinCallName` is a string enum; decoded AST names are ordinary strings. No new dictionary, initialization, alias, cast or ignored diagnostic is needed.

Post-PR1000 retained CI reported per-file mypy growth `0 → 2` in `builtin_calls.py`. A focused run on merged `4d83da86` reproduced exactly the two `attr-defined` errors at the decoder's membership/index reads. Declaring the actual family-owned class variable removes both: **2 → 0** with the CI language/checking flags, imports checked silently, pinned01e Python. This is a one-file comparison, not a rerun or passing certificate for the full CI growth gate.

The original real builtin program executes0 before/after. All 13 complete decoder records, nine registry entries and dataclass instance fields match exactly. AST comparison confirms the only source change is an uninitialized `ClassVar` declaration: every method and registration configuration is unchanged. Ruff remains **1 → 1**, introduced0 (existing `UP035`). No unit suite or full audit was run.

Owned evidence: `.verification/ci-builtin-{baseline,candidate}.log`, `ci-builtin-application/{baseline,candidate}/records.json`, `ci-builtin-ruff-{baseline,candidate}.json`. Historical CI failures remain failures. This declaration proves no builtin binding, import effects, activation, ScopeSettings rename, historical module-identity repair, public NEW0 or installed acceptance.
