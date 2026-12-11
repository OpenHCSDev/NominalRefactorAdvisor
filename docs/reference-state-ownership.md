# Member-reference state ownership

`MethodReference` represents an uncalled read; `CalledMethodReference` retains its original immediate `ast.Call`. `at_attribute` decides that state at the existing indexed-parent boundary, requiring the parent call's function to be the same attribute node. Keyword relevance, signature relevance, invocation syntax and answering belong to those states.

The parameter consumer receives only raw call syntax. It still requires the original native destination/signature binding before constructing `MethodCall`. Uncalled and unattached super reads still refuse. No invocation, activation or retention follows from the reference state.

Super-reference policy now collects eagerly into the existing receiver list. Generic member operations keep their family policy; parameter rename retains every super-shaped read, including outside-family references, until native binding answers it. There is no optional-field callback trampoline, presence wrapper or delayed iterator.

## Bounded qualification

Against parent `fcf0c3a77c4afeabe05d10af546bf7f7b5e3d513`:

- Eight actual Python programs execute successfully before and after. Complete reference-policy and native-preview records match exactly, including keyword/splat, descendant, explicit/outside-family super, custom-MRO and uncalled cases.
- **All eight native rename previews still refuse**, with unchanged complete diagnostics. This preserves boundaries; it is not successful rename qualification.
- Actual three-source child mypy: **14 → 14, introduced0**. Ruff: **9 → 9, introduced0**. Neither is globally clean.
- Full source copies, hashes, application outputs and errors are retained under the owned checkout's `.verification/reference-state-native-v2/`, `reference-state-typing-v1/` and `reference-state-ruff-v1.json`.

Current archived ScopeSettings still declares `parents`. Current archived Core already declares `_tag_names`, so the old `_tag_set` selector is stale there. Neither source inspection nor this refactor establishes ScopeSettings admission, resolves historical ambiguous imports, or provides public self-diff NEW0.
