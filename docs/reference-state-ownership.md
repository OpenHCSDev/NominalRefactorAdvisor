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

## Constructor/main reconciliation

Code checkpoint `f7711b85` joins main `e86bd315`, including constructor merge `73073748`. Six central constructor/activation/signature classes are AST-identical to main. Current initializer hook checks, canonical import store, availability conditions and `callee_prefix` protocol remain intact.

The same eight program/reference/native-preview records match the qualified parent exactly; all previews still refuse. The namespace application still matches all 13 retained fetch/reachability records, including empty/malformed controls. Focused three-source mypy is **17 → 14, introduced0**, comparing separate physical main/join source contexts (all 21 differing Python files authenticated before each compiler process). Five-source Ruff is **15 → 15, introduced0**. No heavyweight audit was submitted.

Joined receipts: `.verification/reference-state-joined-f7711b85/`, `dynamic-fetch-joined-f7711b85/`, `reconcile-typing-f7711b85/`, `reconcile-ruff-f7711b85.json`, and `reconcile-constructor-model-e86bd315.log`. These checks do not certify a complete repository audit or successful ScopeSettings rename.

## Exact-313 review repair (Forge49322)

`AnsweredMethod.answered_uses` now validates the complete ordinary/native collection once. A root-node index retains each use's identity, including distinct uses of the same node; each distinct answer root is walked once instead of walking every pair. `ParameterMethodCalls` delegates the combined collection to that owner. `RenamedMember` retains its separate policy allowing nested name-only reads, with the compatible collection signature. Exact native declarations are indexed through the existing `UniqueIdentityIndexAuthority`: missing targets and duplicate rows, including repeated identical declaration objects, remain unproved. There is no per-target full declaration rescan.

`CompactEvaluatedCallableReferenceUse` owns its required `CompactValueUse` operand and overrides the existing `require_value_production` hook. Plain callable references retain lexical/unproved resolution without an operand field. The target family captures the appropriate reference member directly; no optional operand handoff or downstream reference-type decision remains. `SourceExecutionKernel` requests production validation through the reference. Its original source-node identity and position checks are AST-identical to 313. The six constructor/signature/activation classes above remain AST-identical to main, and constructor730 remains an ancestor.

Bounded local-source qualification against 313, using the pinned ef90 interpreter (not installed-product qualification):

- The original eight complete application/reference/native-preview records remain equal; **all eight previews still refuse**. All 13 namespace-fetch/reachability records, empty arguments and both malformed exceptions remain unchanged.
- A fresh real nested-call program executes0; its read-only native parameter-rename preview reaches the shared nesting refusal without changing source.
- The actual seven-shape callable-input program executes0. Required operand ownership, canonical node identity and receiver-before-argument order hold. Copied operands, plain references, malformed value-read wrappers and raw expressions all refuse; this does not establish invocation/activation or successful rename.
- Actual five-primary-source mypy **122 → 122, introduced0**; Ruff **91 → 91, introduced0**. These primaries are `product_flow.py`, `source_execution.py` and the three reference/rename files. Every differing Python file was physically in its declared baseline/candidate state and hash-checked before/after separate compiler processes. Neither checker is globally clean.
- Requested source/field/MRO queries pass before and after. Final `evaluated_use` query shows only its required declaration and two reads in the evaluated-reference member, none downstream.

Receipts under the owned checkout's `.verification/`: `review-49322-eight/`, `review-49322-thirteen/`, `review-49322-nested/`, `review-49322-callable-matrix/`, `review-49322-typing/`, `review-49322-source-manifest.json`, `review-49322-source-auth.log` and `review-49322-final-*-query.log`. Original joined/historical evidence remains intact. No full audit, consumer write, UNKNOWN replay, current ScopeSettings acceptance, historical import-ambiguity repair or public NEW0 follows from this review repair.

## Adjacent target-family repair (Forge49788)

The two fixes above remain intact. The adjacent `uses_runtime_class_lookup` flag is now removed, rather than re-encoded as another field or downstream type test. `CurrentClassMemberMethodReference` owns the shared four-field member data, candidate projection and common member-resolution dispatch. Its AST factory constructs either `InstanceMemberMethodReference` or `RuntimeClassMemberMethodReference` once.

The instance member composes `LexicalCallableInput` and owns its lexical member path. The runtime-class member inherits evaluated capture from `CompactCallTargetReference`, has no lexical path, and selects a runtime-only obligation through the existing target/resolver protocol. That obligation checks the existing lexical-binding authority for shadowed `type` and then uses the same shared member lookup. No capture-provider forwarding alias, flag shim, resolver class or downstream `isinstance` was added. Ordinary `CurrentClassMethodReference` explicitly retains the lexical capture role.

Bounded comparison against a090:

- A real member-call program executes0 in both physical source states. Four complete semantic records, including the shadowed-`type` native signature refusal, match exactly. The ordinary instance-member call in the same shadowed scope remains separate from runtime-class lookup. Selected nominal metadata is not native invocation/activation admission.
- Original eight complete reference/native-preview records and all13 namespace records remain unchanged; **all eight previews still refuse**. Empty/malformed controls remain intact. The seven-shape real callable program also executes0, preserving required operand/node identity, receiver-before-argument order and malformed-capture refusals.
- Focused two-primary-source mypy **55 → 55, introduced0**, Ruff **44 → 44, introduced0**, in separate authenticated physical a090/candidate contexts. Primaries are `product_flow.py` and `product_flow_authority.py`; neither checker is globally clean. Both committed source blobs match the qualified candidate hashes.
- Actual MRO queries confirm lexical versus evaluated capture inheritance with only the four shared fields. The source query shows construction at the AST boundary. Six constructor/signature/activation class ASTs still equal reconciled main; original callee identity/position checks and constructor730 remain intact.

Receipts: owned `.verification/review-49788-{member,eight,thirteen,callable-matrix,typing}/`, `review-49788-source-manifest.json`, `review-49788-source-auth.log`, and `review-49788-*-query.log`. This adjacent repair adds no full audit, consumer mutation, successful ScopeSettings rename, import-ambiguity repair, public NEW0 or installation claim.
