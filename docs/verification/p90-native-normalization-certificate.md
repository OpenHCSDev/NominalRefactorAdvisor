# P90: native normalization certificate, not an enum interpreter

The native backend now certifies simultaneous changes to an admitted ordinary
root type's copied namespace: removed names, inserted native-None names, and
names whose generated values remain unproved. These independent sets can all
be nonempty (the real equality-method class exercises this). They are not
exclusive entry variants or a new runtime dictionary identity.

The CPython backend retains all previous admission: exact dictionary-copy
capability, Unicode keys, inert member types, module field, and rejection of
layout/cell effects. Its default backend still refuses normalization. Only the
ordinary object-root, undecorated source owner consumes the certificate.

That owner builds an immutable **evidence view** from the original copied value
captures, removes certified names, and applies certified None/unproved changes.
Unmodified values retain their actual capture identity; there is no default
branch that interprets a future enum case as copied. Membership and member
lookup read that evidence mapping directly. The original canonical storage
owner, current-cut retention, mutation replay and closure checks are unchanged.
No generated wrapper/getset value is invented or invoked. Reusing an unresolved
capture in the analyzer's cached evidence view cannot establish runtime identity;
the real root controls explicitly assert even self-comparison remains unproved.

All original plain/equality/explicit-layout-name/new/class-method/init cases and
inherited-layout/cell/decoration/module-fallback refusals remain. Their oracle is
the actual compiled Python class dictionary, not a generated static twin. The
existing init-function case also checks the copied capture is the original one.
All nine controls pass; thirteen-file paired mypy is188→159/introduced0 and
all thirteen Ruff inventories remain unchanged. Qualification output is retained
separately in `.verification/p90-audit-repair/normalization-certificate-qualification.log`.

This addresses the original enum-interpretation lead without reversing the
native/capture dependency or adding a type-case callback dispatcher. At this checkpoint, two original
transport/lifetime identity joins remained unchanged pending coordination.
Their subsequent coordinated owner repair is documented in
`p90-transport-owner-join.md`. Original08e1's
NEW108 remains visible. No changed-source native verdict or migration/generated
runtime acceptance is inferred here.
