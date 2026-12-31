# Transplant a focused change into a frozen-source working copy

A textual patch can match the wrong sibling's identical method. Select the
qualified declaration in the destination snapshot instead. This recipe uses the
existing `PatchTargetOperation`; it does not replay an earlier operation or copy
an entire changed module over unrelated peer work.

## Keep the archive and qualification copy separate

Retain the immutable source archive and its manifest unchanged. Make a new,
owned qualification copy. Include the actual readers needed by the operation;
a small requested edit does not prove a small native proof domain. Do not edit
a peer's checkout or a tree held by an uncertain operation.

The maintained [example](../docs/examples/qualified_target_patch.py) selects
`TerminalOutput.mode` in the supplied copied file. In its application fixture,
`StreamingOutput.mode` has the same old `return "stream"` text, and a separate
`StreamingOutput.peer_work` carries an unrelated change. Only the selected
property becomes `return "terminal"`.

```python
from nominal_refactor_advisor.codemod import run_codemod, snapshot_from_paths

# build_patch is defined by the linked maintained example.
operation = build_patch("/owned/qualification/outputs.py")
snapshot = snapshot_from_paths("/owned/qualification", auto_context=False)
preview = run_codemod(
    operation,
    snapshot=snapshot,
    auto_context=False,
    apply=False,
)
print(preview.unified_diff())
# Read the selected owner's diff and every reported proof obligation first.
result = run_codemod(
    operation,
    snapshot=snapshot,
    auto_context=False,
    apply=True,
)
```

The qualified name is relative to the copied file, not a line number in the
source branch. The replacement is exact text **inside that selected target**.
`SourceTextReplacement` requires exactly one match there; it does not search for
another matching sibling when the selected text is absent. Decorator edits need
the operation's explicit decorator-region policy; the example changes only the
property getter's body.

## Evidence to retain

- The engine source/revision, immutable archive identity, copied input manifest,
  selected file and qualified declaration, and the operation itself.
- Preview with no writes; actual public application; unchanged archive bytes.
- Exact unchanged bytes outside the selected region, including sibling methods
  and unrelated peer declarations. Checking only that the replacement appears
  somewhere is insufficient.
- A fresh consumer process using the qualification copy. For the example it
  reads both properties and the unrelated method, rather than merely importing
  the changed file.

This is an intentional behavior change. Target selection and a successful
consumer do not certify arbitrary transplantation, compiled Qt behavior, class
creation, constructor activation, or a production-wide read set. Missing native
proof stays open; a clean textual apply is not a class-ownership receipt.
