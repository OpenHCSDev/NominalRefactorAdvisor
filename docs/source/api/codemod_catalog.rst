Codemod Operation Catalogue
===========================

This reference is generated from the registered ``RefactorRecipeOperation``
declarations. Each entry exposes its Python constructor, operation key,
implementation path, inheritance and source proof scope.

The operator supplies the semantic decision and operation parameters. Preflight
checks the required source relations. Sequence simulation resolves each stage
against the preceding stage's projected source; projected findings can then
supply an executable continuation.

See :doc:`getting_started` for running plans and :doc:`public_api` for the shared
proof and execution contracts.

.. rubric:: Selecting deletion operations

``DeleteTargetOperation`` with a ``SourceRewriteTarget`` removes a whole
selected top-level declaration, including a decorated class. This is a native
Python operation; the CLI's ``delete-member`` selects a class member, not a
top-level declaration. ``PatchTargetOperation`` edits part of a selected target
and is not the whole-declaration deletion operation. Use the constructors and
proof scopes generated below rather than manually calculating decorator spans.
Preview the selected operation against the complete supplied source context;
whole-declaration selection is not proof that deleting its effects is valid.

.. contents:: Operations
   :local:
   :depth: 1

.. include:: _generated/codemod_catalog.rst
