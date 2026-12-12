# P90 direct-slot native-entry owner

Tracing the existing slot query revealed a concrete bypass, independently reproduced against exact31149a2e's archived product package: direct query returned '__qualname__'='Owner' even though the actual native created class dictionary has NO '__qualname__' key. This was copy-birth state misreported as current native-entry state. Baseline and repaired-candidate controls both EXIT0 with asserted distinct package origins and the same real fixture; repaired candidate refuses unproved constructor state. No mocked authority or consumer input.

Underlying owner: CapturedSlotQuery.resolve obtains fallback entry contents through CapturedReferenceEffects.entry_contents, which previously always supplied CapturedEntryContents. Checking only NamespaceMemberInventory.require_closed did not guard direct kernel slot queries from interpreting the dictionary's copy-birth entries as current native-entry state.

NamespaceEvidenceABC now owns entry_contents(kernel,prefix), defaulting to the identical supplied-entry view. CapturedReferenceEffects delegates there. SourceClassDictionaryBirth overrides that owner to require its admitted current-state availability before exposing a native-entry view. No consumer subtype switch, generated namespace shim, inference/admission change, or alteration to ordinary namespace defaults.

Actual expanded birth control includes direct kernel._namespace_resolution('__init__') and requires the same construction-effects refusal as inventory and native-current-contents queries. Native/source controls EXIT0; three-module fresh mypy157/157 introduced0, Ruff native_compilation28/28, source_execution41/41,captured_reference5/5 introduced0; existing tool exits1. Qualification driver0; hashes retained in qualified-hashes.json. Baseline31149a2e; no structural native NEW0.

Earlier raw-class decorator argument transport is still not implemented: the current retention adapter requires the original definition available. No guard removed and no module frame relabeled as method/decorator activation.

Read-only upstream CPythonv3.14.8 Objects/typeobject.c was fetched separately into ../p90-construction-source/ for the next determining native-law trace. Its source is supporting evidence, not an executing-binary identity or source-activation receipt. Post-copy pipeline includes type_new_get_slots/type_new_slots BEFORE set_tp_dict, followed by type_new_set_attrs, PyType_Ready, slot dispatch fixup, __set_name__ and __init_subclass__. Therefore a flat copy law is not the constructor-state law.
