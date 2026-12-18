from __future__ import annotations

CONSTRUCTOR_DATACLASS_PROJECTOR = ("python_introspect.dataclass_projection", "construct_dataclass_projection")
DATACLASS_PROJECTOR_CALL_NAMES = frozenset({"project_dataclass", CONSTRUCTOR_DATACLASS_PROJECTOR[1]})
