"""NRA's own family root, the one NRA's pyproject declares for CasesFamily.

An enum member was an object carrying its wire value; folded, each member is a
class. ``CaseMeta`` is the type of those classes, so it declares the value they
carry, and boundaries dispatch on it instead of on builtin ``type``.
"""

from __future__ import annotations

from abc import ABC, ABCMeta
from typing import ClassVar, Self, cast

from nominal_refactor_advisor.json_reports import JsonMappingKey


class CaseMeta(ABCMeta, JsonMappingKey):
    """The metaclass of folded case classes: each of its classes carries a value."""

    value: str
    _cases_by_value: dict[object, type[Case]]

    def __init__(
        cls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, object],
        /,
        **kwargs: object,
    ) -> None:
        super().__init__(name, bases, namespace, **kwargs)
        cls._cases_by_value = {}
        declared_value = namespace.get("value")
        if declared_value is None:
            return
        for ancestor in cls.__mro__[1:]:
            if ancestor.__dict__.get("_is_case_root"):
                break
            cases_by_value = ancestor.__dict__.get("_cases_by_value")
            if cases_by_value is None:
                continue
            existing = cases_by_value.get(declared_value)
            if existing is not None and existing is not cls:
                raise TypeError(
                    f"{cls.__qualname__} and {existing.__qualname__} both claim "
                    f"case value {declared_value!r} on {ancestor.__qualname__}"
                )
            cases_by_value[declared_value] = cast("type[Case]", cls)
            cases_by_value[cls] = cast("type[Case]", cls)

    def project_json_value(self, projection: object) -> str:
        del projection
        return self.value

    def project_json_key(self) -> str:
        return self.value


class Case(ABC, metaclass=CaseMeta):
    """Root of a folded family; each concrete subclass is one case."""

    _is_case_root: ClassVar[bool] = True
    _cases_by_value: ClassVar[dict[object, type[Case]]]

    @classmethod
    def of(cls, value: object) -> type[Self]:
        """The case ``value`` decodes to, as the enum call it replaces decoded it:
        a case decodes to itself, a value to the case carrying it."""

        try:
            found = cls._cases_by_value.get(value)
        except TypeError:
            found = None
        if found is not None:
            return cast("type[Self]", found)
        raise ValueError(f"{value!r} is not a {cls.__name__} value")
