from __future__ import annotations
import inspect
import re
from typing import ClassVar, Self

def snake_case(name: str) -> str: return re.sub('(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', '_', name).lower()

class Family:
    _declared: ClassVar[list[type[Family]]]
    _affix: ClassVar[str]
    family_name: ClassVar[str]
    def __init_subclass__(cls, *, root: bool=False, affix: str='', name: str | None=None, abstract: bool=False, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if root:
            cls._declared = []
            cls._affix = affix
            return
        if abstract: return
        cls.family_name = name or snake_case(cls.__name__.removesuffix(cls._affix))
        cls._declared.append(cls)
    @classmethod
    def _named(cls) -> dict[str, type[Family]]:
        named: dict[str, type[Family]] = {}
        for member in cls._declared:
            if not (isinstance(member, type) and inspect.isabstract(member)) and (clash := named.setdefault(member.family_name, member)) is not member:
                raise TypeError(f'{member.__name__} and {clash.__name__} both claim the name {member.family_name!r}')
        return named
    @classmethod
    def _matches(cls, member: object) -> bool: return issubclass(member, cls) if isinstance(member, type) else isinstance(member, cls)
    @classmethod
    def members(cls) -> tuple[type[Self], ...]: return tuple((member for member in cls._named().values() if cls._matches(member)))
    @classmethod
    def members_with(cls, capability: type) -> tuple[type[Self], ...]: return tuple((member for member in cls.members() if (issubclass(member, capability) if isinstance(member, type) else isinstance(member, capability))))
    @classmethod
    def declared_position(cls) -> int: return tuple(cls._named().values()).index(cls)
    @classmethod
    def decode(cls, name: str) -> type[Self]:
        if (member := cls._named().get(name)) is None or not cls._matches(member): raise LookupError(f'{cls.__name__} has no member named {name!r}')
        return member
