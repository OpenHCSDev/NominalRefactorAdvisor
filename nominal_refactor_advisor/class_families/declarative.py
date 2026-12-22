"""Declarative class and dataclass factories natively indexed by `class_symbols.py`."""
from __future__ import annotations
import dataclasses
import sys
import types
from collections.abc import Iterable, Mapping
from typing import ClassVar, get_origin

def _is_classvar_annotation(annotation: object) -> bool:
    if annotation is ClassVar or get_origin(annotation) is ClassVar: return True
    if isinstance(annotation, str):
        stripped = annotation.strip()
        return stripped == 'ClassVar' or stripped.startswith(('ClassVar[', 'typing.ClassVar[', 'typing.ClassVar'))
    return False

def declare_record(name: str, fields: Iterable[str | tuple[str, object] | tuple[str, object, object]]=(), *, _bases: tuple[type, ...]=(), frozen: bool=True, slots: bool=False, kw_only: bool=False, order: bool=False, eq: bool=True, repr: bool=True, namespace: Mapping[str, object] | None=None, module: str | None=None) -> type:
    """Declare a dataclass record with caller module identity preserved for pickling and typing."""
    caller = sys._getframe(1)
    ns: dict[str, object] = dict(namespace) if namespace is not None else {}
    dc_fields: list[str | tuple[str, object] | tuple[str, object, object]] = []
    classvar_anns: dict[str, object] = {}
    for entry in fields:
        if isinstance(entry, tuple) and len(entry) >= 2 and _is_classvar_annotation(entry[1]):
            fname, ftype = entry[0], entry[1]
            classvar_anns[fname] = ftype
            dc_fields.append((fname, ClassVar, entry[2]) if len(entry) >= 3 else (fname, ClassVar))
        else: dc_fields.append(entry)
    cls = dataclasses.make_dataclass(name, dc_fields, bases=_bases, frozen=frozen, slots=slots, kw_only=kw_only, order=order, eq=eq, repr=repr, namespace=ns or None, module=module if module is not None else caller.f_globals['__name__'])
    if classvar_anns:
        anns = dict(getattr(cls, '__annotations__', {}))
        anns.update(classvar_anns)
        cls.__annotations__ = anns
    cls._declared_source_location = (caller.f_code.co_filename, caller.f_lineno)
    return cls

def declare_member(name: str, _bases: tuple[type, ...]=(), *, _kwds: Mapping[str, object] | None=None, _module: str | None=None, _annotations: Mapping[str, object] | None=None, **attrs: object) -> type:
    """Declare a nominal class member with caller module identity preserved."""
    caller = sys._getframe(1)
    mod = _module if _module is not None else caller.f_globals['__name__']
    def _populate(ns: dict[str, object]) -> None:
        ns['__module__'] = mod
        if _annotations is not None: ns['__annotations__'] = dict(_annotations)
        ns.update(attrs)
    cls = types.new_class(name, _bases, dict(_kwds) if _kwds is not None else None, _populate)
    cls._declared_source_location = (caller.f_code.co_filename, caller.f_lineno)
    return cls
