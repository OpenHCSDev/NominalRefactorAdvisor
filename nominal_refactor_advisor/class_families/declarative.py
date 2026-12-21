"""Declarative class and dataclass factories natively indexed by `class_symbols.py`."""
from __future__ import annotations

import dataclasses
import sys
import types
from collections.abc import Iterable, Mapping


def declare_record(
    name: str,
    fields: Iterable[str | tuple[str, object] | tuple[str, object, object]] = (),
    *,
    _bases: tuple[type, ...] = (),
    frozen: bool = True,
    slots: bool = False,
    kw_only: bool = False,
    order: bool = False,
    eq: bool = True,
    namespace: Mapping[str, object] | None = None,
    module: str | None = None,
) -> type:
    """Declare a dataclass record with caller module identity preserved for pickling and typing."""
    caller = sys._getframe(1)
    mod = module if module is not None else caller.f_globals["__name__"]
    cls = dataclasses.make_dataclass(
        name,
        fields,
        bases=_bases,
        frozen=frozen,
        slots=slots,
        kw_only=kw_only,
        order=order,
        eq=eq,
        namespace=dict(namespace) if namespace is not None else None,
        module=mod,
    )
    cls._declared_source_location = (caller.f_code.co_filename, caller.f_lineno)
    return cls


def declare_member(
    name: str,
    _bases: tuple[type, ...] = (),
    *,
    _kwds: Mapping[str, object] | None = None,
    _module: str | None = None,
    **attrs: object,
) -> type:
    """Declare a nominal class member with caller module identity preserved."""
    caller = sys._getframe(1)
    mod = _module if _module is not None else caller.f_globals["__name__"]

    def _populate(ns: dict[str, object]) -> None:
        ns["__module__"] = mod
        ns.update(attrs)

    cls = types.new_class(name, _bases, dict(_kwds) if _kwds is not None else None, _populate)
    cls._declared_source_location = (caller.f_code.co_filename, caller.f_lineno)
    return cls
