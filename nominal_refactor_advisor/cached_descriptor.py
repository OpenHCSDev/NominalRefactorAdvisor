"""Current-source certificate for the standard library's cached descriptor."""

from __future__ import annotations

import ast
import functools
from types import FunctionType

from nominal_refactor_advisor.native_declarations import (
    NativeDeclaration,
    OwnerIndependentMethodDecorator,
)


class CachedPropertyDescriptor(OwnerIndependentMethodDecorator):
    """A fresh descriptor stores only its function and its installed member name.

    Installation does not read or write the declaring class. Attribute lookup
    still invokes the same descriptor implementation with the same instance and
    final instance type; moving the declaration does not replace the cache.
    """

    native_declarations = (NativeDeclaration(functools.cached_property),)

    @classmethod
    def require_current_source(cls) -> None:
        (declaration,) = cls.native_declarations
        descriptor = declaration.declaration
        if descriptor is not functools.cached_property or type(descriptor) is not type:
            raise ValueError("Cached descriptor binding differs from its declaration")
        if type.__getattribute__(descriptor, "__mro__") != (descriptor, object):
            raise ValueError("Cached descriptor has a nonstandard class order")
        for name, primitive in (
            ("__new__", object.__new__),
            ("__getattribute__", object.__getattribute__),
            ("__setattr__", object.__setattr__),
            ("__delattr__", object.__delattr__),
        ):
            if type.__getattribute__(descriptor, name) is not primitive:
                raise ValueError(f"Cached descriptor changes {name}")
        namespace = vars(descriptor)
        if "__del__" in namespace:
            raise ValueError("Cached descriptor has a finalizer")
        for name in ("func", "attrname"):
            if name in namespace:
                raise ValueError(f"Cached descriptor changes instance field {name}")
        for name in ("__doc__", "__module__"):
            if type(namespace[name]) not in (str, type(None)):
                raise ValueError(f"Cached descriptor intercepts metadata field {name}")
        initializer = type.__getattribute__(descriptor, "__init__")
        installer = type.__getattribute__(descriptor, "__set_name__")
        if type(initializer) is not FunctionType or type(installer) is not FunctionType:
            raise ValueError("Cached descriptor needs exact source methods")
        cls._require_initializer(NativeDeclaration(initializer).node)
        cls._require_installation(NativeDeclaration(installer).node)

    @classmethod
    def _require_initializer(cls, node: ast.AST) -> None:
        match node:
            case ast.FunctionDef(
                decorator_list=[],
                args=ast.arguments(
                    posonlyargs=[], args=[ast.arg(arg=receiver), ast.arg(arg=function)],
                    kwonlyargs=[], defaults=[], kw_defaults=[], vararg=None, kwarg=None,
                ),
                body=[
                    ast.Assign(targets=[ast.Attribute(value=ast.Name(id=first), attr="func")], value=ast.Name(id=argument)),
                    ast.Assign(targets=[ast.Attribute(value=ast.Name(id=second), attr="attrname")], value=ast.Constant(value=None)),
                    ast.Assign(targets=[ast.Attribute(value=ast.Name(id=third), attr="__doc__")], value=ast.Attribute(value=ast.Name(id=doc_function), attr="__doc__")),
                    *remaining,
                ],
            ) if (first, second, third) == (receiver,) * 3 and (argument, doc_function) == (function,) * 2:
                # Older CPython releases do not copy __module__. Both forms only
                # read stored metadata on the freshly created source function.
                if not remaining:
                    return
                match remaining:
                    case [ast.Assign(
                        targets=[ast.Attribute(value=ast.Name(id=module_receiver), attr="__module__")],
                        value=ast.Attribute(value=ast.Name(id=module_function), attr="__module__"),
                    )] if module_receiver == receiver and module_function == function:
                        return
        raise ValueError("Cached descriptor initialization differs from its source contract")

    @classmethod
    def _require_installation(cls, node: ast.AST) -> None:
        match node:
            case ast.FunctionDef(
                decorator_list=[],
                args=ast.arguments(
                    posonlyargs=[], args=[ast.arg(arg=receiver), ast.arg(arg=owner), ast.arg(arg=name)],
                    kwonlyargs=[], defaults=[], kw_defaults=[], vararg=None, kwarg=None,
                ),
                body=[ast.If(
                    test=ast.Compare(
                        left=ast.Attribute(value=ast.Name(id=read_receiver), attr="attrname"),
                        ops=[ast.Is()], comparators=[ast.Constant(value=None)],
                    ),
                    body=[ast.Assign(
                        targets=[ast.Attribute(value=ast.Name(id=write_receiver), attr="attrname")],
                        value=ast.Name(id=installed_name),
                    )],
                    orelse=_,
                )],
            ) if read_receiver == write_receiver == receiver and installed_name == name and owner not in (receiver, name):
                # A fresh descriptor's initializer set attrname to None. Only
                # this branch executes, and it writes solely the descriptor.
                return
        raise ValueError("Cached descriptor installation differs from its source contract")
