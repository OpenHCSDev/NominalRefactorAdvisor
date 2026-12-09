"""The classes the interpreter has created below a class."""

from __future__ import annotations

from collections.abc import Iterator


def runtime_subclasses(root: type) -> Iterator[type]:
    """Every class below `root` that exists in this process, depth first. Only
    classes whose modules are already imported exist yet."""

    subclass: type
    for subclass in root.__subclasses__():
        yield subclass
        yield from runtime_subclasses(subclass)
