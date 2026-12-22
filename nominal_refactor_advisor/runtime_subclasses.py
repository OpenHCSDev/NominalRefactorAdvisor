from __future__ import annotations
from collections.abc import Iterator

def runtime_subclasses(root: type) -> Iterator[type]:
    subclass: type
    for subclass in root.__subclasses__():
        yield subclass
        yield from runtime_subclasses(subclass)
