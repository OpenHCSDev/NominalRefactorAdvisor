from __future__ import annotations
from functools import cache
import sys
from typing import NamedTuple, Self

class PythonVersion(NamedTuple):
    major: int
    minor: int
    @classmethod
    @cache
    def running(cls) -> Self: return cls(sys.version_info.major, sys.version_info.minor)

class CompilerIdentity(NamedTuple):
    implementation: str
    version: PythonVersion
    @classmethod
    @cache
    def running(cls) -> Self: return cls(sys.implementation.name, PythonVersion.running())

class InterpreterBuild(NamedTuple):
    implementation: str
    version: str
    @classmethod
    @cache
    def running(cls) -> Self: return cls(sys.implementation.name, sys.version)
