from abc import ABC, abstractmethod
from collections.abc import Sequence

class LineReport(ABC):
    __slots__ = ()
    @abstractmethod
    def format_lines(self) -> Sequence[str]: ...

class HeadlineReport(ABC):
    __slots__ = ()
    @abstractmethod
    def headline(self) -> str: ...
