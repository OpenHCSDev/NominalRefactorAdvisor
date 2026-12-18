"""Text report capabilities, independent of JSON serialization."""

from abc import ABC, abstractmethod
from collections.abc import Sequence


class LineReport(ABC):
    """A report section supplies its complete display lines."""

    __slots__ = ()

    @abstractmethod
    def format_lines(self) -> Sequence[str]: ...


class HeadlineReport(ABC):
    """A report item supplies a one-line description."""

    __slots__ = ()

    @abstractmethod
    def headline(self) -> str: ...
