from typing import ClassVar
class DispatchReceiver:
    receiver: ClassVar[str]
    decorators: ClassVar[tuple[str, ...]] = ()
