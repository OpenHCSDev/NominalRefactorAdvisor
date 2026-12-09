"""A child Python process that imports this same copy of the package.

Under `nra --from CHECKOUT` or an editable checkout, the package this process imported is not the
installed one, and a child started from `sys.executable` would import the installed copy. The type
error build, the heavy-run server and the cache sweep each start such a child; each used to work
out the package's directory and the environment for it itself.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar


class PackageChild:
    """Where this package copy is imported from, and the environment that makes a child import it."""

    parent: ClassVar[Path] = Path(__file__).resolve().parents[1]

    @classmethod
    def environment(cls) -> dict[str, str]:
        """This process's environment with this package copy first on `PYTHONPATH`."""

        inherited = os.environ.get("PYTHONPATH")
        search_path = os.pathsep.join((str(cls.parent), *filter(None, (inherited,))))
        return {**os.environ, "PYTHONPATH": search_path}
