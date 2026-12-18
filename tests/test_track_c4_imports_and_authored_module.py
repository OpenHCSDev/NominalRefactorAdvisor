from __future__ import annotations

import pytest

from nominal_refactor_advisor.codemod import (
    CodemodSourceSnapshot,
    CreateAuthoredModuleOperation,
    NormalizeRelativeImportsOperation,
    PromoteLocalImportsOperation,
    RefactorRecipe,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.needed_input import NeedsInput


def _rewrites_by_path(sim) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    for rw in sim.simulation.rewrites:
        out.setdefault(rw.file_path, []).append(rw.replacement_source)
    return {k: "\n".join(v) for k, v in out.items()}


def test_promote_local_imports_promotes_external_and_blocks_in_repo_cycle_85215() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/client.py": """class LaunchPlan:
    def resolve(self) -> str:
        from external_cache.paths import get_cache_file_path
        return get_cache_file_path()
""",
        }
    )
    op = PromoteLocalImportsOperation(target=SourceRewriteTarget(file_path="pkg/client.py"))
    sim = RefactorRecipe(recipe_id="test-85215-ext", operations=(op,)).simulate(snap)
    updated = _rewrites_by_path(sim)["pkg/client.py"]
    assert "from external_cache.paths import get_cache_file_path" in updated
    lines = [line for line in updated.splitlines() if "from external_cache.paths import get_cache_file_path" in line]
    assert lines == ["from external_cache.paths import get_cache_file_path"]

    snap_cycle = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/a.py": """def make():
    from pkg.b import B
    return B()
""",
            "pkg/b.py": """from pkg.a import make

class B:
    pass
""",
        }
    )
    op_cycle = PromoteLocalImportsOperation(target=SourceRewriteTarget(file_path="pkg/a.py"))
    with pytest.raises((ValueError, NeedsInput)):
        RefactorRecipe(recipe_id="test-85215-cycle", operations=(op_cycle,)).simulate(snap_cycle)


def test_normalize_relative_imports_rewrites_all_relative_imports_85978() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/sub/__init__.py": "",
            "pkg/sub/helpers.py": "HELPER = 1\n",
            "pkg/common.py": "COMMON = 2\n",
            "pkg/sub/workspace.py": """from .helpers import HELPER as H
from ..common import (
    COMMON,
)

def value() -> int:
    return H + COMMON
""",
        }
    )
    op = NormalizeRelativeImportsOperation(target=SourceRewriteTarget(file_path="pkg/sub/workspace.py"))
    sim = RefactorRecipe(recipe_id="test-85978", operations=(op,)).simulate(snap)
    updated = _rewrites_by_path(sim)["pkg/sub/workspace.py"]
    assert "from pkg.sub.helpers import HELPER as H" in updated
    assert "from pkg.common import (" in updated
    assert "from ." not in updated


def test_create_authored_module_validates_package_home_and_creates_module_86428() -> None:
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/labels/__init__.py": "",
            "pkg/labels/domain.py": "class ObjectLabelDomain:\n    pass\n",
        }
    )
    op = CreateAuthoredModuleOperation(
        target=SourceRewriteTarget(file_path="pkg/labels/object_instances.py"),
        package_home="pkg.labels",
        source_provenance="86428: dedicated object instance key domain owner",
        source='"""Object instance key domain."""\n\nclass ObjectInstanceKey:\n    pass\n',
    )
    sim = RefactorRecipe(recipe_id="test-86428", operations=(op,)).simulate(snap)
    created_paths = {rw.file_path: rw.replacement_source for rw in sim.simulation.rewrites}
    assert "pkg/labels/object_instances.py" in created_paths
    assert "class ObjectInstanceKey:" in created_paths["pkg/labels/object_instances.py"]

    op_bad = CreateAuthoredModuleOperation(
        target=SourceRewriteTarget(file_path="pkg/nonexistent/foo.py"),
        package_home="pkg.nonexistent",
        source="X = 1\n",
    )
    with pytest.raises(NeedsInput, match="not an admitted package"):
        RefactorRecipe(recipe_id="test-86428-bad", operations=(op_bad,)).simulate(snap)
