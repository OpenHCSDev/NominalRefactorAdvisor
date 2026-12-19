from __future__ import annotations

import gc

from nominal_refactor_advisor import (
    class_index,
    declared_receivers,
    implementation_identity,
    typeshed_stubs,
)
from nominal_refactor_advisor.refactors import (
    class_attribute_reads,
    module_move_registration_wiring,
)
from nominal_refactor_advisor.resident_store import ResidentRepoStore


def test_dependency_graph_is_shed_by_trim_post_job_while_module_names_stay_cached() -> None:
    ResidentRepoStore.trim_post_job()
    names_before = implementation_identity.declaration_implementation_module_names(
        (ResidentRepoStore,)
    )
    assert "nominal_refactor_advisor.resident_store" in names_before

    graph = implementation_identity._dependency_graph(
        frozenset({"nominal_refactor_advisor"})
    )
    assert graph is not None
    assert implementation_identity._dependency_graph.cache_info().currsize >= 1
    del graph

    ResidentRepoStore.trim_post_job()
    gc.collect()
    assert implementation_identity._dependency_graph.cache_info().currsize == 0
    assert (
        implementation_identity.declaration_implementation_module_names(
            (ResidentRepoStore,)
        )
        == names_before
    )


def test_heavy_process_caches_are_bounded_and_sheddable() -> None:
    caches = (
        implementation_identity._dependency_graph,
        class_index._stub,
        class_index._import_aliases_map,
        class_index._stub_aliases_map,
        class_index._lazy_getattr_aliases,
        declared_receivers.stub_projection,
        class_attribute_reads.of,
        module_move_registration_wiring._installed_module_node,
    )
    for fn in caches:
        assert fn.cache_info().maxsize is not None

    assert typeshed_stubs.InstalledStubRoot.decoded.cache_info().maxsize is not None
