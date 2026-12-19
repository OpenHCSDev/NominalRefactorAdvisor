from __future__ import annotations

from collections import Counter
from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_stale_references import StaleReferences


def _write(tmp_path: Path, rel: str, code: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def test_helper_bound_and_direct_untyped_init_member_provenance_99461(tmp_path: Path) -> None:
    """Helper-bound attributes (bind(self, manager)) and direct untyped __init__
    assignments resolve receiver types and surface stale reads (99461)."""
    _write(tmp_path, "demo/__init__.py", "")
    _write(
        tmp_path,
        "demo/providers.py",
        """
class Manager:
    plates: list[str]


class SnapshotProvider:
    pass


def bind_snapshot_backed_provider(
    provider, manager, *, snapshot_provider: SnapshotProvider
) -> None:
    provider._manager = manager
    provider._snapshot_provider = snapshot_provider


class HelperProvider:
    def __init__(self, manager, *, snapshot_provider: SnapshotProvider) -> None:
        bind_snapshot_backed_provider(
            self, manager, snapshot_provider=snapshot_provider
        )

    def summary(self):
        return self._manager.plates

    def broken(self):
        return self._manager.removed_field


class DirectProvider:
    def __init__(self, manager) -> None:
        self._manager = manager

    def summary(self):
        return self._manager.plates

    def broken(self):
        return self._manager.removed_field


class ProviderSet:
    def __init__(self, manager) -> None:
        self._manager = manager

    def register(self, snap: SnapshotProvider) -> HelperProvider:
        return HelperProvider(self._manager, snapshot_provider=snap)


def wire(m: Manager, snap: SnapshotProvider) -> None:
    ps = ProviderSet(m)
    ps.register(snap)
    DirectProvider(m)
""",
    )

    idx = RepositoryQueryIndex.load(tmp_path, include_tests=True)

    assert idx.class_member_types("demo.providers.ProviderSet")["_manager"] == (
        "demo.providers.Manager",
        "",
    )
    helper_members = idx.class_member_types("demo.providers.HelperProvider")
    assert helper_members["_manager"] == ("demo.providers.Manager", "")
    assert helper_members["_snapshot_provider"] == ("demo.providers.SnapshotProvider", "")
    assert idx.class_member_types("demo.providers.DirectProvider")["_manager"] == (
        "demo.providers.Manager",
        "",
    )

    plate_accesses = idx.field_accesses_by_name.get("plates", ())
    receiver_counts = Counter(a[-1] or "<untyped>" for a in plate_accesses)
    assert "<untyped>" not in receiver_counts
    assert receiver_counts["demo.providers.Manager"] >= 2

    stale = {(r.receiver, r.member, r.scope) for r in StaleReferences(idx).reads()}
    assert (
        "demo.providers.Manager",
        "removed_field",
        "demo.providers.HelperProvider.broken",
    ) in stale
    assert (
        "demo.providers.Manager",
        "removed_field",
        "demo.providers.DirectProvider.broken",
    ) in stale
    # Helper-bound _manager itself must not be flagged as a stale read.
    assert not any(member == "_manager" for _, member, _ in stale)


def test_polymorphic_helper_binding_and_soundness_99461(tmp_path: Path) -> None:
    """Multi-caller helper binders instantiate per call site without conflating
    callers; conflicting types stay untyped and declared annotations win."""
    _write(tmp_path, "demo/__init__.py", "")
    _write(
        tmp_path,
        "demo/poly.py",
        """
class ManagerA:
    only_a: int


class ManagerB:
    only_b: str


def bind_manager(provider, manager) -> None:
    provider._manager = manager


class ProviderA:
    def __init__(self, manager) -> None:
        bind_manager(self, manager)

    def read_ok(self):
        return self._manager.only_a

    def read_wrong(self):
        return self._manager.only_b


class ProviderB:
    def __init__(self, manager) -> None:
        bind_manager(self, manager)

    def read_ok(self):
        return self._manager.only_b

    def read_wrong(self):
        return self._manager.only_a


class ConflictProvider:
    def __init__(self, manager) -> None:
        self._manager = manager


class AnnotatedProvider:
    _manager: ManagerA

    def __init__(self, manager) -> None:
        self._manager = manager


def wire(ma: ManagerA, mb: ManagerB) -> None:
    ProviderA(ma)
    ProviderB(mb)
    ConflictProvider(ma)
    ConflictProvider(mb)
    AnnotatedProvider(mb)
""",
    )

    idx = RepositoryQueryIndex.load(tmp_path, include_tests=True)

    assert idx.class_member_types("demo.poly.ProviderA")["_manager"] == (
        "demo.poly.ManagerA",
        "",
    )
    assert idx.class_member_types("demo.poly.ProviderB")["_manager"] == (
        "demo.poly.ManagerB",
        "",
    )
    assert "_manager" not in idx.class_member_types("demo.poly.ConflictProvider")
    assert idx.class_member_types("demo.poly.AnnotatedProvider")["_manager"] == (
        "demo.poly.ManagerA",
        "",
    )

    stale = {(r.receiver, r.member, r.scope) for r in StaleReferences(idx).reads()}
    assert ("demo.poly.ManagerA", "only_b", "demo.poly.ProviderA.read_wrong") in stale
    assert ("demo.poly.ManagerB", "only_a", "demo.poly.ProviderB.read_wrong") in stale
    assert not any(member == "_manager" for _, member, _ in stale)
