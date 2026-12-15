from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_namespace import _CompletedScopeGuard
from nominal_refactor_advisor.codemod_source_cache import CodemodSourceContext
from nominal_refactor_advisor.lexical_scopes import (
    ClassNamespaceScope,
    LexicalNameResolution,
    LexicalScopeABC,
    LexicalScopeContext,
    ModuleNamespaceScope,
)
from nominal_refactor_advisor.probe_owner import InferredReceiverType
from nominal_refactor_advisor.type_checker_session import _ExportedTypeDiskCache


def test_unproved_execution_guard_restores_and_records_on_normal_and_exception_exit() -> None:
    class_node = ast.parse("class Alpha:\n    a = 1\n    b = 2\n    c = 3\n").body[0]
    assert isinstance(class_node, ast.ClassDef)
    scope = ClassNamespaceScope(
        node=class_node,
        unproved_execution_names=frozenset({"existing"}),
    )

    with scope.unproved_execution(frozenset({"a", "b"})):
        assert scope.unproved_execution_names == frozenset({"existing", "a", "b"})

    assert scope.unproved_execution_names == frozenset({"existing"})
    assert scope.bindings["a"] is LexicalNameResolution.UNPROVED
    assert scope.bindings["b"] is LexicalNameResolution.UNPROVED

    with pytest.raises(RuntimeError, match="boom"):
        with scope.unproved_execution(frozenset({"c"})):
            assert "c" in scope.unproved_execution_names
            raise RuntimeError("boom")

    assert scope.unproved_execution_names == frozenset({"existing"})
    assert scope.bindings["c"] is LexicalNameResolution.UNPROVED


def test_lexical_scope_guard_pops_on_normal_and_exception_exit() -> None:
    module_node = ast.parse("x = 1\n")
    context = LexicalScopeContext(
        scopes=[ModuleNamespaceScope(node=module_node)]
    )
    class_node = ast.parse("class Beta:\n    pass\n").body[0]
    assert isinstance(class_node, ast.ClassDef)
    nested = ClassNamespaceScope(node=class_node)

    with context._scope(nested):
        assert context.scopes[-1] is nested
        assert len(context.scopes) == 2
    assert len(context.scopes) == 1

    with pytest.raises(ValueError, match="unwind"):
        with context._scope(nested):
            assert len(context.scopes) == 2
            raise ValueError("unwind")
    assert len(context.scopes) == 1


def test_completed_scope_guard_records_only_on_normal_exit() -> None:
    module_node = ast.parse("x = 1\n")
    scopes: list[LexicalScopeABC] = [ModuleNamespaceScope(node=module_node)]
    completed: list[LexicalScopeABC] = []
    class_node = ast.parse("class Gamma:\n    pass\n").body[0]
    assert isinstance(class_node, ast.ClassDef)
    ok_scope = ClassNamespaceScope(node=class_node)
    fail_scope = ClassNamespaceScope(node=class_node)

    with _CompletedScopeGuard(scopes, ok_scope, completed):
        assert scopes[-1] is ok_scope
    assert completed == [ok_scope]

    with pytest.raises(KeyError):
        with _CompletedScopeGuard(scopes, fail_scope, completed):
            assert scopes[-1] is fail_scope
            raise KeyError("abort")
    assert completed == [ok_scope]
    assert len(scopes) == 1


def test_snapshot_for_findings_reuses_preloaded_modules_and_cache_dir(
    tmp_path: Path,
) -> None:
    module_path = tmp_path / "sample_mod.py"
    source = "class Sample:\n    def value(self) -> int:\n        return 1\n"
    module_path.write_text(source, encoding="utf-8")
    cache_dir = tmp_path / "family_cache"
    parsed = ParsedModule(
        path=module_path,
        module_name="sample_mod",
        source=source,
        module=ast.parse(source),
        family_cache_dir=cache_dir,
    )
    context = CodemodSourceContext.from_modules(
        ParsedModuleSet((parsed,))
    )

    snapshot = context.snapshot_for_findings(
        (),
        preloaded_modules=(parsed,),
        collected_family_cache_dir=cache_dir,
    )

    assert snapshot.collected_family_cache_dir == cache_dir
    assert snapshot._parsed_modules_by_file_path[str(module_path)] is parsed
    assert snapshot.module_node_cache is not None
    assert snapshot.module_node_cache[str(module_path)] is parsed.module
    assert snapshot.ast_target_node_cache_is_partial is True
    class_target_ids = tuple(
        tid
        for tid, target in snapshot.source_index.target_by_id.items()
        if target.name == "Sample"
    )
    assert len(class_target_ids) == 1
    assert class_target_ids[0] in snapshot.ast_target_nodes_by_id


def test_exported_type_disk_cache_round_trip_digest_isolation_and_recovery(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "exported_types.sqlite"
    coords = (10, 4, 10, 12)
    inferred = InferredReceiverType(
        spelled="pkg.Alpha",
        classes=("pkg.Alpha",),
        instances=True,
        families=(),
    )

    cache_a = _ExportedTypeDiskCache(db_path=db_path, sources_digest="digest_a")
    cache_a.store_many({"/repo/a.py": {coords: inferred}})

    loaded = cache_a.load_many(("/repo/a.py", "/repo/missing.py"))
    assert loaded == {"/repo/a.py": {coords: inferred}}

    cache_b = _ExportedTypeDiskCache(db_path=db_path, sources_digest="digest_b")
    assert cache_b.load_many(("/repo/a.py",)) == {}

    db_path.write_bytes(b"not a valid sqlite database")
    assert cache_a.load_many(("/repo/a.py",)) == {}
    assert not db_path.exists()
