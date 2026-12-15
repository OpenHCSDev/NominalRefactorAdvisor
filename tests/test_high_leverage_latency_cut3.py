from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
)
from nominal_refactor_advisor.class_authority_collapse import (
    ClassAuthorityCollapseProofContext,
)
from nominal_refactor_advisor.class_families.parsed_index import build_class_family_index
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.probe_owner import InferredReceiverType
from nominal_refactor_advisor.type_checker_session import (
    FineGrainedTypeChecker,
    ReceiverSpan,
    SourceTexts,
    WholeScanRequest,
    _FineGrainedSessionDiskCache,
)


def _parse_dir(root: Path) -> tuple[ParsedModule, ...]:
    modules: list[ParsedModule] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).with_suffix("")
        parts = list(rel.parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        mod_name = ".".join(parts) if parts else "__init__"
        source = path.read_text(encoding="utf-8")
        modules.append(
            ParsedModule(
                path=path,
                module_name=mod_name,
                source=source,
                module=ast.parse(source),
            )
        )
    return tuple(modules)


def _write_synthetic_package(root: Path, module_count: int = 18) -> tuple[Path, ...]:
    pkg = root / "sample_pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    init_path = pkg / "__init__.py"
    init_path.write_text("", encoding="utf-8")
    paths: list[Path] = [init_path]
    for idx in range(module_count):
        mod_path = pkg / f"mod_{idx}.py"
        if idx == 0:
            source = (
                "class Widget:\n"
                "    def value(self) -> int:\n"
                "        return 42\n"
            )
        else:
            source = (
                "from sample_pkg.mod_0 import Widget\n\n"
                f"def use_{idx}(item: Widget) -> int:\n"
                "    return item.value()\n"
            )
        mod_path.write_text(source, encoding="utf-8")
        paths.append(mod_path)
    return tuple(paths)


def test_fine_grained_session_disk_cache_warm_hit_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    project_root = tmp_path / "proj"
    file_paths = _write_synthetic_package(project_root, module_count=18)
    modules = _parse_dir(project_root)
    target_file = str(file_paths[2])  # sample_pkg/mod_1.py
    target_span = ReceiverSpan(
        file_path=target_file,
        line=4,
        column=11,
        end_line=4,
        end_column=15,
    )
    sources = SourceTexts(modules)

    seeded = FineGrainedTypeChecker.seeded(sources, WholeScanRequest())
    assert isinstance(seeded, FineGrainedTypeChecker)
    assert seeded._cache_tempdir is not None
    ans_seed = seeded.receiver_types((target_span,))

    warm = FineGrainedTypeChecker.seeded(sources, WholeScanRequest())
    assert isinstance(warm, FineGrainedTypeChecker)
    assert warm._cache_tempdir is not None
    assert target_file not in warm._exported_files
    ans_warm = warm.receiver_types((target_span,))
    assert target_file in warm._exported_files

    monkeypatch.setattr(
        _FineGrainedSessionDiskCache,
        "load_or_seed",
        classmethod(lambda cls, *args, **kwargs: None),
    )
    uncached = FineGrainedTypeChecker.seeded(sources, WholeScanRequest())
    assert isinstance(uncached, FineGrainedTypeChecker)
    assert uncached._cache_tempdir is None
    ans_uncached = uncached.receiver_types((target_span,))

    assert ans_seed == ans_uncached
    assert ans_warm == ans_uncached
    inferred = ans_warm[target_span]
    assert isinstance(inferred, InferredReceiverType)
    assert any("Widget" in cls_name for cls_name in inferred.classes)


def test_class_symbol_resolver_inner_shadowing_and_local_import_parity(
    tmp_path: Path,
) -> None:
    mod_a = tmp_path / "mod_a.py"
    mod_a.write_text("class Target:\n    pass\n", encoding="utf-8")
    mod_b = tmp_path / "mod_b.py"
    mod_b.write_text(
        "from mod_a import Target\n\n"
        "def shadowed() -> None:\n"
        "    Target = 1\n"
        "    _ = Target\n\n"
        "def local_imp() -> None:\n"
        "    from mod_a import Target as LocalAlias\n"
        "    _ = LocalAlias\n",
        encoding="utf-8",
    )
    parsed_by_name: dict[str, ParsedModule] = {
        m.module_name: m for m in _parse_dir(tmp_path)
    }
    parsed_b = parsed_by_name["mod_b"]
    resolver = ClassSymbolResolutionAuthority(
        parsed_module=parsed_b,
        import_aliases={"Target": "mod_a.Target"},
        known_symbols=frozenset({"mod_a.Target"}),
        unique_symbols_by_name={"Target": "mod_a.Target"},
        allow_unique_unqualified=False,
    )
    assert resolver.has_inner_scope_imports is True

    shadowed_fn = next(
        n for n in parsed_b.module.body if isinstance(n, ast.FunctionDef) and n.name == "shadowed"
    )
    local_fn = next(
        n for n in parsed_b.module.body if isinstance(n, ast.FunctionDef) and n.name == "local_imp"
    )
    shadowed_stmt = shadowed_fn.body[1]
    local_stmt = local_fn.body[1]
    assert isinstance(shadowed_stmt, ast.Assign)
    assert isinstance(local_stmt, ast.Assign)
    assert resolver.symbol_for_node(shadowed_stmt.value) is None
    assert resolver.symbol_for_node(local_stmt.value) == "mod_a.Target"


def test_class_authority_collapse_reference_closure_detects_string_and_skips_clean_modules(
    tmp_path: Path,
) -> None:
    clean_dir = tmp_path / "clean_case"
    clean_dir.mkdir()
    (clean_dir / "base.py").write_text("class Root:\n    pass\n", encoding="utf-8")
    (clean_dir / "mixin.py").write_text(
        "from base import Root\n\n"
        "class MidMixin(Root):\n"
        "    pass\n\n"
        "class Leaf(MidMixin):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (clean_dir / "clean.py").write_text("x = 1 + 2\n", encoding="utf-8")

    modules = _parse_dir(clean_dir)
    index = build_class_family_index(modules)
    collapse = ClassAuthorityCollapseProofContext(
        class_index=index,
        modules_by_path={m.file_path: m for m in modules},
        displaced=index.classes_by_symbol["mixin.MidMixin"],
        replacement=index.classes_by_symbol["base.Root"],
        direct_children=(index.classes_by_symbol["mixin.Leaf"],),
    )
    collapse.require_reference_closure()

    (clean_dir / "ref.py").write_text('NAME = "MidMixin"\n', encoding="utf-8")
    modules_with_str = _parse_dir(clean_dir)
    index_with_str = build_class_family_index(modules_with_str)
    collapse_with_str = ClassAuthorityCollapseProofContext(
        class_index=index_with_str,
        modules_by_path={m.file_path: m for m in modules_with_str},
        displaced=index_with_str.classes_by_symbol["mixin.MidMixin"],
        replacement=index_with_str.classes_by_symbol["base.Root"],
        direct_children=(index_with_str.classes_by_symbol["mixin.Leaf"],),
    )
    with pytest.raises(ValueError, match="string repository reference"):
        collapse_with_str.require_reference_closure()


def test_preload_family_batches_skips_missing_legacy_shards(tmp_path: Path) -> None:
    assert CollectedFamilyCacheContext._legacy_shard_dirs(tmp_path) == frozenset()
