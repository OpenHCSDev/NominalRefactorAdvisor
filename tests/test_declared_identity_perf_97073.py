from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.class_identity_observations import (
    DeclaredIdentityFamily,
    NameBindings,
)
from nominal_refactor_advisor.class_index import module_star_import_origins


def _parse_single(tmp_path: Path, name: str, source: str):
    file_path = tmp_path / name
    file_path.write_text(source, encoding="utf-8")
    (mod,) = parse_python_module_roots((file_path,))
    return mod


def test_declared_identity_single_pass_name_writes_and_instance_attrs(
    tmp_path: Path,
) -> None:
    src = """
class ReadOnlyName:
    def __init__(self, vals, ctx):
        self.a = self.read_only
        self.b, *self.c = vals
        self.d: int = 1
        self.e += 2
        for self.f in vals:
            pass
        with ctx as self.g:
            pass
        _ = self.__name__

class DirectNameWrite:
    class Inner:
        def rename(self):
            DirectNameWrite.__name__ = "Other"

class SetattrNameWrite:
    def rename(self):
        setattr(SetattrNameWrite, "__name__", "Renamed")

if __name__ == "__main__":
    pass
"""
    mod = _parse_single(tmp_path, "sample.py", src)
    (decl,) = DeclaredIdentityFamily.collect(mod)
    by_name = {c.name: c for c in decl.classes}

    assert by_name["ReadOnlyName"].writes_name is False
    assert set(by_name["ReadOnlyName"].instance_attributes) == {
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
    }
    assert by_name["DirectNameWrite"].writes_name is True
    assert by_name["Inner"].writes_name is True
    assert by_name["SetattrNameWrite"].writes_name is True
    assert set(decl.renamed) == {
        f"{mod.module_name}.DirectNameWrite",
        f"{mod.module_name}.SetattrNameWrite",
    }


def test_name_bindings_uniform_and_local_from_imports(tmp_path: Path) -> None:
    src = """
from pkg.mod import TopSym

def helper():
    from pkg.other import LocalSym
    return (TopSym, LocalSym)
"""
    mod = _parse_single(tmp_path, "bindings.py", src)
    bindings = mod.fact(NameBindings)
    assert ("TopSym", "pkg.mod.TopSym") in bindings.uniform_from_imports
    assert ("LocalSym", "pkg.other.LocalSym") in bindings.uniform_from_imports
    assert any(name == "LocalSym" for _, name, _, _ in bindings.direct_local_from_imports)
    assert any("LocalSym" in names for _, names in bindings.bound_in_statement)


def test_module_star_import_origins_prefilter(tmp_path: Path) -> None:
    no_star = _parse_single(
        tmp_path,
        "no_star.py",
        "def f(*args, **kwargs):\n    return 2 * 3\n",
    )
    assert module_star_import_origins(no_star) == ()

    with_star = _parse_single(
        tmp_path,
        "with_star.py",
        "from pkg.alpha import *\nfrom pkg.beta import \\\n    *\n",
    )
    origins = module_star_import_origins(with_star)
    assert len(origins) == 2


def test_instance_attributes_preserves_comprehension_store_targets_in_expressions(
    tmp_path: Path,
) -> None:
    """`self.x` store targets inside comprehensions in Expr/Return/Assign/AnnAssign/AugAssign are found."""
    mod = tmp_path / "comp_attrs.py"
    mod.write_text(
        """
class C:
    def __init__(self) -> None:
        [None for self.in_expr in (1, 2)]
        _a = [None for self.in_assign in (1,)]
        _b: list[None] = [None for self.in_ann_assign in (1,)]
        _a += [None for self.in_aug_assign in (1,)]

    def make(self) -> list[None]:
        return [None for self.in_return in (1,)]
""",
        encoding="utf-8",
    )
    parsed = parse_python_module_roots((mod,))[0]
    decls = DeclaredIdentityFamily().collect(parsed)
    cls_decl = next(c for c in decls[0].classes if c.name == "C")
    assert set(cls_decl.instance_attributes) == {
        "in_expr",
        "in_assign",
        "in_ann_assign",
        "in_aug_assign",
        "in_return",
    }
