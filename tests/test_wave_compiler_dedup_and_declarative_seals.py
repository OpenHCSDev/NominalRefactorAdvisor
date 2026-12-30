from __future__ import annotations

import sys
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, parse_python_modules
from nominal_refactor_advisor.codemod_cli import snapshot_from_paths
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSelectorContext,
    CoveredRecipeEvaluation,
    FindingRecipePlanBuilder,
)
from nominal_refactor_advisor.detectors._anti_cheat_seals import DynamicClassFactoryDetector
from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import TupleSubscriptSideEffectDetector
from nominal_refactor_advisor.detectors._semantic_descent import UnmodeledRecordShapeDetector
from nominal_refactor_advisor.detectors._stratum_boundary import StratumBoundaryViolationDetector
from nominal_refactor_advisor.diff_base import _RelocatedSymbols
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    lower_dynamic_classes_in_source,
    materialize_dynamic_factory_operation,
)


def test_recipe_plan_builder_deduplicates_coalesced_file_recipes(tmp_path: Path) -> None:
    mod = tmp_path / "pkg.py"
    mod.write_text(
        "from __future__ import annotations\n"
        "Alpha = declare_record('Alpha', __name__, (('x', 'int'),))\n"
        "Beta = declare_record('Beta', __name__, (('y', 'str'),))\n"
        "Gamma = declare_record('Gamma', __name__, (('z', 'float'),))\n",
        encoding="utf-8",
    )
    pms = parse_python_modules(mod)
    findings = DynamicClassFactoryDetector().detect(pms, DetectorConfig())
    assert len(findings) == 3

    snap = snapshot_from_paths(tmp_path, auto_context=False)
    plan = FindingRecipePlanBuilder(findings=tuple(findings)).plan(selector_context=snap)
    recs = plan.report.records
    assert len(recs) == 3
    covered = [r for r in recs if type(getattr(r, 'evaluation', r)) is CoveredRecipeEvaluation]
    assert len(covered) == 2


def test_read_only_path_string_normalization_and_dependency_isolation(tmp_path: Path) -> None:
    ro_dir = tmp_path / "fenced"
    ro_dir.mkdir()
    (ro_dir / "upstream.py").write_text(
        "FencedBase = declare_record('FencedBase', __name__, (('v', 'int'),))\n",
        encoding="utf-8",
    )
    leaf = tmp_path / "leaf.py"
    leaf.write_text(
        "from fenced.upstream import FencedBase\n"
        "BlockedChild = declare_record('BlockedChild', __name__, (('w', 'str'),), _bases=(FencedBase,))\n"
        "CleanRecord = declare_record('CleanRecord', __name__, (('ok', 'int', 1),))\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False).with_writable_roots(
        writable_roots=(tmp_path,),
        read_only_paths=(str(ro_dir),),
    )
    edits = materialize_dynamic_factory_operation(str(leaf), "*").source_edits_from_snapshot(snap)
    assert edits
    edited_files = {e.file_path for e in edits}
    assert str(ro_dir / "upstream.py") not in edited_files
    from nominal_refactor_advisor.codemod_runtime import NominalEditBatch
    rendered = "\n".join(rw.replacement_source for rw in NominalEditBatch(snap, edits).planned_rewrites)
    assert "class CleanRecord:" in rendered
    assert "class BlockedChild" not in rendered


def test_cross_module_c3_mro_lattice_markers_and_ancestor_abstract_lambda(tmp_path: Path) -> None:
    (tmp_path / "base_mod.py").write_text(
        "from __future__ import annotations\n"
        "from abc import ABC, abstractmethod\n"
        "TrainTag, HeldOutTag = declare_markers(__name__, ('TrainTag', 'HeldOutTag'))\n"
        "class Scorer(ABC):\n"
        "    score = abstractmethod(lambda self, x: None)\n"
        "Mixin = declare_member(\n"
        "    object,\n"
        "    'Mixin',\n"
        "    __name__,\n"
        "    sidecar_ext=None,\n"
        "    tags=(),\n"
        "    run=lambda self, dev: (self.drive(dev, self.arity), None)[1],\n"
        ")\n",
        encoding="utf-8",
    )
    child = tmp_path / "child_mod.py"
    child.write_text(
        "from __future__ import annotations\n"
        "from abc import abstractmethod\n"
        "from base_mod import Mixin, Scorer, TrainTag\n"
        "DriverBase = declare_record(\n"
        "    'DriverBase',\n"
        "    __name__,\n"
        "    (),\n"
        "    is_mouse_axis=False,\n"
        ")\n"
        "@register_member(DriverBase, 'AbstractChild', 'fetch', _kind='abstractmethod')\n"
        "def AbstractChild(self) -> str:\n"
        "    return None\n"
        "@register_record('ConcreteChild', (('tag', 'TrainTag'),), 'score', _bases=(Mixin, Scorer, DriverBase), arity=2, sidecar_ext='.json', tags=('a', 'b'))\n"
        "def ConcreteChild(self, x: int) -> dict[str, float]:\n"
        "    return {'v': float(x + self.arity)}\n"
        "class CoDriver(DriverBase):\n"
        "    def drive(self, dev: str, count: int) -> None:\n"
        "        pass\n"
        "class FullChild(Mixin, CoDriver):\n"
        "    arity = 1\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    edits = materialize_dynamic_factory_operation(str(child), "*").source_edits_from_snapshot(snap)
    from nominal_refactor_advisor.codemod_runtime import NominalEditBatch
    assert {Path(e.file_path).name for e in edits} == {"base_mod.py", "child_mod.py"}
    by_marker = [rw.replacement_source for rw in NominalEditBatch(snap, edits).planned_rewrites]
    base_after = next(s for s in by_marker if "TrainTag" in s and "HeldOutTag" in s)
    child_after = next(s for s in by_marker if "ConcreteChild" in s)

    assert "class TrainTag:" in base_after
    assert "HeldOutTag, = declare_markers(" in base_after
    assert "def score(self, x): ..." in base_after
    assert "sidecar_ext: ClassVar[str | None] = None" in base_after
    assert "tags: ClassVar[tuple[str, ...]] = ()" in base_after
    assert "arity:" not in base_after
    assert "drive: Callable" not in base_after
    assert "self.drive(dev, self.arity)" in base_after
    assert "return None" not in child_after
    assert "def fetch(self) -> str: ..." in child_after
    assert "is_mouse_axis: ClassVar[bool] = False" in child_after


def test_demand_driven_imported_pure_python_stub_root_has_no_file_count_cap(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    sp = tmp_path / ".venv" / "lib" / py_ver / "site-packages"
    pkg = sp / "big_typed_lib"
    pkg.mkdir(parents=True)
    (pkg / "py.typed").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("from typing_extensions import TypeIs\ndef is_pair(x: object) -> TypeIs[list[int]]: return True\n", encoding="utf-8")
    rec_lines = ["big_typed_lib/py.typed,,", "big_typed_lib/__init__.py,,"]
    for idx in range(40):
        (pkg / f"m_{idx}.py").write_text(f"V_{idx} = {idx}\n", encoding="utf-8")
        rec_lines.append(f"big_typed_lib/m_{idx}.py,,")
    unimported = sp / "unused_typed_lib"
    unimported.mkdir()
    (unimported / "py.typed").write_text("", encoding="utf-8")
    (unimported / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    dist1 = sp / "big_typed_lib-1.0.0.dist-info"
    dist1.mkdir()
    (dist1 / "METADATA").write_text("Metadata-Version: 2.1\nName: big-typed-lib\nRequires-Python: >=3.11\n", encoding="utf-8")
    (dist1 / "RECORD").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
    dist2 = sp / "unused_typed_lib-1.0.0.dist-info"
    dist2.mkdir()
    (dist2 / "METADATA").write_text("Metadata-Version: 2.1\nName: unused-typed-lib\n", encoding="utf-8")
    (dist2 / "RECORD").write_text("unused_typed_lib/py.typed,,\nunused_typed_lib/__init__.py,,\n", encoding="utf-8")

    InstalledModule.clear_caches()
    view_dir, resolved = InstalledModule.imported_pure_python_stub_root(tmp_path, frozenset({"big_typed_lib"}))
    assert resolved == ("big_typed_lib",)
    assert (Path(view_dir) / "big_typed_lib").exists()
    assert not (Path(view_dir) / "unused_typed_lib").exists()


def test_register_decorator_detector_parity_and_relocation(tmp_path: Path) -> None:
    fp = tmp_path / "catalog.py"
    base_src = (
        "Alpha = declare_record('Alpha', __name__, (), tap=lambda self, xs: (xs, xs.append(1))[0])\n"
        "@register_record('AlphaSource', (('site', 'str', 'x'),), 'listed')\n"
        "def AlphaSource(self, raw: dict[str, int]) -> int:\n"
        "    return raw['a'] + raw['b'] + raw['c'] + raw['d']\n"
    )
    head_src, _ = lower_dynamic_classes_in_source(base_src, str(fp), lower_all=True)
    fp.write_text(head_src, encoding="utf-8")
    from dataclasses import replace
    raw_head = parse_python_modules(fp).modules[0]
    clean_head = replace(raw_head, path=Path('/srv/app/catalog.py'))
    head_pms = ParsedModuleSet((clean_head,))
    base_pms = ParsedModuleSet((clean_head.with_source(base_src),))

    tup_base = TupleSubscriptSideEffectDetector().detect(base_pms, DetectorConfig())
    assert len(tup_base) == 1
    unmod_base = UnmodeledRecordShapeDetector().detect(base_pms, DetectorConfig())
    unmod_head = UnmodeledRecordShapeDetector().detect(head_pms, DetectorConfig())
    assert len(unmod_base) == len(unmod_head) == 1

    reloc = _RelocatedSymbols.from_modules(head_pms, base_pms, repo_root=Path("/srv/app"), changed_files=frozenset({"catalog.py"}))
    assert reloc.head_to_base_fqns.get("catalog.AlphaSource.listed") == "catalog.AlphaSource"
    assert ("catalog.py", "AlphaSource:raw") in reloc.candidate_evidence_keys("catalog.py", "listed:raw")


def test_declarative_stratum_zero_byte_init_forbid_calls_and_forbid_syntax(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.nominal-refactor-advisor.strata.specs]\n"
        "modules = [\"pkg.specs\"]\n"
        "allows = []\n"
        "zero-byte-init = true\n"
        "forbid-calls = [\"isinstance\", \"pickle.loads\"]\n"
        "forbid-syntax = [\"star-import\", \"is-none\", \"match\"]\n",
        encoding="utf-8",
    )
    pkg = tmp_path / "pkg" / "specs"
    pkg.mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "forms.py").write_text(
        "from math import *\n"
        "from pickle import loads\n"
        "def bad(buf: bytes, x: object) -> object:\n"
        "    if x is None:\n"
        "        return 0\n"
        "    match x:\n"
        "        case 1:\n"
        "            return 1\n"
        "    if isinstance(x, int):\n"
        "        return x\n"
        "    return loads(buf)\n",
        encoding="utf-8",
    )
    pms = parse_python_modules(tmp_path)
    findings = StratumBoundaryViolationDetector().detect(pms, DetectorConfig())
    summaries = "\n".join(f.summary for f in findings)
    assert "zero-byte-init" in summaries
    assert "isinstance" in summaries
    assert "pickle.loads" in summaries
    assert "star-import" in summaries
    assert "is-none" in summaries
    assert "match" in summaries



def test_cooperative_mixin_lowering_avoids_invalid_nominal_self_and_slot_fabrication(tmp_path: Path) -> None:
    (tmp_path / "mixins.py").write_text(
        "from __future__ import annotations\n"
        "_HelperMixin = declare_member(\n"
        "    '_HelperMixin',\n"
        "    __name__,\n"
        "    helper=lambda rec, v: rec.run_step(v),\n"
        "    static_cb=staticmethod(lambda self: self),\n"
        ")\n",
        encoding="utf-8",
    )
    (tmp_path / "hosts.py").write_text(
        "from __future__ import annotations\n"
        "from mixins import _HelperMixin\n"
        "class BaseHost:\n"
        "    def run_step(self, x: int) -> int:\n"
        "        return x + 1\n"
        "ChildA = declare_member('ChildA', __name__, _bases=(_HelperMixin, BaseHost))\n"
        "ChildB = declare_member('ChildB', __name__, _bases=(_HelperMixin, BaseHost))\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    edits = materialize_dynamic_factory_operation(str(tmp_path / "mixins.py"), "*").source_edits_from_snapshot(snap)
    from nominal_refactor_advisor.codemod_runtime import NominalEditBatch
    out_src = "\n".join(rw.replacement_source for rw in NominalEditBatch(snap, edits).planned_rewrites)
    assert "def helper(rec, v):" in out_src
    assert "rec: BaseHost" not in out_src
    assert "def static_cb(self):" in out_src
    assert "run_step:" not in out_src


def test_diff_measure_catches_dunder_class_subclasses_and_type_none(tmp_path: Path) -> None:
    from nominal_refactor_advisor.ast_tools import parse_python_modules
    from nominal_refactor_advisor.diff_base import StructuralCouplingDelta, collect_type_widening_records

    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    base_dir.mkdir()
    head_dir.mkdir()
    (base_dir / "mod.py").write_text("class Base:\n    pass\n", encoding="utf-8")
    (head_dir / "mod.py").write_text(
        "from typing import Any\n"
        "class Base:\n"
        "    pass\n"
        "def probe(x: object) -> bool:\n"
        "    a = x.__class__ is Base  # type: ignore[comparison-overlap]\n"
        "    b = len(Base.__subclasses__()) > 0\n"
        "    c = type(x) is type(None)\n"
        "    _dyn = type('Dyn', (Base,), {})\n    d = isinstance(x, (int, type(None)))\n"
        "    return a or b or c or d\n",
        encoding="utf-8",
    )
    (head_dir / "brand_new.py").write_text(
        "from typing import Any\n"
        "def erased(payload: Any) -> list[Any]:\n"
        "    return [payload]\n",
        encoding="utf-8",
    )
    base_pms = parse_python_modules(base_dir)
    head_pms = parse_python_modules(head_dir)
    delta = StructuralCouplingDelta.from_module_sets(
        head_pms,
        base_pms,
        repo_root=head_dir,
        changed_files=("mod.py", "brand_new.py"),
    )
    assert delta.none_check_delta == 2
    assert delta.type_check_delta == 4
    assert delta.type_ignore_delta == 1

    widenings = collect_type_widening_records(
        repo_root=head_dir,
        head_modules=tuple(head_pms),
        base_modules=tuple(base_pms),
        changed_files=("mod.py", "brand_new.py"),
    )
    labels = {(r.rel_path, r.slot_label, r.after_type) for r in widenings}
    assert ("mod.py", "# type: ignore suppression", "# type: ignore") in labels
    assert ("brand_new.py", "param `payload`", "Any") in labels
    assert ("brand_new.py", "return type", "list[Any]") in labels


def test_anti_cheat_seals_catch_dict_subscript_declared_name_and_build_class(tmp_path: Path) -> None:
    from nominal_refactor_advisor.ast_tools import parse_python_modules
    from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
    from nominal_refactor_advisor.detectors._anti_cheat_seals import (
        BaseClassVarDiscriminantOrNoopOptOutDetector,
        DynamicClassFactoryDetector,
        NominalReflectionEscapeDetector,
    )
    from nominal_refactor_advisor.detectors._base import DetectorConfig

    (tmp_path / "app.py").write_text(
        "import builtins\n"
        "import importlib\n"
        "class Record:\n"
        "    declared_name: str = 'alpha'\n"
        "    value: int = 1\n"
        "Ghost = builtins.__build_class__(lambda: None, 'Ghost', Record)\n"
        "def inspect_item(rec: Record, mod_name: str, sym: str) -> object:\n"
        "    if str(rec.declared_name) in ('alpha', 'beta'):\n"
        "        return rec.__dict__['value']\n"
        "    return importlib.import_module(mod_name).__dict__[sym]\n",
        encoding="utf-8",
    )
    pms = parse_python_modules(tmp_path)
    cfg = DetectorConfig()

    dyn_f = DynamicClassFactoryDetector().detect(pms, cfg)
    assert any("__build_class__" in f.summary and "Ghost" in f.summary for f in dyn_f)

    refl_f = NominalReflectionEscapeDetector().detect(pms, cfg)
    refl_text = "\n".join(f.summary for f in refl_f)
    assert "__dict__[...]" in refl_text
    assert len(refl_f) >= 2

    disc_f = BaseClassVarDiscriminantOrNoopOptOutDetector().detect(pms, cfg)
    assert any(".declared_name" in f.summary for f in disc_f)


def test_manufactured_absence_catches_multi_has_presence_sentinel_carrier(tmp_path: Path) -> None:
    from nominal_refactor_advisor.ast_tools import parse_python_modules
    from nominal_refactor_advisor.detectors._base import DetectorConfig
    from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import ManufacturedAbsenceDetector

    (tmp_path / "carrier.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class TaggedValueBag:\n"
        "    text_value: str = ''\n"
        "    int_value: int = 0\n"
        "    bool_value: bool = False\n"
        "    has_text: bool = False\n"
        "    has_int: bool = False\n"
        "    has_bool: bool = False\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class CleanTableOptions:\n"
        "    has_header: bool = False\n"
        "    has_footer: bool = False\n"
        "    delimiter: str = ','\n",
        encoding="utf-8",
    )
    pms = parse_python_modules(tmp_path)
    findings = ManufacturedAbsenceDetector().detect(pms, DetectorConfig())
    summaries = "\n".join(f.summary for f in findings)
    assert "TaggedValueBag" in summaries
    assert "CleanTableOptions" not in summaries
def test_lowering_preserves_dataclass_fields_invariance_and_unbounded_unions(tmp_path: Path) -> None:
    import dataclasses

    mod = tmp_path / "dc_family.py"
    mod.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "BaseRec = declare_record('BaseRec', __name__, (('channel_id', 'str'),), kind=None, mode_code=0)\n"
        "C1 = declare_record('C1', __name__, (), _bases=(BaseRec,), kind='a', mode_code=1)\n"
        "C2 = declare_record('C2', __name__, (), _bases=(BaseRec,), kind=2, mode_code=2)\n"
        "C3 = declare_record('C3', __name__, (), _bases=(BaseRec,), kind=3.5, mode_code=3)\n"
        "C4 = declare_record('C4', __name__, (), _bases=(BaseRec,), kind=True, mode_code=4)\n"
        "@dataclass(frozen=True)\n"
        "class LeafRec(BaseRec):\n"
        "    extra: int = 7\n"
        "    def label(self) -> str:\n"
        "        return f'{self.channel_id}:{self.untyped_peer}'\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    m = next(p for p in snap.parsed_modules if p.file_path.endswith("dc_family.py"))
    lowered_src, names = lower_dynamic_classes_in_source(
        m.source, m.file_path, lower_all=True, class_index=snap.overlap_class_index, module_name=m.module_name
    )
    assert set(names) == {"BaseRec", "C1", "C2", "C3", "C4"}
    assert "untyped_peer:" not in lowered_src
    # 4-type union (> 3 types) is preserved without arbitrary magic cap
    assert "ClassVar[str | int | float | bool | None]" in lowered_src
    import importlib.util
    mod.write_text(lowered_src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_test_dc_family_invariance", mod)
    assert spec and spec.loader
    mod_obj = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod_obj
    try:
        spec.loader.exec_module(mod_obj)
        base_cls = getattr(mod_obj, "BaseRec")
        leaf_cls = getattr(mod_obj, "LeafRec")
    finally:
        sys.modules.pop(spec.name, None)
    assert isinstance(base_cls, type) and dataclasses.is_dataclass(base_cls)
    assert isinstance(leaf_cls, type) and dataclasses.is_dataclass(leaf_cls)
    assert [f.name for f in dataclasses.fields(base_cls)] == ["channel_id"]
    assert [f.name for f in dataclasses.fields(leaf_cls)] == ["channel_id", "extra"]
    inst = leaf_cls("ch0")
    assert getattr(inst, "channel_id") == "ch0" and getattr(inst, "extra") == 7


def test_declare_unprefixed_attrs_ann_merge_dunder_name_fixed_tuples_and_override_soundness(tmp_path: Path) -> None:
    mod = tmp_path / "forensic_lowering.py"
    mod.write_text(
        "from __future__ import annotations\n"
        "from typing import ClassVar\n"
        "class ProvenanceId(str):\n"
        "    pass\n"
        "class SourceVariant:\n"
        "    declared_name: ClassVar[str | None]\n"
        "class BabyDrill:\n"
        "    pass\n"
        "class FeelsTime:\n"
        "    feels_time: bool = False\n"
        "WholeSource = declare_member(SourceVariant, 'WholeSource', __name__, declared_name=None)\n"
        "MadeUpDrill, = declare_members(\n"
        "    BabyDrill,\n"
        "    __name__,\n"
        "    {'MadeUpDrill': {'_class_kw': {'declared_name': 'made_up'}, 'bases': (2, 3, 4, 5), 'order': 1}},\n"
        ")\n"
        "HudSpec = declare_member(\n"
        "    object,\n"
        "    'HudSpec',\n"
        "    __name__,\n"
        "    _ann={'default_turns': 'ClassVar[int]', 'span_note': 'ClassVar[str]', 'label': 'ClassVar[str]'},\n"
        "    default_turns=12,\n"
        "    span_note='',\n"
        ")\n"
        "ObsSpan = declare_record(\n"
        "    'ObsSpan',\n"
        "    __name__,\n"
        "    (('provenance_id', ProvenanceId.__name__, 'p0'),),\n"
        "    _bases=(FeelsTime,),\n"
        "    feels_time=True,\n"
        "    containers=(('jar', 'green', 'yellow'), ('box', 'red', 'blue')),\n"
        "    module=lambda self: self.provenance_id,\n"
        ")\n"
        "@register_record('RuntimeState', (('policy', 'str'),), 'summary', slots=('a', 'b'), order=10)\n"
        "def RuntimeState(self) -> str:\n"
        "    return self.policy\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    pm = next(p for p in snap.parsed_modules if p.file_path.endswith("forensic_lowering.py"))
    lowered_src, names = lower_dynamic_classes_in_source(
        pm.source,
        pm.file_path,
        lower_all=True,
        class_index=snap.overlap_class_index,
        module_name=pm.module_name,
    )
    assert set(names) == {"WholeSource", "MadeUpDrill", "HudSpec", "ObsSpan", "RuntimeState"}
    assert "class WholeSource(SourceVariant):" in lowered_src
    assert "    declared_name = None" in lowered_src
    assert "class MadeUpDrill(BabyDrill, declared_name='made_up'):" in lowered_src
    assert "bases: tuple[int, int, int, int] = (2, 3, 4, 5)" not in lowered_src
    assert "bases = (2, 3, 4, 5)" in lowered_src
    assert lowered_src.count("default_turns") == 1
    assert "default_turns: ClassVar[int] = 12" in lowered_src
    assert lowered_src.count("span_note") == 1
    assert "span_note: ClassVar[str] = ''" in lowered_src
    assert "provenance_id: ProvenanceId = 'p0'" in lowered_src
    assert "feels_time = True" in lowered_src
    assert "feels_time: ClassVar" not in lowered_src
    assert "containers: ClassVar[tuple[tuple[str, str, str], ...]]" in lowered_src
    assert "def module(self):" in lowered_src
    assert "class RuntimeState:" in lowered_src
    assert "slots: ClassVar[tuple[str, str]] = ('a', 'b')" in lowered_src
    assert "order: ClassVar[int] = 10" in lowered_src


def test_static_dataclass_classvar_descendant_and_spec_ann_overlap_dedup(tmp_path: Path) -> None:
    mod = tmp_path / "classvar_and_ann_overlap.py"
    mod.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from typing import ClassVar\n"
        "StageIdentity = declare_member(object, 'StageIdentity', __name__, stage_key='', stage_order=50)\n"
        "@dataclass(frozen=True)\n"
        "class ConcreteStageReceipt(StageIdentity):\n"
        "    stage_key: ClassVar[str] = 's3'\n"
        "    stage_order: ClassVar[int] = 10\n"
        "    loss: float = 0.0\n"
        "CacheRec = declare_record(\n"
        "    'CacheRec',\n"
        "    __name__,\n"
        "    (('states', 'list[int]'), ('max_passes', 'int', 4)),\n"
        "    _ann={'states': 'list[int]', 'max_passes': 'int'},\n"
        ")\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    pm = next(p for p in snap.parsed_modules if p.file_path.endswith("classvar_and_ann_overlap.py"))
    lowered_src, names = lower_dynamic_classes_in_source(
        pm.source,
        pm.file_path,
        lower_all=True,
        class_index=snap.overlap_class_index,
        module_name=pm.module_name,
    )
    assert set(names) == {"StageIdentity", "CacheRec"}
    assert "stage_key: ClassVar[str] = ''" in lowered_src
    assert "stage_order: ClassVar[int] = 50" in lowered_src
    assert lowered_src.count("states: list[int]") == 1
    assert lowered_src.count("max_passes: int") == 1
