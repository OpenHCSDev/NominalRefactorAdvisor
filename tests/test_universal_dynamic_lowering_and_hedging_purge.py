from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
from nominal_refactor_advisor.codemod_cli import AllRows, run_codemod, snapshot_from_paths
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.indirection_graph import IndirectionGraph
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb
from nominal_refactor_advisor.refactors.cartesian_family_factor import (
    _CARTESIAN_IMPLICIT_BUILTINS,
    _wrap_overlong_generated_line,
)
from nominal_refactor_advisor.refactors.classitis_codemods import _extract_dataclass_body_parts
from nominal_refactor_advisor.refactors.collapse_field_subset_mixin import (
    CollapseFieldSubsetMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_sole_subclass import (
    CollapseSoleSubclassOperation,
)
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    _collect_dynamic_names_for_family,
    lower_dynamic_classes_in_source,
)
from nominal_refactor_advisor.refactors.record_contracts import (
    RecordContractIndex,
    _ModuleRecordContractFact,
)
from nominal_refactor_advisor.refactors.spec_table_collapse import (
    CollapseFamilyToSpecTableOperation,
)
from nominal_refactor_advisor.stored_records import StoredRecords


def test_dynamic_lowering_normalizes_relative_paths_and_collects_untargeted_leaf_ancestors(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    fam = pkg / "family.py"
    fam.write_text(
        "def declare_member(base, name, **kw):\n"
        "    return type(name, (base,), kw)\n"
        "\n"
        "def declare_members(base, names, specs):\n"
        "    return tuple(type(n, specs[n].get('_bases', (base,)), specs[n]) for n in names)\n"
        "\n"
        "ExtraMixin = declare_member(object, 'ExtraMixin', tag='extra')\n"
        "\n"
        "class Base:\n"
        "    pass\n"
        "\n"
        "LeafA, LeafB = declare_members(\n"
        "    Base,\n"
        "    ('LeafA', 'LeafB'),\n"
        "    {\n"
        "        'LeafA': {'_bases': (Base, ExtraMixin), 'val': 1},\n"
        "        'LeafB': {'_bases': (Base, ExtraMixin), 'val': 2},\n"
        "    },\n"
        ")\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths((tmp_path,), include_tests=False)
    needed = _collect_dynamic_names_for_family(
        snap,
        SourceRewriteTarget(file_path="pkg/family.py", qualname="Base"),
        (),
    )
    resolved_fp = str(fam.resolve())
    assert resolved_fp in needed
    assert needed[resolved_fp] == {"LeafA", "LeafB", "ExtraMixin"}


def test_reparented_mixin_sole_subclass_and_field_subset_ops_lower_dynamic_classes(
    tmp_path: Path,
) -> None:
    mod = tmp_path / "widgets.py"
    mod.write_text(
        "def declare_member(base, name, **kw):\n"
        "    return type(name, (base,), kw)\n"
        "\n"
        "WidgetProtocolMixin = declare_member(object, 'WidgetProtocolMixin', badge='v1')\n"
        "MainWidget = declare_member(WidgetProtocolMixin, 'MainWidget', title='main')\n",
        encoding="utf-8",
    )
    res_mixin = run_codemod(
        (
            CollapseSingleConsumerMixinOperation(
                target=SourceRewriteTarget(file_path=str(mod), qualname="WidgetProtocolMixin")
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=True,
    )
    assert res_mixin.classes_delta == -1
    after_mixin = mod.read_text(encoding="utf-8")
    assert "WidgetProtocolMixin" not in after_mixin
    assert "class MainWidget" in after_mixin
    assert "badge = 'v1'" in after_mixin

    sole_mod = tmp_path / "hooks.py"
    sole_mod.write_text(
        "def declare_member(base, name, **kw):\n"
        "    return type(name, (base,), kw)\n"
        "\n"
        "class BaseHook:\n"
        "    kind = 'base'\n"
        "\n"
        "SoleHookContract = declare_member(BaseHook, 'SoleHookContract', priority=5)\n"
        "\n"
        "def make_hook() -> SoleHookContract:\n"
        "    return SoleHookContract()\n",
        encoding="utf-8",
    )
    res_sole = run_codemod(
        (
            CollapseSoleSubclassOperation(
                target=SourceRewriteTarget(file_path=str(sole_mod), qualname="SoleHookContract")
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=True,
    )
    assert res_sole.classes_delta == -1
    after_sole = sole_mod.read_text(encoding="utf-8")
    assert "SoleHookContract" not in after_sole
    assert "return BaseHook()" in after_sole

    fs_mod = tmp_path / "subsets.py"
    children_src = "\n".join(
        f"@dataclass(frozen=True)\nclass Child{i}(SharedTagFields):\n    tag: str = 'x'\n    v{i}: int = {i}\n"
        for i in range(9)
    )
    fs_mod.write_text(
        "from dataclasses import dataclass, make_dataclass\n"
        "\n"
        "SharedTagFields = make_dataclass(\n"
        "    'SharedTagFields',\n"
        "    [('tag', str, 'x')],\n"
        "    frozen=True,\n"
        ")\n"
        "\n"
        f"{children_src}",
        encoding="utf-8",
    )
    res_fs = run_codemod(
        (
            CollapseFieldSubsetMixinOperation(
                target=SourceRewriteTarget(file_path=str(fs_mod), qualname="SharedTagFields"),
                max_children=16,
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=True,
    )
    assert res_fs.classes_delta == -1
    assert "SharedTagFields" not in fs_mod.read_text(encoding="utf-8")


def test_leverage_and_indirection_discover_dynamic_classes_and_absolute_match_steps(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "demo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from demo.visitors import ConcretePlugin, collect_names, describe\n"
        "from demo.many_kids import Rec0, Rec1, Rec2, Rec3, Rec4, Rec5, Rec6, Rec7, Rec8\n",
        encoding="utf-8",
    )
    (pkg / "visitors.py").write_text(
        "import ast\n"
        "from functools import singledispatch\n"
        "\n"
        "def declare_member(base, name, **kw):\n"
        "    return type(name, (base,), kw)\n"
        "\n"
        "DynamicPluginHook = declare_member(object, 'DynamicPluginHook', weight=3)\n"
        "ConcretePlugin = declare_member(DynamicPluginHook, 'ConcretePlugin', label='p')\n"
        "\n"
        "class _NameCollector(ast.NodeVisitor):\n"
        "    def __init__(self) -> None:\n"
        "        self.items: list[str] = []\n"
        "    def visit_Name(self, node: ast.Name) -> None:\n"
        "        self.items.append(node.id)\n"
        "    def visit_Constant(self, node: ast.Constant) -> None:\n"
        "        self.items.append(repr(node.value))\n"
        "\n"
        "def collect_names(tree: ast.AST) -> list[str]:\n"
        "    v = _NameCollector()\n"
        "    v.visit(tree)\n"
        "    return v.items\n"
        "\n"
        "@singledispatch\n"
        "def describe(val: object) -> str:\n"
        "    return str(val)\n"
        "\n"
        "@describe.register\n"
        "def _desc_int(val: int) -> str:\n"
        "    return f'int:{val}'\n"
        "\n"
        "@describe.register\n"
        "def _desc_str(val: str) -> str:\n"
        "    return f'str:{val}'\n",
        encoding="utf-8",
    )
    children_9 = "\n".join(
        f"@dataclass(frozen=True)\nclass Rec{i}(_TinyFieldMixin):\n    x{i}: int = {i}\n    def compute_{i}(self) -> int:\n        return self.x{i} + {i}\n"
        for i in range(9)
    )
    (pkg / "many_kids.py").write_text(
        "from dataclasses import dataclass\n"
        "\n"
        "# Padding comment 1\n"
        "# Padding comment 2\n"
        "@dataclass(frozen=True)\n"
        "class _TinyFieldMixin:\n"
        "    \"\"\"Multi-line docstring so 9 * 0 - deleted_loc < 0.\"\"\"\n"
        "    pass\n"
        "\n"
        f"{children_9}",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from demo import ConcretePlugin, Rec0, collect_names, describe\n\nUSED = (ConcretePlugin, Rec0, collect_names, describe)\n",
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    plan = LeverageQueryVerb.collect_chain_plan(idx, limit=AllRows(), min_net_loc=-10)
    steps_by_verb: dict[str, list[tuple[str, ...]]] = {}
    for st in plan.steps:
        steps_by_verb.setdefault(st[0], []).append(st)

    assert any(st[2] == "DynamicPluginHook" for st in steps_by_verb.get("collapse-mixin", ()))
    assert any(st[2] == "_TinyFieldMixin" for st in steps_by_verb.get("collapse-field-subset-mixin", ()))
    for v_step in steps_by_verb.get("collapse-visitor-to-match", ()):
        assert Path(v_step[1]).is_absolute()
    for sd_step in steps_by_verb.get("collapse-singledispatch-to-match", ()):
        assert Path(sd_step[1]).is_absolute()

    ind_report = IndirectionGraph.analyze(idx)
    assert any(h.source_fqn.endswith("DynamicPluginHook") for h in ind_report.hierarchy_hops)


def test_spec_table_allows_packed_declare_members_and_preexisting_pascal_def(
    tmp_path: Path,
) -> None:
    mod = tmp_path / "cadence.py"
    mod.write_text(
        "def declare_members(base, names, specs):\n"
        "    return tuple(type(n, (base,), specs[n]) for n in names)\n"
        "\n"
        "class ControlCadence:\n"
        "    hz: int = 1\n"
        "\n"
        "Fast, Medium, Slow = declare_members(ControlCadence, ('Fast', 'Medium', 'Slow'), {'Fast': {'hz': 60}, 'Medium': {'hz': 30}, 'Slow': {'hz': 10}})\n"
        "\n"
        "def GamerNativeActionFormat(item: Fast | Medium | Slow) -> int:\n"
        "    return item.hz\n"
        "\n"
        "DEFAULT_TRIPLE = (Fast(), Medium(), Slow())\n",
        encoding="utf-8",
    )
    res = run_codemod(
        (
            CollapseFamilyToSpecTableOperation(
                target=SourceRewriteTarget(file_path="cadence.py", qualname="ControlCadence")
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=True,
    )
    assert res.classes_delta == -3
    text = mod.read_text(encoding="utf-8")
    assert "def GamerNativeActionFormat(" in text


def test_cartesian_builtins_and_overlong_generated_line_wrapping() -> None:
    assert "staticmethod" in _CARTESIAN_IMPLICIT_BUILTINS
    assert "classmethod" in _CARTESIAN_IMPLICIT_BUILTINS
    long_str = "alpha_beta_gamma_" * 16
    overlong_call = f"    register_bench('ext_1', ExternalBenchmark(title='{long_str}', metric='acc', weight=1.0))\n"
    assert len(overlong_call.rstrip("\n")) > 200
    wrapped = _wrap_overlong_generated_line(overlong_call)
    assert all(len(ln.rstrip("\n")) <= 200 for ln in wrapped)
    ast.parse("def _f():\n" + "".join(wrapped))


def test_utf8_docstring_synthetic_annotations_and_record_contract_token_cache(
    tmp_path: Path,
) -> None:
    src = (
        '"""Docstring — em-dash at byte 13."""\n'
        "from dataclasses import dataclass, make_dataclass\n"
        "\n"
        "Rec = make_dataclass('Rec', [('count', 'int'), ('label', 'str')])\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class Box:\n"
        "    x: int = 1\n"
        "\n"
        "def build() -> Box:\n"
        "    return Box(x=2)\n"
    )
    mod_file = tmp_path / "utf8_mod.py"
    mod_file.write_text(src, encoding="utf-8")
    tree = ast.parse(src, filename=str(mod_file))
    synths = [s for st in tree.body for s in _synthetic_dynamic_class_defs(st)]
    assert len(synths) == 1
    fields, *_ = _extract_dataclass_body_parts(synths[0], src)
    assert [f.annotation_src for f in fields] == ["int", "str"]

    other = tmp_path / "other.py"
    other.write_text("from dataclasses import asdict\n\ndef dump(b):\n    return asdict(b)\n", encoding="utf-8")
    snap = snapshot_from_paths((tmp_path,), include_tests=False)
    idx1 = RecordContractIndex.from_modules(snap.module_set, declared_typing=snap.declared_receiver_typing, include_formatting=False)
    assert len(idx1.constructors_for_class("utf8_mod.Box")) == 1
    other_pm = snap.parsed_module_for_source_path(str(other.resolve()))
    assert other_pm.existing_fact(_ModuleRecordContractFact) is not None
    overlay_snap = snap.with_virtual_sources({str(mod_file.resolve()): src + "\nEXTRA = 1\n"})
    idx2 = RecordContractIndex.from_modules(overlay_snap.module_set, declared_typing=overlay_snap.declared_receiver_typing, include_formatting=False)
    assert len(idx2.constructors_for_class("utf8_mod.Box")) == 1
    assert overlay_snap.parsed_module_for_source_path(str(other.resolve())) is other_pm


def test_forward_ref_string_annotations_untouched_ancestor_overlays_and_dynamic_stored_records(
    tmp_path: Path,
) -> None:
    raw_no_future = (
        "from dataclasses import make_dataclass\n"
        "\n"
        "Early = make_dataclass('Early', [('peer', 'LaterModel'), ('items', 'list[LaterModel]'), ('n', 'int')])\n"
        "\n"
        "class LaterModel:\n"
        "    pass\n"
    )
    lowered_src, names = lower_dynamic_classes_in_source(
        raw_no_future,
        str(tmp_path / "fwd.py"),
        frozenset({"Early"}),
    )
    assert names == ("Early",)
    assert "peer: 'LaterModel'" in lowered_src
    assert "list['LaterModel']" in lowered_src
    assert "n: int" in lowered_src
    exec_ns: dict[str, object] = {}
    exec(compile(lowered_src, "fwd.py", "exec"), exec_ns)
    assert "Early" in exec_ns

    anc_mod = tmp_path / "anc_mod.py"
    anc_mod.write_text(
        "def declare_member(base, name, **kw):\n"
        "    return type(name, (base,), kw)\n"
        "\n"
        "SharedAnc = declare_member(object, 'SharedAnc', kind='shared')\n",
        encoding="utf-8",
    )
    leaf_mod = tmp_path / "leaf_mod.py"
    leaf_mod.write_text(
        "from anc_mod import SharedAnc, declare_member\n"
        "\n"
        "OnlyChild = declare_member(SharedAnc, 'OnlyChild', weight=7)\n"
        "Leaf = declare_member(OnlyChild, 'Leaf', label='ok')\n",
        encoding="utf-8",
    )
    res = run_codemod(
        (
            CollapseSingleConsumerMixinOperation(
                target=SourceRewriteTarget(file_path=str(leaf_mod), qualname="OnlyChild")
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=False,
    )
    assert str(anc_mod.resolve()) not in res.changed_file_paths
    assert str(leaf_mod.resolve()) in res.changed_file_paths

    (tmp_path / "pyproject.toml").write_text(
        '[tool.nominal-refactor-advisor]\ndurable-bases = ["wire_mod.WireBase"]\n',
        encoding="utf-8",
    )
    wire_mod = tmp_path / "wire_mod.py"
    wire_mod.write_text(
        "from dataclasses import make_dataclass\n"
        "\n"
        "class WireBase:\n"
        "    pass\n"
        "\n"
        "class Payload:\n"
        "    pass\n"
        "\n"
        "StoredRow = make_dataclass('StoredRow', [('payload', 'Payload')], bases=(WireBase,))\n",
        encoding="utf-8",
    )
    snap_sr = snapshot_from_paths((tmp_path,), include_tests=False)
    sr = StoredRecords.of(snap_sr, str(wire_mod))
    assert "wire_mod.StoredRow" in sr.records
    assert sr.fields_holding(frozenset({"wire_mod.Payload"})) == ("wire_mod.StoredRow.payload",)
    overlay_sr = StoredRecords.of(
        snap_sr.with_virtual_sources({str(leaf_mod.resolve()): leaf_mod.read_text(encoding="utf-8") + "\nX = 1\n"}),
        str(wire_mod),
    )
    assert overlay_sr is sr


def test_two_leaf_template_method_collapses_via_spec_table_without_fn_shims(
    tmp_path: Path,
) -> None:
    codec_mod = tmp_path / "color_codecs.py"
    codec_mod.write_text(
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class ColorCodec:\n"
        "    bit_depth: int = 8\n"
        "\n"
        "    def encode_pixel(self, value: int) -> str:\n"
        "        raise NotImplementedError\n"
        "\n"
        "class RgbColorCodec(ColorCodec):\n"
        "    def encode_pixel(self, value: int) -> str:\n"
        "        return f'rgb{self.bit_depth}:{value:06x}'\n"
        "\n"
        "class BgrColorCodec(ColorCodec):\n"
        "    def encode_pixel(self, value: int) -> str:\n"
        "        return f'bgr{self.bit_depth}:{value:06x}'\n"
        "\n"
        "ACTIVE_CODECS = (RgbColorCodec(), BgrColorCodec(bit_depth=10))\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from color_codecs import ACTIVE_CODECS\n\nUSED = ACTIVE_CODECS\n",
        encoding="utf-8",
    )
    qidx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    plan = LeverageQueryVerb.collect_chain_plan(qidx, limit=AllRows())
    assert any(st[0] == "collapse-family-to-spec-table" and "ColorCodec" in st for st in plan.steps)
    res = run_codemod(
        (
            CollapseFamilyToSpecTableOperation(
                target=SourceRewriteTarget(file_path=str(codec_mod), qualname="ColorCodec")
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=True,
    )
    assert res.classes_delta == -2
    rewritten = codec_mod.read_text(encoding="utf-8")
    assert "_fn_" not in rewritten
    assert "def RgbColorCodec(" not in rewritten
    assert "def BgrColorCodec(" not in rewritten
    ns: dict[str, Any] = {}
    exec(compile(rewritten, str(codec_mod), "exec", dont_inherit=True), ns)
    c0, c1 = ns["ACTIVE_CODECS"]
    assert c0.encode_pixel(255) == "rgb8:0000ff"
    assert c1.encode_pixel(255) == "bgr10:0000ff"




def test_mcp_text_output_stays_within_inline_budget() -> None:
    from nominal_refactor_advisor.mcp_server import _MAX_INLINE_MCP_TEXT_CHARS, _TextOutputFormat
    from nominal_refactor_advisor.query_index import QueryResult

    big_lines = [f"  row {i}: pkg/module_{i}.py:{i} — sample query output line" for i in range(600)]
    big_lines.extend(["", "READ: 600 modules"])
    res = QueryResult.from_lines(big_lines, {"count": 600})
    rendered = _TextOutputFormat.render(res)
    assert len(rendered) <= _MAX_INLINE_MCP_TEXT_CHARS + 200
    assert "lines omitted to stay inline" in rendered
    assert "READ: 600 modules" in rendered


def test_mcp_inline_text_cap_covers_single_and_batch() -> None:
    from nominal_refactor_advisor.mcp_server import _MAX_INLINE_MCP_TEXT_CHARS, _TextOutputFormat
    from nominal_refactor_advisor.query_verbs.base import QueryResult

    huge = QueryResult.from_lines([f"line {i}: " + ("x" * 80) for i in range(400)], {})
    single = _TextOutputFormat.render(huge)
    assert len(single) <= _MAX_INLINE_MCP_TEXT_CHARS
    assert "lines omitted to stay inline" in single

    batched = _TextOutputFormat.render_batch([("symbol", ("A",), huge), ("symbol", ("B",), huge)])
    assert len(batched) <= _MAX_INLINE_MCP_TEXT_CHARS
    assert "lines omitted to stay inline" in batched
