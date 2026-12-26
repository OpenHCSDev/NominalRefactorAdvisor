from __future__ import annotations

import ast
def _to_native_payload(obj):
    return obj.to_payload() if hasattr(obj, 'to_payload') else asdict(obj)


import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod_composed_imports import DeletedModuleImport, UnresolvedImport
from nominal_refactor_advisor.codemod_import_bindings import ModuleImportBinding
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import RequestedImportStatement
from nominal_refactor_advisor.codemod_module_declarations import _StarProjectedModuleImportBinding
from nominal_refactor_advisor.codemod_workflow import (
    CodemodProjectedScanMode,
    DeferredStageProofCoverage,
    EvidenceLocalCoverage,
    StageProofCoverage,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._registration_owners import HandRolledRegistrationDetector
from nominal_refactor_advisor.installed_owners import OwnerPackagesDeclaration
from dataclasses import asdict
from nominal_refactor_advisor.query_verbs.mro import (
    DefaultedGenericParamBinding,
    ExplicitGenericParamBinding,
    GenericParamBindingRow,
)
from nominal_refactor_advisor.refactors.parameter_addition import KeywordArgument, PassedArgument
from nominal_refactor_advisor.refactors.sibling_override_steps import (
    CachedPropertyMethodKind,
    ConcreteMiddleHookDeclaration,
    NO_OP_HOOK,
    PlainMethodKind,
    PropertyMethodKind,
)
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    AuthorityClaimResolver,
    ResolvedDescentCertificate,
    ResolvedDescentCertificateSelection,
    build_semantic_descent_graph,
)


def test_owner_packages_declaration_and_hand_rolled_registration_without_owner_packages(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\nversion = '0.1.0'\n")
    pkg = tmp_path / "demo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod_path = pkg / "registry.py"
    mod_path.write_text(
        "import metaclass_registry\n\n"
        "class Plugin:\n"
        "    _registry: dict[str, type['Plugin']] = {}\n"
        "    def __init_subclass__(cls, **kwargs: object) -> None:\n"
        "        super().__init_subclass__(**kwargs)\n"
        "        cls._registry[cls.__name__] = cls\n"
    )

    undeclared = OwnerPackagesDeclaration.declared_for(mod_path)
    assert undeclared == OwnerPackagesDeclaration()
    assert undeclared.premise == "owner-packages: not declared"

    declared = OwnerPackagesDeclaration.declared(("pkg_a",), str(tmp_path / "pyproject.toml"), "abcdef0123456789")
    assert declared.packages == ("pkg_a",)
    assert "owner-packages ['pkg_a'] declared in" in declared.premise

    modules = parse_python_modules(tmp_path, use_parse_cache=False)
    findings = HandRolledRegistrationDetector().detect_focused_report_scope(
        modules,
        DetectorConfig(),
        lambda p: True,
    )
    assert findings
    assert "owner-packages: not declared" in findings[0].summary


def test_unresolved_and_deleted_module_import_sentences_and_json_report() -> None:
    unresolved = UnresolvedImport("pkg.mod", "Widget", "pkg/consumer.py", 12)
    deleted = DeletedModuleImport("pkg.gone", "*", "pkg/consumer.py", 15)
    assert unresolved.sentence == "pkg/consumer.py:12 importing 'Widget' from pkg.mod"
    assert deleted.sentence == "pkg/consumer.py:15 importing deleted module pkg.gone"
    assert _to_native_payload(unresolved) == {
        "module": "pkg.mod",
        "name": "Widget",
        "file_path": "pkg/consumer.py",
        "lineno": 12,
    }


def test_module_import_binding_default_and_star_projected_dispatch() -> None:
    stmt = ast.ImportFrom(module="pkg.mod", names=[ast.alias(name="Widget")], level=0)
    req = RequestedImportStatement(stmt, scope=ModuleImportScope.RUNTIME)
    explicit = ModuleImportBinding(name="Widget", request=req)
    star = _StarProjectedModuleImportBinding(name="Widget", request=req)

    assert explicit.requires_source_removal({"Other"}) is True
    assert explicit.requires_source_removal({"Widget"}) is False
    assert star.requires_source_removal({"Other"}) is False


def test_stage_proof_coverage_defaults_and_deferred_specialization() -> None:
    direct = StageProofCoverage(("det_a", "det_b"))
    assert direct.mode == CodemodProjectedScanMode.TARGET_DETECTOR_PARTIAL
    assert direct.source == "the stage proof"
    assert direct.exact_detector_ids == frozenset({"det_a", "det_b"})
    assert direct.stale_file_paths == frozenset()
    assert "the stage proof" in direct.counted(2)

    deferred = DeferredStageProofCoverage(
        ("det_a", "det_b"),
        deferred_detector_ids=("det_b",),
        deferred_file_paths=("pkg/a.py",),
    )
    assert deferred.mode == CodemodProjectedScanMode.TARGET_DETECTOR_PARTIAL
    assert deferred.source == "the stage proof"
    assert deferred.exact_detector_ids == frozenset({"det_a"})
    assert deferred.stale_file_paths == frozenset({"pkg/a.py"})

    local = EvidenceLocalCoverage(("det_a",))
    assert local.mode == CodemodProjectedScanMode.EVIDENCE_LOCAL_PARTIAL
    assert local.source == "an evidence-local rerun"


def test_generic_param_binding_row_renders_all_three_variants() -> None:
    unspecified = GenericParamBindingRow(
        location="pkg/base.py:4",
        parameter="T",
        value="Base",
        source="unspecified",
        bound_at="pkg/base.py:4",
        bound="Base",
    )
    explicit = ExplicitGenericParamBinding(
        location="pkg/base.py:4",
        parameter="T",
        value="Sub",
        source="explicit",
        bound_at="pkg/sub.py:8",
    )
    defaulted = DefaultedGenericParamBinding(
        location="pkg/base.py:4",
        parameter="T",
        value="DefaultT",
        source="default",
        bound_at="pkg/base.py:4",
    )
    assert unspecified.render_line() == "      T = Base  [unspecified; declared at pkg/base.py:4; bound: Base]"
    assert explicit.render_line() == "      T = Sub  [explicit at pkg/sub.py:8; declared at pkg/base.py:4]"
    assert defaulted.render_line() == "      T = DefaultT  [defaulted from pkg/base.py:4]"


def test_passed_argument_and_hook_declaration_default_dispatch() -> None:
    expr = ast.Name(id="x")
    assert PassedArgument(expr, expr).spelled("item", "self.x") == "self.x"
    assert KeywordArgument(expr, expr).spelled("item", "self.x") == "item=self.x"

    src = "def compute(self, x: int) -> int:\n    return x + 1\n"
    fn_node = ast.parse(src).body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    rendered_noop = NO_OP_HOOK.render(fn_node, "_step", "    ", PlainMethodKind(), src.splitlines())
    assert "def _step(self, x: int) -> int:\n        pass\n" in rendered_noop

    middle_stmt = fn_node.body[0]
    concrete = ConcreteMiddleHookDeclaration(middle=(middle_stmt,), source=src)
    rendered_concrete = concrete.render(fn_node, "_step", "    ", PlainMethodKind(), src.splitlines())
    assert "return x + 1" in rendered_concrete

    assert PropertyMethodKind.effective_for_siblings((CachedPropertyMethodKind,), unanswered=True) == CachedPropertyMethodKind


def test_resolved_descent_certificate_selection_default_claim_methods(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod = pkg / "models.py"
    mod.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Auth:\n"
        "    x: int\n"
        "    y: int\n"
        "    z: int\n\n"
        "@dataclass(frozen=True)\n"
        "class Proj:\n"
        "    x: int\n"
        "    y: int\n"
        "    z: int\n"
    )
    modules = parse_python_modules(tmp_path, use_parse_cache=False)
    graph = build_semantic_descent_graph(modules, use_cache=False)
    certificates = tuple(ResolvedDescentCertificate.from_graph(graph, c) for c in graph.missing_descent_certificates)
    selection = ResolvedDescentCertificateSelection(graph=graph, certificates=certificates)
    assert isinstance(selection.authority_claim_resolver(), AuthorityClaimResolver)
    resolutions = selection.authority_claims
    assert isinstance(resolutions, tuple)
    for cert in certificates:
        assert isinstance(selection.authority_claim_for_certificate(cert), AuthorityClaim)


def test_no_unguarded_none_fn_dispatch_on_directly_constructed_classes() -> None:
    root = Path(__file__).resolve().parents[1] / "nominal_refactor_advisor"
    direct_calls: set[tuple[str, str]] = set()
    trees: list[tuple[Path, str, ast.Module]] = []
    for path in sorted(root.rglob("*.py")):
        rel_parts = path.relative_to(root.parent).with_suffix("").parts
        mod_name = ".".join(rel_parts[:-1] if rel_parts[-1] == "__init__" else rel_parts)
        tree = ast.parse(path.read_text(), filename=str(path))
        trees.append((path, mod_name, tree))
        imported_from: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    imported_from[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                if not any(k.startswith("_fn_") for k in kw_names) and not any(kw.arg is None for kw in node.keywords):
                    target = imported_from.get(node.func.id, f"{mod_name}.{node.func.id}")
                    mod_part, cls_part = target.rsplit(".", 1)
                    direct_calls.add((mod_part, cls_part))

    unguarded: list[tuple[str, int, str, str]] = []
    for path, mod_name, tree in trees:
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            fn_none = {
                st.target.id
                for st in node.body
                if isinstance(st, ast.AnnAssign)
                and isinstance(st.target, ast.Name)
                and st.target.id.startswith("_fn_")
                and isinstance(st.value, ast.Constant)
                and st.value.value is None
            }
            if not fn_none or (mod_name, node.name) not in direct_calls:
                continue
            for st in node.body:
                if isinstance(st, ast.FunctionDef):
                    unparsed = ast.unparse(st)
                    for fn_attr in fn_none:
                        if f".{fn_attr}(" in unparsed and f"{fn_attr} is not None" not in unparsed and f"{fn_attr} is None" not in unparsed:
                            unguarded.append((str(path.relative_to(root)), st.lineno, node.name, fn_attr))

    assert unguarded == []
