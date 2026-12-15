from __future__ import annotations

import ast
from pathlib import Path
import pytest

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
)
from nominal_refactor_advisor.codemod_call_binding import (
    _imported_module_targets,
    _is_unshadowed_pure_builtin_call,
    _module_bound_names,
    _module_mentions_any_name,
)
from nominal_refactor_advisor.codemod_cli import (
    require_param_operation,
    run_codemod,
)
from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError


def test_pure_builtin_call_frozenset_excluded_when_unshadowed() -> None:
    tree = ast.parse("KNOWN_BARE = frozenset({})\n")
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call))
    bound = _module_bound_names(tree)
    assert _is_unshadowed_pure_builtin_call(call, bound, frozenset({"classes_under"}))


def test_pure_builtin_call_not_excluded_when_shadowed_or_referencing_changed() -> None:
    shadowed_tree = ast.parse("frozenset = custom\nX = frozenset({})\n")
    call1 = next(node for node in ast.walk(shadowed_tree) if isinstance(node, ast.Call))
    assert not _is_unshadowed_pure_builtin_call(
        call1, _module_bound_names(shadowed_tree), frozenset({"classes_under"})
    )

    ref_tree = ast.parse("X = list(classes_under)\n")
    call2 = next(node for node in ast.walk(ref_tree) if isinstance(node, ast.Call))
    assert not _is_unshadowed_pure_builtin_call(
        call2, _module_bound_names(ref_tree), frozenset({"classes_under"})
    )


def test_import_and_name_reachability_helpers() -> None:
    tree = ast.parse("from pathlib import Path\nr = Path.cwd()\n")
    assert _imported_module_targets(tree, "verification.author") == frozenset({"pathlib", "pathlib.Path"})
    assert not _module_mentions_any_name(tree, frozenset({"reserve_composer"}))


def test_patch_target_cache_decorator_ignores_unrelated_script_and_frozenset(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "ratchet.py"
    target.write_text(
        "from functools import cache\n\n"
        "KNOWN_BARE = frozenset({})\n\n"
        "def classes_under(root: str) -> tuple[str, ...]:\n"
        "    return (root,)\n\n"
        "RESULT = classes_under('a')\n",
        encoding="utf-8",
    )
    unrelated = tmp_path / "author.py"
    unrelated.write_text(
        "from pathlib import Path\n"
        "r = Path.cwd()\n"
        "f = str(r / 'prompt.py')\n",
        encoding="utf-8",
    )
    op = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(target), qualname="classes_under"),
        replacements=(
            SourceTextReplacement(
                old_source="def classes_under(root: str) -> tuple[str, ...]:",
                new_source="@cache\ndef classes_under(root: str) -> tuple[str, ...]:",
            ),
        ),
    )
    result = run_codemod((op,), paths=(tmp_path,), apply=False)
    assert result.simulation.is_clean, f"Expected codemod to pass, got: {result.simulation}"


def test_sig_change_ignores_unrelated_script_and_literal_frozenset(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "ratchet.py"
    target.write_text(
        "KNOWN_BARE = frozenset({})\n\n"
        "def classes_under(root: str | None = None) -> tuple[str, ...]:\n"
        "    return (root or '',)\n",
        encoding="utf-8",
    )
    unrelated = tmp_path / "author.py"
    unrelated.write_text(
        "from pathlib import Path\n"
        "r = Path.cwd()\n"
        "f = str(r / 'prompt.py')\n",
        encoding="utf-8",
    )
    op = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(target), qualname="classes_under"),
        replacements=(
            SourceTextReplacement(
                old_source="root: str | None = None",
                new_source="root: str",
            ),
        ),
    )
    with pytest.raises(Exception) as no_caller_exc:
        run_codemod((op,), paths=(tmp_path,), apply=False)
    no_caller_msg = str(no_caller_exc.value)
    assert "author.py" not in no_caller_msg, f"Unrelated author.py should not be blamed: {no_caller_msg}"
    assert "ratchet.py:1" not in no_caller_msg, f"Pre-declaration frozenset should not be blamed: {no_caller_msg}"
    assert "Native invocation coverage remains open" in no_caller_msg, no_caller_msg

    target.write_text(
        "KNOWN_BARE = frozenset({})\n\n"
        "def classes_under(root: str | None = None) -> tuple[str, ...]:\n"
        "    return (root or '',)\n\n"
        "def main() -> tuple[str, ...]:\n"
        "    return classes_under('a')\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception) as exc_info:
        run_codemod((op,), paths=(tmp_path,), apply=False)
    msg = str(exc_info.value)
    assert "author.py" not in msg, f"Unrelated author.py should not be blamed: {msg}"
    assert "ratchet.py:1" not in msg, f"Pre-declaration frozenset should not be blamed: {msg}"
    assert "ratchet.py:7" in msg or "ratchet.py:6" in msg, f"Expected actual caller to be checked: {msg}"


def test_require_param_distinguishes_opaque_external_base_from_known_override(tmp_path: Path) -> None:
    mod = tmp_path / "widget.py"
    mod.write_text(
        "from external_qt import QWidget\n\n"
        "class QtConversation(QWidget):\n"
        "    def reserve_composer(self, kind: str | None = None) -> str:\n"
        "        if kind is None:\n"
        "            return 'default'\n"
        "        return kind\n",
        encoding="utf-8",
    )
    op = require_param_operation(mod, "QtConversation.reserve_composer", "kind")
    with pytest.raises(CodemodPlanPreflightError) as exc_info:
        run_codemod((op,), paths=(tmp_path,), apply=False)
    text = str(exc_info.value)
    assert "opaque external base" in text
    assert "overrides" not in text



def test_two_file_nested_function_rename_skips_unrelated_super_init(tmp_path: Path) -> None:
    """Repro 69965/70736: two-file nested receiver rename skips FrameProbe.__init__ super().__init__."""
    from nominal_refactor_advisor.ast_tools import parse_python_modules
    from nominal_refactor_advisor.codemod_call_binding import (
        ChangedCallBindingProof,
        _NestedEscapeVisitor,
        _NestedFunctionScopeVisitor,
    )
    from nominal_refactor_advisor.codemod_call_binding import SourceProductFlowRepository

    before_a = (
        "from external_qt import QObject\n"
        "class Handle:\n"
        "    def _run(self) -> int:\n"
        "        return 1\n"
        "class FrameProbe(QObject):\n"
        "    def __init__(self, application: object) -> None:\n"
        "        super().__init__(application)\n"
        "class TimedHandles:\n"
        "    def install(self) -> None:\n"
        "        orig = Handle._run\n"
        "        def timed_run(handle: Handle) -> int:\n"
        "            return orig(handle)\n"
        "        Handle._run = timed_run\n"
        "        timed_run(Handle())\n"
    )
    after_a = before_a.replace(
        "def timed_run(handle: Handle) -> int:\n            return orig(handle)",
        "def timed_run(self: Handle) -> int:\n            return orig(self)",
    )
    before_b = (
        "class OtherHandle:\n"
        "    def _step(self) -> int:\n"
        "        return 2\n"
        "class OtherInstaller:\n"
        "    def install(self) -> None:\n"
        "        orig = OtherHandle._step\n"
        "        def timed_step(handle: OtherHandle) -> int:\n"
        "            return orig(handle)\n"
        "        OtherHandle._step = timed_step\n"
        "        timed_step(OtherHandle())\n"
    )
    after_b = before_b.replace(
        "def timed_step(handle: OtherHandle) -> int:\n            return orig(handle)",
        "def timed_step(self: OtherHandle) -> int:\n            return orig(self)",
    )

    fa = tmp_path / "frame_probe.py"
    fb = tmp_path / "other_probe.py"
    fa.write_text(before_a, encoding="utf-8")
    fb.write_text(before_b, encoding="utf-8")
    before_mods = parse_python_modules(tmp_path).modules
    fa.write_text(after_a, encoding="utf-8")
    fb.write_text(after_b, encoding="utf-8")
    after_mods = parse_python_modules(tmp_path).modules

    scope_visitor = _NestedFunctionScopeVisitor(after_mods[0].module_name)
    scope_visitor.visit(after_mods[0].module)
    loc = scope_visitor.nested[f"{after_mods[0].module_name}.TimedHandles.install.timed_run"]
    esc = _NestedEscapeVisitor("timed_run", loc.nested_node)
    esc.visit(loc.enclosing_node)
    assert not esc.unbounded
    assert esc.escaped_attrs == {"_run"}
    assert esc.escaped_targets == {"Handle"}

    proof = ChangedCallBindingProof(
        before=SourceProductFlowRepository.from_modules(before_mods),
        after=SourceProductFlowRepository.from_modules(after_mods),
        modules=after_mods,
        before_modules=before_mods,
    )
    summaries = proof._nested_escape_summary_by_file({m.file_path: m for m in after_mods})
    summary_a = summaries[after_mods[0].file_path]
    assert not summary_a.unbounded_escape
    assert summary_a.escaped_attr_names == frozenset({"_run"})
    assert summary_a.escaped_target_names == frozenset({"Handle"})
    assert proof._is_unreachable_nested_call(
        after_mods[0],
        f"{after_mods[0].module_name}.FrameProbe.__init__",
        7,
        summary_a,
        {},
    )
    assert not proof._is_unreachable_nested_call(
        after_mods[0],
        f"{after_mods[0].module_name}.TimedHandles.install",
        14,
        summary_a,
        {},
    )
