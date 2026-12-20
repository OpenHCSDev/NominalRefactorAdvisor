"""Regression tests for generic base parameter bindings in `nra query mro` (110108)."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query import parse_query_argv
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex


def _write_module(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _run_mro(root: Path, target: str) -> QueryResult:
    verb_cls, args = parse_query_argv(("mro", target, str(root)))
    index = RepositoryQueryIndex.load(root, use_cache=False)
    return verb_cls.execute(index, args)


def test_mro_shows_pep695_defaulted_and_explicit_generic_bindings(tmp_path: Path) -> None:
    _write_module(tmp_path / "pkg" / "__init__.py", "")
    _write_module(
        tmp_path / "pkg" / "tool_request.py",
        "class TeamBusContext:\n"
        "    pass\n\n"
        "class BusContext(TeamBusContext):\n"
        "    pass\n\n"
        "class Comms(TeamBusContext):\n"
        "    pass\n\n"
        "class ThreadToolRequest[Result, Context: TeamBusContext = BusContext]:\n"
        "    context: Context\n",
    )
    _write_module(
        tmp_path / "pkg" / "task_goals.py",
        "from pkg.tool_request import Comms, ThreadToolRequest\n\n"
        "class GoalProgress:\n"
        "    pass\n\n"
        "class DefaultedGoalRequest(ThreadToolRequest[GoalProgress]):\n"
        "    pass\n\n"
        "class SpecializedGoalRequest(ThreadToolRequest[GoalProgress, Comms]):\n"
        "    pass\n",
    )

    defaulted = _run_mro(tmp_path, "DefaultedGoalRequest")
    assert "generic base bindings (1):" in defaulted.text
    assert "Result = GoalProgress  [explicit at pkg/task_goals.py:6; declared at pkg/tool_request.py:10]" in defaulted.text
    assert "Context = BusContext  [defaulted from pkg/tool_request.py:10; bound: TeamBusContext]" in defaulted.text
    assert defaulted.json_payload["generic_bindings"] == [
        {
            "location": "pkg/tool_request.py:10",
            "base": "pkg.tool_request.ThreadToolRequest",
            "bindings": (
                {
                    "location": "pkg/tool_request.py:10",
                    "parameter": "Result",
                    "value": "GoalProgress",
                    "source": "explicit",
                    "bound_at": "pkg/task_goals.py:6",
                    "bound": None,
                    "default": None,
                },
                {
                    "location": "pkg/tool_request.py:10",
                    "parameter": "Context",
                    "value": "BusContext",
                    "source": "default",
                    "bound_at": "pkg/tool_request.py:10",
                    "bound": "TeamBusContext",
                    "default": "BusContext",
                },
            ),
        }
    ]

    specialized = _run_mro(tmp_path, "SpecializedGoalRequest")
    assert "Context = Comms  [explicit at pkg/task_goals.py:9; declared at pkg/tool_request.py:10; bound: TeamBusContext]" in specialized.text


def test_mro_propagates_transitive_and_classic_generic_bindings(tmp_path: Path) -> None:
    _write_module(tmp_path / "demo" / "__init__.py", "")
    _write_module(
        tmp_path / "demo" / "bases.py",
        "from typing import Generic, TypeVar\n\n"
        "class BaseCtx:\n"
        "    pass\n\n"
        "class CustomCtx(BaseCtx):\n"
        "    pass\n\n"
        "T = TypeVar('T')\n"
        "C = TypeVar('C', bound=BaseCtx, default=BaseCtx)\n\n"
        "class Root(Generic[T, C]):\n"
        "    pass\n\n"
        "class Middle[Item](Root[Item, CustomCtx]):\n"
        "    pass\n\n"
        "class Leaf(Middle[str]):\n"
        "    pass\n",
    )

    leaf = _run_mro(tmp_path, "Leaf")
    assert "Item = str  [explicit at demo/bases.py:18; declared at demo/bases.py:15]" in leaf.text
    assert "T = str  [explicit at demo/bases.py:18; declared at demo/bases.py:9]" in leaf.text
    assert "C = CustomCtx  [explicit at demo/bases.py:15; declared at demo/bases.py:10; bound: BaseCtx]" in leaf.text
