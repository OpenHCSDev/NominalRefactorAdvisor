from __future__ import annotations

import json
from pathlib import Path

import pytest

from nominal_refactor_advisor.query import execute_query_argv


def test_query_sinks_cuda_flags_method_new_tensor_h2d_sync(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "gate.py").write_text(
        """from __future__ import annotations

def new_tensor(val: float) -> float:
    return val

def helper_scalar(q_4d, scale: float):
    return q_4d.new_tensor(scale)

def forward(q_4d, scale: float):
    _ = new_tensor(scale)
    return helper_scalar(q_4d, scale)
""",
        encoding="utf-8",
    )

    res = execute_query_argv(
        ["sinks", "forward", "--to", "cuda", "--root", str(tmp_path), "--no-cache"],
    )
    assert res.exit_code == 0
    payload = res.json_payload
    serialized = repr(payload)
    assert "new_tensor" in serialized
    assert "q_4d.new_tensor" in serialized
