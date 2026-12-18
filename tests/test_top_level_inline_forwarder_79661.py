from __future__ import annotations

import tempfile
from pathlib import Path

from nominal_refactor_advisor.codemod_cli import run_codemod_argv


def test_top_level_inline_forwarder_same_and_cross_module() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
        (root / "pkg").mkdir()
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "pkg" / "core.py").write_text(
            "def real_work(x: int, *, scale: int = 2) -> int:\n    return x * scale\n",
            encoding="utf-8",
        )
        (root / "pkg" / "wrappers.py").write_text(
            "from pkg.core import real_work\n\n"
            "def thin_wrapper(x: int, *, scale: int = 2) -> int:\n"
            "    return real_work(x, scale=scale)\n\n"
            "def local_caller() -> int:\n"
            "    return thin_wrapper(3, scale=4)\n",
            encoding="utf-8",
        )
        (root / "pkg" / "consumer.py").write_text(
            "from pkg.wrappers import thin_wrapper\n\n"
            "def external_caller() -> int:\n"
            "    return thin_wrapper(5)\n",
            encoding="utf-8",
        )

        rc = run_codemod_argv(
            [
                "inline-forwarder",
                "--root",
                str(root / "pkg"),
                str(root / "pkg" / "wrappers.py"),
                "thin_wrapper",
                "--apply",
            ]
        )
        assert rc == 0, f"expected rc=0, got {rc}"
        wrappers_src = (root / "pkg" / "wrappers.py").read_text(encoding="utf-8")
        consumer_src = (root / "pkg" / "consumer.py").read_text(encoding="utf-8")
        assert "def thin_wrapper" not in wrappers_src, wrappers_src
        assert "real_work(3, scale=4)" in wrappers_src, wrappers_src
        assert "real_work(5, scale=2)" in consumer_src, consumer_src
        assert "from pkg.core import real_work" in consumer_src, consumer_src


if __name__ == "__main__":
    test_top_level_inline_forwarder_same_and_cross_module()
    print("TOP-LEVEL INLINE-FORWARDER TEST PASSED")
