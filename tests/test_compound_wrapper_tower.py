"""Tests for Paper 1 Figure 10 compound-named wrapper tower detection and collapse (P174)."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.compound_classitis import (
    CompoundNameIndex,
    find_cartesian_seed_clusters,
    find_wrapper_tower_candidates,
    split_camel_tokens,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._classitis_wrappers import CompoundWrapperTowerDetector
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_wrapper import CollapseWrapperTowerOperation
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget


FIG10_SOURCE = """\
class FileStream:
    def read(self, n: int) -> bytes:
        return b""


class Buffered:
    def flush(self) -> None:
        pass


class Retryable:
    def retry(self, fn):
        return fn()


class Logged:
    def log(self, msg: str) -> None:
        pass


class BufferedFileStream(FileStream):
    def __init__(self, buf: Buffered) -> None:
        self._buf: Buffered = buf

    def flush(self) -> None:
        return self._buf.flush()


class RetryableBufferedFileStream(BufferedFileStream):
    def __init__(self, buf: Buffered, retry: Retryable) -> None:
        super().__init__(buf)
        self._retry: Retryable = retry

    def retry(self, fn):
        return self._retry.retry(fn)


class LoggedRetryableBufferedFileStream(RetryableBufferedFileStream):
    def __init__(self, buf: Buffered, retry: Retryable, logger: Logged) -> None:
        super().__init__(buf, retry)
        self._logger: Logged = logger

    def log(self, msg: str) -> None:
        return self._logger.log(msg)
"""


def test_split_camel_tokens_handles_acronyms_and_leading_underscore() -> None:
    assert split_camel_tokens("LoggedRetryableBufferedFileStream") == (
        "Logged",
        "Retryable",
        "Buffered",
        "File",
        "Stream",
    )
    assert split_camel_tokens("_HTTPFileStream") == ("HTTP", "File", "Stream")
    assert split_camel_tokens("OAuth2Token") == ("O", "Auth", "2", "Token")


def test_figure10_tower_detected_and_collapsed_to_flat_mi(tmp_path: Path) -> None:
    target = tmp_path / "streams.py"
    target.write_text(FIG10_SOURCE)

    mods = parse_python_modules(target)
    detector = CompoundWrapperTowerDetector()
    findings = detector.detect_focused_report_scope(
        mods,
        DetectorConfig(),
        lambda path: path == target,
    )
    assert len(findings) == 1
    assert findings[0].pattern_id == PatternId.COMPOUND_WRAPPER_TOWER
    assert findings[0].evidence[0].symbol == "LoggedRetryableBufferedFileStream"

    snapshot = CodemodSourceSnapshot.from_modules(mods)
    op = CollapseWrapperTowerOperation(
        target=SourceRewriteTarget(
            file_path=str(target),
            qualname="LoggedRetryableBufferedFileStream",
        )
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert len(edits) == 1
    updated = "".join(edits[0].replacement_lines)

    # Resulting module must parse cleanly and embody Figure 10(b).
    tree = ast.parse(updated)
    class_defs = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    assert "BufferedFileStream" not in class_defs
    assert "RetryableBufferedFileStream" not in class_defs
    assert "LoggedRetryableBufferedFileStream" in class_defs
    leaf = class_defs["LoggedRetryableBufferedFileStream"]
    base_names = [b.id for b in leaf.bases if isinstance(b, ast.Name)]
    assert base_names == ["FileStream", "Buffered", "Retryable", "Logged"]
    # Pure forwarding `log` method stripped since Logged is now a direct base.
    leaf_methods = [n.name for n in leaf.body if isinstance(n, ast.FunctionDef)]
    assert "log" not in leaf_methods


def test_negative_cases_produce_zero_false_positives(tmp_path: Path) -> None:
    cases = {
        "isinstance_use.py": FIG10_SOURCE + "\ndef check(x):\n    return isinstance(x, BufferedFileStream)\n",
        "external_construction.py": FIG10_SOURCE + "\ndef make(b):\n    return BufferedFileStream(b)\n",
        "colliding_providers.py": FIG10_SOURCE.replace("def retry(self, fn):", "def flush(self):"),
        "branched_intermediate.py": FIG10_SOURCE + "\nclass SpecialBufferedFileStream(BufferedFileStream):\n    pass\n",
        "non_forwarding_compound.py": """\
class Response:
    def send(self) -> None:
        pass

class Http:
    def header(self) -> str:
        return ""

class Json:
    def encode(self) -> str:
        return "{}"

class HttpResponse(Response):
    def status_code(self) -> int:
        return 200

class JsonHttpResponse(HttpResponse):
    def content_type(self) -> str:
        return "application/json"
""",
    }
    for filename, src in cases.items():
        path = tmp_path / filename
        path.write_text(src)
        mods = parse_python_modules(path)
        projs = tuple(x for m in mods for x in CompactModuleClassProjectionFamily.collect(m))
        ci = CompactClassFamilyIndex.from_modules(mods)
        verdicts = ClassOverlapVerdicts(projs, ci)
        cands = find_wrapper_tower_candidates(ci, class_uses=verdicts.uses, declared_c3=verdicts)
        assert cands == (), f"Unexpected false positive in {filename}: {cands}"


def test_cartesian_seed_clusters_detects_shared_modifier_axes(tmp_path: Path) -> None:
    src = """\
class RetryableHttpClient:
    pass
class RetryableFileStream:
    pass
class RetryableJobRunner:
    pass
"""
    path = tmp_path / "axes.py"
    path.write_text(src)
    mods = parse_python_modules(path)
    ci = CompactClassFamilyIndex.from_modules(mods)
    clusters = find_cartesian_seed_clusters(ci)
    assert len(clusters) == 1
    assert len(clusters[0]) == 3


def test_cli_collapse_wrapper_tower_verb_registered() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "nominal_refactor_advisor.cli", "codemod", "collapse-wrapper-tower", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "collapse-wrapper-tower" in proc.stdout


def test_cross_module_tower_preserves_future_import_and_leaf_methods(tmp_path: Path) -> None:
    import ast
    from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
    from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
    from nominal_refactor_advisor.refactors.collapse_wrapper import CollapseWrapperTowerOperation

    (tmp_path / "providers.py").write_text(
        "class FileStream:\n    def read(self, n: int) -> bytes:\n        return b\"\"\n\n"
        "class Buffered:\n    def flush(self) -> None:\n        pass\n\n"
        "class Retryable:\n    def retry(self, n: int) -> None:\n        pass\n\n"
        "class Logged:\n    def log(self, msg: str) -> None:\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "layers.py").write_text(
        "from providers import Buffered, FileStream, Retryable\n\n"
        "class BufferedFileStream(FileStream):\n    def __init__(self) -> None:\n        self._buf = Buffered()\n    def flush(self) -> None:\n        return self._buf.flush()\n\n"
        "class RetryableBufferedFileStream(BufferedFileStream):\n    def __init__(self) -> None:\n        self._retry = Retryable()\n    def retry(self, n: int) -> None:\n        return self._retry.retry(n)\n",
        encoding="utf-8",
    )
    leaf_path = tmp_path / "leaf.py"
    leaf_path.write_text(
        "\"\"\"Leaf stream module.\"\"\"\n"
        "from __future__ import annotations\n\n"
        "from layers import RetryableBufferedFileStream\n"
        "from providers import Logged\n\n"
        "class LoggedRetryableBufferedFileStream(RetryableBufferedFileStream):\n"
        "    def __init__(self) -> None:\n        self._logger = Logged()\n"
        "    def log(self, msg: str) -> None:\n        return self._logger.log(msg)\n"
        "    def tag(self) -> str:\n        return \"custom\"\n",
        encoding="utf-8",
    )
    mods = parse_python_modules(tmp_path)
    snapshot = CodemodSourceSnapshot.from_modules(mods)
    op = CollapseWrapperTowerOperation(
        target=SourceRewriteTarget(file_path=str(leaf_path), qualname="LoggedRetryableBufferedFileStream")
    )
    edits = op.source_edits_from_snapshot(snapshot)
    by_file = {e.file_path: "".join(e.replacement_lines) for e in edits}
    after_leaf = by_file[str(leaf_path)]
    after_layers = by_file[str(tmp_path / "layers.py")]
    ast.parse(after_leaf)
    assert after_leaf.index("from __future__ import annotations") < after_leaf.index("from providers import FileStream")
    assert "class LoggedRetryableBufferedFileStream(FileStream, Buffered, Retryable, Logged):" in after_leaf
    assert "def tag(self) -> str:" in after_leaf
    assert "def log(" not in after_leaf
    assert "def __init__(" not in after_leaf
    assert "RetryableBufferedFileStream" not in after_leaf.replace("LoggedRetryableBufferedFileStream", "")
    assert "class BufferedFileStream" not in after_layers
    assert "class RetryableBufferedFileStream" not in after_layers


def test_leverage_collect_chain_plan_emits_collapse_wrapper_tower(tmp_path: Path) -> None:
    from nominal_refactor_advisor.query_index import RepositoryQueryIndex
    from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb

    (tmp_path / "streams.py").write_text(
        """\
class FileStream:
    def read(self) -> bytes:
        return b""


class Buffered:
    def flush(self) -> None:
        pass


class Retryable:
    def retry(self) -> None:
        pass


class Logged:
    def log(self) -> None:
        pass


class BufferedFileStream(FileStream):
    def __init__(self) -> None:
        super().__init__()
        self._buf = Buffered()

    def flush(self) -> None:
        return self._buf.flush()


class RetryableBufferedFileStream(BufferedFileStream):
    def __init__(self) -> None:
        super().__init__()
        self._retry = Retryable()

    def retry(self) -> None:
        return self._retry.retry()


class LoggedRetryableBufferedFileStream(RetryableBufferedFileStream):
    def __init__(self) -> None:
        super().__init__()
        self._log = Logged()

    def log(self) -> None:
        return self._log.log()
""",
        encoding="utf-8",
    )
    index = RepositoryQueryIndex.load(tmp_path, use_cache=False)
    plan = LeverageQueryVerb.collect_chain_plan(index, subtrees=(), siblings=())
    verbs = [step[0] for step in plan.steps]
    assert "collapse-wrapper-tower" in verbs, f"Expected collapse-wrapper-tower in {plan.steps}"


def test_pure_composition_decorator_chain_detected_and_collapsed(tmp_path: Path) -> None:
    from nominal_refactor_advisor.query_index import RepositoryQueryIndex
    from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb

    src = """\
class FileStream:
    def read(self) -> bytes:
        return b"ok"


class Buffered:
    def flush(self) -> None:
        pass


class Retryable:
    def retry(self) -> None:
        pass


class Logged:
    def log(self) -> None:
        pass


class BufferedFileStream:
    def __init__(self) -> None:
        self._inner = FileStream()
        self._buf = Buffered()

    def read(self) -> bytes:
        return self._inner.read()

    def flush(self) -> None:
        return self._buf.flush()


class RetryableBufferedFileStream:
    def __init__(self) -> None:
        self._inner = BufferedFileStream()
        self._retry = Retryable()

    def read(self) -> bytes:
        return self._inner.read()

    def flush(self) -> None:
        return self._inner.flush()

    def retry(self) -> None:
        return self._retry.retry()


class LoggedRetryableBufferedFileStream:
    def __init__(self) -> None:
        self._inner = RetryableBufferedFileStream()
        self._log = Logged()

    def read(self) -> bytes:
        return self._inner.read()

    def flush(self) -> None:
        return self._inner.flush()

    def retry(self) -> None:
        return self._inner.retry()

    def log(self) -> None:
        return self._log.log()
"""
    streams_py = tmp_path / "streams.py"
    streams_py.write_text(src, encoding="utf-8")

    # 1. Detector + leverage chain plan both surface it
    index = RepositoryQueryIndex.load(tmp_path, use_cache=False)
    plan = LeverageQueryVerb.collect_chain_plan(index, subtrees=(), siblings=())
    assert "collapse-wrapper-tower" in [step[0] for step in plan.steps]

    # 2. CollapseWrapperTowerOperation flattens it to flat MI
    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(streams_py))
    op = CollapseWrapperTowerOperation(
        target=SourceRewriteTarget(
            file_path=streams_py,
            qualname="LoggedRetryableBufferedFileStream",
        )
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits, "Expected edits for pure-composition decorator chain"
    updated = "".join(edits[0].replacement_lines)
    ast.parse(updated)
    assert "class LoggedRetryableBufferedFileStream(FileStream, Buffered, Retryable, Logged):" in updated
    assert "class BufferedFileStream" not in updated
    assert "class RetryableBufferedFileStream" not in updated
