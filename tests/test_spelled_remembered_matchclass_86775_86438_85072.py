from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.analysis import analyze_path
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._restated_facts import OwnTypeTestDetector
from nominal_refactor_advisor.remembered_facts import (
    LibraryVersionInKey,
    remembered_facts_written,
)
from nominal_refactor_advisor.spelled_locations import (
    EnvironmentFactSpelledTwice,
    spelled_locations_written,
)


def _parsed(tmp_path: Path, rel: str, source: str):
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    mod_name = rel.removesuffix(".py").replace("/", ".")
    return rel, ParsedModule(
        path=path,
        module_name=mod_name,
        source=source,
        module=ast.parse(source),
    )


def test_86775_external_env_readonly_observation_not_spelled_twice(tmp_path: Path) -> None:
    launcher = _parsed(
        tmp_path,
        "pkg/launch.py",
        '''import os

def activated_environment() -> dict[str, str]:
    return {**os.environ, "JAVA_HOME": "/opt/jdk", "OPENHCS_MODE": "fast"}
''',
    )
    qualifier = _parsed(
        tmp_path,
        "tools/qualify_imagej.py",
        '''import os

def inspect_env() -> tuple[str | None, str | None]:
    java_home = os.environ.get("JAVA_HOME")
    mode = os.environ.get("OPENHCS_MODE")
    return java_home, mode
''',
    )
    competing_writer = _parsed(
        tmp_path,
        "tools/override_java.py",
        '''import os

def force_java() -> None:
    os.environ["JAVA_HOME"] = "/usr/lib/jvm"
''',
    )

    # Read-only external ABI observation (JAVA_HOME) does not compete with single writer,
    # whereas repo-owned OPENHCS_MODE still flags across modules.
    findings = spelled_locations_written(
        [launcher, qualifier],
        frozenset({"tools/qualify_imagej.py"}),
        {},
        repository_name="openhcs",
    )
    keys = [f.key for f in findings if isinstance(f, EnvironmentFactSpelledTwice)]
    assert "JAVA_HOME" not in keys, f"unexpected JAVA_HOME finding: {findings}"
    assert "OPENHCS_MODE" in keys, f"expected OPENHCS_MODE finding: {findings}"

    # Competing external writers still flag.
    writer_findings = spelled_locations_written(
        [launcher, competing_writer],
        frozenset({"tools/override_java.py"}),
        {},
        repository_name="openhcs",
    )
    writer_keys = [
        f.key for f in writer_findings if isinstance(f, EnvironmentFactSpelledTwice)
    ]
    assert "JAVA_HOME" in writer_keys, f"expected competing JAVA_HOME writer finding: {writer_findings}"


def test_86438_diagnostic_json_version_not_library_version_in_key(tmp_path: Path) -> None:
    diag = _parsed(
        tmp_path,
        "tools/qualify_bioformats.py",
        '''import json
import jpype

def main() -> None:
    print(json.dumps({"version": jpype.__version__}))
    report = {"version": jpype.__version__, "ok": True}
    print(json.dumps(report))
''',
    )
    key_mod = _parsed(
        tmp_path,
        "pkg/cache_key.py",
        '''import torch

class Entry:
    torch_version: str = torch.__version__

def build_key(encoder) -> str:
    payload = {"torch": torch.__version__}
    return encoder.encode(payload)
''',
    )

    diag_findings = remembered_facts_written(
        [diag],
        frozenset({"tools/qualify_bioformats.py"}),
        {},
    )
    assert not any(isinstance(f, LibraryVersionInKey) for f in diag_findings), (
        f"unexpected diagnostic finding: {diag_findings}"
    )

    key_findings = remembered_facts_written(
        [key_mod],
        frozenset({"pkg/cache_key.py"}),
        {},
    )
    key_libs = [f.library for f in key_findings if isinstance(f, LibraryVersionInKey)]
    assert len(key_libs) == 2 and all(lib == "torch" for lib in key_libs), (
        f"expected 2 torch LibraryVersionInKey findings, got: {key_findings}"
    )


def test_85072_match_class_preserves_foreign_object_boundary(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "reader.py").write_text(
        '''class BioFormatsOpenedReader:
    def close(self) -> None:
        pass


def profile_callback(frame: object, event: str, argument: object) -> None:
    match argument:
        case BioFormatsOpenedReader():
            argument.close()


def handle_owned_reader(reader: BioFormatsOpenedReader) -> None:
    match reader:
        case BioFormatsOpenedReader():
            reader.close()
''',
        encoding="utf-8",
    )

    findings = analyze_path(tmp_path)
    own_findings = [
        f for f in findings if f.detector_id == OwnTypeTestDetector.detector_id
    ]
    symbols = {loc.symbol for f in own_findings for loc in f.evidence}
    assert "profile_callback" not in symbols, (
        f"foreign object match boundary should not flag: {own_findings}"
    )
    assert "handle_owned_reader" in symbols, (
        f"owned match should still flag: {own_findings}"
    )
