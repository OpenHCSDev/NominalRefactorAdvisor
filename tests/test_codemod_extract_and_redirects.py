"""Regression tests for `nra codemod extract` __all__ pruning, existing-owner edge removal, and named module accesses."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    _build_codemod_parser,
    _execute_codemod_argv,
    _registered_codemod_verbs,
)


def _run_codemod_cli(argv: list[str]) -> int:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    verb_cls = _registered_codemod_verbs()[args.verb]
    inv = CodemodInvocation(argv=("codemod", *argv), args=args, verb_cls=verb_cls)
    return _execute_codemod_argv.__wrapped__(inv)


def test_extract_prune_source_exports_ignores_unrelated_package_dunder_all_reads(
    tmp_path: Path,
) -> None:
    """Reading `pkg.__all__` in a consumer that also imports `pkg.decorators` must not block pruning `pkg/decorators.py` `__all__`."""
    pkg = tmp_path / "arraybridge"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "__all__ = ['numpy_func']\n",
        encoding="utf-8",
    )
    decorators = pkg / "decorators.py"
    decorators.write_text(
        """__all__ = ["MovedSpec", "numpy_func"]


class MovedSpec:
    pass


def numpy_func() -> int:
    return 1
""",
        encoding="utf-8",
    )
    consumer = tmp_path / "test_surface.py"
    consumer.write_text(
        """import arraybridge
from arraybridge.decorators import MovedSpec, numpy_func


def check() -> tuple[object, ...]:
    return (arraybridge.__all__, getattr(arraybridge, "__all__"), MovedSpec, numpy_func)
""",
        encoding="utf-8",
    )
    dest = pkg / "specs.py"

    code = _run_codemod_cli(
        [
            "extract",
            str(decorators),
            str(dest),
            "--root",
            str(tmp_path),
            "--roots",
            "MovedSpec",
            "--apply",
        ]
    )
    assert code == 0
    assert "MovedSpec" not in decorators.read_text(encoding="utf-8")
    assert "class MovedSpec:" in dest.read_text(encoding="utf-8")
    assert "from arraybridge.specs import MovedSpec" in consumer.read_text(encoding="utf-8")


def test_extract_prune_source_exports_still_blocks_actual_source_dunder_all_read(
    tmp_path: Path,
) -> None:
    """Reading `pkg.decorators.__all__` directly or via alias must still fail closed on `--prune-source-exports`."""
    pkg = tmp_path / "arraybridge"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    decorators = pkg / "decorators.py"
    decorators.write_text(
        """__all__ = ["MovedSpec", "numpy_func"]


class MovedSpec:
    pass


def numpy_func() -> int:
    return 1
""",
        encoding="utf-8",
    )
    consumer = tmp_path / "test_surface.py"
    consumer.write_text(
        """import arraybridge.decorators as dec_mod


def check() -> list[str]:
    return list(dec_mod.__all__)
""",
        encoding="utf-8",
    )
    dest = pkg / "specs.py"

    code = _run_codemod_cli(
        [
            "extract",
            str(decorators),
            str(dest),
            "--root",
            str(tmp_path),
            "--roots",
            "MovedSpec",
        ]
    )
    assert code == 1


def test_extract_into_existing_destination_owner_clears_removed_self_import_edge(
    tmp_path: Path,
) -> None:
    """Extracting symbols into an existing module whose sole import from source is removed by `self_binding_removals` must allow source to import back without a false cycle."""
    pkg = tmp_path / "formbridge"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    sampler = pkg / "system_metrics_sampler.py"
    sampler.write_text(
        """from dataclasses import dataclass


class GpuTemperatureSampling:
    ENABLED = "enabled"


@dataclass(frozen=True)
class SystemMetricsSamplerConfig:
    gpu: str = GpuTemperatureSampling.ENABLED


class BackgroundMetricPoller:
    DEFAULT_GPU = GpuTemperatureSampling.ENABLED
""",
        encoding="utf-8",
    )
    monitor_cfg = pkg / "system_monitor_config.py"
    monitor_cfg.write_text(
        """from dataclasses import dataclass
from formbridge.services_placeholder import nothing  # unused external ok
""",
        encoding="utf-8",
    )
    # Overwrite monitor_cfg so its only in-repo runtime import is SystemMetricsSamplerConfig from sampler
    monitor_cfg.write_text(
        """from dataclasses import dataclass
from formbridge.system_metrics_sampler import SystemMetricsSamplerConfig


@dataclass(frozen=True)
class SystemMonitorConfig:
    sampler: SystemMetricsSamplerConfig = SystemMetricsSamplerConfig()
""",
        encoding="utf-8",
    )

    code = _run_codemod_cli(
        [
            "extract",
            str(sampler),
            str(monitor_cfg),
            "--root",
            str(tmp_path),
            "--roots",
            "GpuTemperatureSampling,SystemMetricsSamplerConfig",
            "--existing-destination-owner",
            "--apply",
        ]
    )
    assert code == 0
    sampler_after = sampler.read_text(encoding="utf-8")
    monitor_after = monitor_cfg.read_text(encoding="utf-8")
    assert "from formbridge.system_monitor_config import GpuTemperatureSampling" in sampler_after
    assert "from formbridge.system_metrics_sampler import" not in monitor_after
    assert "class SystemMetricsSamplerConfig:" in monitor_after


def test_extract_into_existing_destination_still_rejects_surviving_reverse_import_cycle(
    tmp_path: Path,
) -> None:
    """If existing destination retains an unmoved runtime import from source, source importing destination must still be rejected as a cycle."""
    pkg = tmp_path / "formbridge"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    sampler = pkg / "system_metrics_sampler.py"
    sampler.write_text(
        """class GpuTemperatureSampling:
    ENABLED = "enabled"


class SystemMetricsSamplerConfig:
    pass


class SurvivingHelper:
    DEFAULT_GPU = GpuTemperatureSampling.ENABLED
""",
        encoding="utf-8",
    )
    monitor_cfg = pkg / "system_monitor_config.py"
    monitor_cfg.write_text(
        """from formbridge.system_metrics_sampler import SurvivingHelper, SystemMetricsSamplerConfig


class SystemMonitorConfig:
    helper = SurvivingHelper
    sampler = SystemMetricsSamplerConfig
""",
        encoding="utf-8",
    )

    code = _run_codemod_cli(
        [
            "extract",
            str(sampler),
            str(monitor_cfg),
            "--root",
            str(tmp_path),
            "--roots",
            "GpuTemperatureSampling,SystemMetricsSamplerConfig",
            "--existing-destination-owner",
        ]
    )
    assert code == 1


def test_extract_permits_monkeypatch_on_unmoved_member_and_redirects_moved_getattr(
    tmp_path: Path,
) -> None:
    """Partial `extract` must leave `monkeypatch.setattr(mod, 'Unmoved', ...)` alone without `--allow-source-module-observer` and redirect `getattr(mod, 'Moved')`."""
    pkg = tmp_path / "formbridge"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    sampler = pkg / "system_metrics_sampler.py"
    sampler.write_text(
        """class SystemMetricsSamplerConfig:
    pass


class BackgroundMetricPoller:
    pass
""",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_sampler.py"
    test_file.write_text(
        """import formbridge.system_metrics_sampler as sampler_module


def test_poller(monkeypatch) -> object:
    monkeypatch.setattr(sampler_module, "BackgroundMetricPoller", object)
    return getattr(sampler_module, "SystemMetricsSamplerConfig")
""",
        encoding="utf-8",
    )
    dest = pkg / "system_monitor_config.py"

    code = _run_codemod_cli(
        [
            "extract",
            str(sampler),
            str(dest),
            "--root",
            str(tmp_path),
            "--roots",
            "SystemMetricsSamplerConfig",
            "--apply",
        ]
    )
    assert code == 0
    rewritten_test = test_file.read_text(encoding="utf-8")
    assert 'monkeypatch.setattr(sampler_module, "BackgroundMetricPoller", object)' in rewritten_test
    assert 'getattr(system_monitor_config, "SystemMetricsSamplerConfig")' in rewritten_test
    assert "from formbridge import system_monitor_config" in rewritten_test
