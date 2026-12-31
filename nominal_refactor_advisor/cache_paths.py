"""Persistent cache directory layout for NominalRefactorAdvisor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.runtime_layout import RuntimeLayout


@dataclass(frozen=True, slots=True)
class AdvisorCacheLayout:
    """Resolve user and XDG cache directories for isolated NRA runtimes."""

    application_cache_dir_name: str = "nominal-refactor-advisor"
    environment_cache_home_name: str = "NRA_CACHE_HOME"
    xdg_cache_home_name: str = "XDG_CACHE_HOME"
    shared_entry_name: str = "shared"

    def configured_cache_home(self) -> Path | None:
        value = os.environ.get(self.environment_cache_home_name)
        return Path(value) if value else None

    def host_cache_home(self) -> Path:
        explicit = self.configured_cache_home()
        if explicit is not None:
            return explicit
        return (
            RuntimeLayout.actual_user_home()
            / ".cache"
            / self.application_cache_dir_name
        )

    def persistent_cache_home(self) -> Path:
        explicit = self.configured_cache_home()
        if explicit is not None:
            return explicit
        xdg = os.environ.get(self.xdg_cache_home_name)
        if xdg:
            return Path(xdg) / self.application_cache_dir_name
        return Path.home() / ".cache" / self.application_cache_dir_name

    def persistent_cache_base(self) -> Path:
        return self.persistent_cache_home() / self.shared_entry_name


advisor_cache_layout = AdvisorCacheLayout()
