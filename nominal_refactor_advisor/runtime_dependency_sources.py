"""Check declared Git sources against the resolved lock and installed provenance.

This preflight uses only the standard library: a wrong dependency must be reported
before importing that dependency to run the native compiler or console scripts.
"""
from __future__ import annotations

import json
import re
import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from nominal_refactor_advisor.runtime_layout import RuntimeRef


def distribution_name(name: str) -> str:
    """PEP 503 distribution-name identity, independent of import spelling."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class GitDependencySource:
    """A repository and exact resolved commit, not a package version."""

    repository: str
    commit: str

    @classmethod
    def installed(cls, name: str, root: Path) -> GitDependencySource:
        package = distribution(name)
        location = Path(str(package.locate_file(""))).resolve(strict=True)
        if not location.is_relative_to(root):
            raise ValueError(f"{name}: installed distribution is outside {root}: {location}")
        source = package.read_text("direct_url.json")
        if source is None:
            raise ValueError(f"{name}: declared Git source has no installed PEP 610 provenance")
        match json.loads(source):
            case {"url": str(repository), "vcs_info": {"vcs": "git", "commit_id": str(commit)}}:
                return cls(repository, commit)
            case _:
                raise ValueError(f"{name}: installed provenance is not a Git repository and commit")


@dataclass(frozen=True)
class DeclaredGitDependency:
    """One uv source declaration and its optional branch, tag or revision."""

    name: str
    repository: str
    reference: tuple[str, str] | None

    @classmethod
    def decode(cls, name: str, value: object) -> DeclaredGitDependency:
        match value:
            case {"git": str(repository), **options}:
                references: list[tuple[str, str]] = []
                for key, setting in options.items():
                    match key, setting:
                        case ("branch" | "tag" | "rev"), str(reference):
                            references.append((key, reference))
                        case _:
                            raise ValueError(f"{name}: unsupported declared Git source option {key!r}")
                if len(references) > 1:
                    raise ValueError(f"{name}: multiple Git source references")
                selected_reference = references[0] if references else None
                return cls(distribution_name(name), repository, selected_reference)
            case _:
                raise ValueError(f"{name}: runtime source verification requires a Git declaration")

    def resolved(self, source: str) -> GitDependencySource:
        parsed = urlsplit(source)
        repository = urlunsplit(parsed._replace(query="", fragment=""))
        if repository != self.repository:
            raise ValueError(f"{self.name}: lock repository {repository!r} differs from declaration {self.repository!r}")
        references = tuple(parse_qsl(parsed.query, strict_parsing=True))
        expected = () if self.reference is None else (self.reference,)
        if references != expected:
            raise ValueError(f"{self.name}: lock references {references!r} differ from declaration {expected!r}")
        commit = parsed.fragment
        if len(commit) not in (40, 64) or re.fullmatch(r"[0-9a-f]+", commit) is None:
            raise ValueError(f"{self.name}: lock has no exact Git commit: {source!r}")
        return GitDependencySource(repository, commit)


@dataclass(frozen=True)
class RuntimeDependencySources:
    """The existing archived project/lock joined to current installed distributions."""

    ref: RuntimeRef

    def declarations(self) -> tuple[DeclaredGitDependency, ...]:
        path = self.ref.build_source / "pyproject.toml"
        document = tomllib.loads(path.read_text(encoding="utf-8"))
        match document:
            case {"tool": {"uv": {"sources": dict(sources)}}}:
                return tuple(DeclaredGitDependency.decode(name, value) for name, value in sources.items())
            case _:
                raise ValueError(f"{path}: missing declared runtime dependency sources")

    def check(self) -> None:
        declarations = self.declarations()
        declared = {item.name: item for item in declarations}
        path = self.ref.build_source / "uv.lock"
        document = tomllib.loads(path.read_text(encoding="utf-8"))
        resolved: dict[str, list[GitDependencySource]] = {name: [] for name in declared}
        match document:
            case {"package": list(packages)}:
                for package in packages:
                    match package:
                        case {"name": str(name), "version": str(version), "source": dict(source)}:
                            name = distribution_name(name)
                            if name in declared and version == distribution(name).version:
                                match source:
                                    case {"git": str(url)}:
                                        resolved[name].append(declared[name].resolved(url))
                                    case _:
                                        raise ValueError(f"{name}: declared Git dependency resolved to a non-Git source")
                        case _:
                            raise ValueError(f"{path}: malformed locked package")
            case _:
                raise ValueError(f"{path}: missing resolved packages")
        for name, candidates in resolved.items():
            if len(candidates) != 1:
                raise ValueError(f"{name}: expected one resolved source for installed version, found {len(candidates)}")
            expected = candidates[0]
            actual = GitDependencySource.installed(name, self.ref.root)
            if actual != expected:
                raise ValueError(f"{name}: installed Git source {actual!r} differs from resolved source {expected!r}")
        print(f"Validated {len(declarations)} declared Git dependency sources", file=sys.stderr)


def process_main() -> int:
    RuntimeDependencySources(RuntimeRef.running()).check()
    return 0


if __name__ == "__main__":
    raise SystemExit(process_main())
