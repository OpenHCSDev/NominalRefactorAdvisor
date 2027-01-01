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
    return re.sub("[-_.]+", "-", name).lower()


def _installed_git_provenance(name: str, root: Path) -> tuple[str, str]:
    package = distribution(name)
    location = Path(str(package.locate_file(""))).resolve(strict=True)
    if not location.is_relative_to(root):
        raise ValueError(
            f"{name}: installed distribution is outside {root}: {location}"
        )
    source = package.read_text("direct_url.json")
    if source is None:
        raise ValueError(
            f"{name}: declared Git source has no installed PEP 610 provenance"
        )
    match json.loads(source):
        case {
            "url": str(repository),
            "vcs_info": {"vcs": "git", "commit_id": str(commit)},
        }:
            return (repository, commit)
        case _:
            raise ValueError(
                f"{name}: installed provenance is not a Git repository and commit"
            )


@dataclass(frozen=True)
class DeclaredGitDependency:
    name: str
    repository: str
    reference: tuple[str, str] | None

    @classmethod
    def decode(cls, name: str, value: object) -> DeclaredGitDependency:
        match value:
            case {"git": str(repository), **options}:
                references: list[tuple[str, str]] = []
                for key, setting in options.items():
                    match (key, setting):
                        case ["branch" | "tag" | "rev", str(reference)]:
                            references.append((key, reference))
                        case _:
                            raise ValueError(
                                f"{name}: unsupported declared Git source option {key!r}"
                            )
                if len(references) > 1:
                    raise ValueError(f"{name}: multiple Git source references")
                return cls(
                    distribution_name(name),
                    repository,
                    references[0] if references else None,
                )
            case _:
                raise ValueError(
                    f"{name}: runtime source verification requires a Git declaration"
                )

    def resolved(self, source: str) -> tuple[str, str]:
        parsed = urlsplit(source)
        repository = urlunsplit(parsed._replace(query="", fragment=""))
        if repository != self.repository:
            raise ValueError(
                f"{self.name}: lock repository {repository!r} differs from declaration {self.repository!r}"
            )
        references = tuple(parse_qsl(parsed.query, strict_parsing=True))
        expected = () if self.reference is None else (self.reference,)
        if references != expected:
            raise ValueError(
                f"{self.name}: lock references {references!r} differ from declaration {expected!r}"
            )
        commit = parsed.fragment
        if len(commit) not in (40, 64) or re.fullmatch("[0-9a-f]+", commit) is None:
            raise ValueError(f"{self.name}: lock has no exact Git commit: {source!r}")
        return (repository, commit)


def check_runtime_dependency_sources(ref: RuntimeRef) -> None:
    pyproject_path = ref.build_source / "pyproject.toml"
    match tomllib.loads(pyproject_path.read_text(encoding="utf-8")):
        case {"tool": {"uv": {"sources": dict(sources)}}}:
            declarations = tuple(
                DeclaredGitDependency.decode(name, value)
                for name, value in sources.items()
            )
        case _:
            raise ValueError(
                f"{pyproject_path}: missing declared runtime dependency sources"
            )

    declared = {item.name: item for item in declarations}
    lock_path = ref.build_source / "uv.lock"
    document = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    resolved: dict[str, list[tuple[str, str]]] = {name: [] for name in declared}
    match document:
        case {"package": list(packages)}:
            for package in packages:
                match package:
                    case {
                        "name": str(name),
                        "version": str(version),
                        "source": dict(source),
                    }:
                        norm = distribution_name(name)
                        if norm in declared and version == distribution(norm).version:
                            match source:
                                case {"git": str(url)}:
                                    resolved[norm].append(declared[norm].resolved(url))
                                case _:
                                    raise ValueError(
                                        f"{norm}: declared Git dependency resolved to a non-Git source"
                                    )
                    case _:
                        raise ValueError(f"{lock_path}: malformed locked package")
        case _:
            raise ValueError(f"{lock_path}: missing resolved packages")

    for name, candidates in resolved.items():
        if len(candidates) != 1:
            raise ValueError(
                f"{name}: expected one resolved source for installed version, found {len(candidates)}"
            )
        actual = _installed_git_provenance(name, ref.root)
        if actual != candidates[0]:
            raise ValueError(
                f"{name}: installed Git source {actual!r} differs from resolved source {candidates[0]!r}"
            )
    print(
        f"Validated {len(declarations)} declared Git dependency sources",
        file=sys.stderr,
    )


def process_main() -> int:
    check_runtime_dependency_sources(RuntimeRef.running())
    return 0


if __name__ == "__main__":
    raise SystemExit(process_main())
