"""Run CI's checks locally and record each pass on the pushed head commit.

Each check that passes posts a GitHub commit status ``local/<check>`` on the
exact SHA that was checked. The matching CI job looks for that status on its
head SHA first and skips its heavy steps when it finds one, so a PR checked
here merges as soon as it is pushed. A new push is a new SHA with no status, so
a local pass never covers code it did not check. A check that fails posts
nothing and exits non-zero.

    python .github/scripts/local_gate.py            # mypy growth + diff gate
    python .github/scripts/local_gate.py --wheel    # also the docs and wheel smoke
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE = "nominal_refactor_advisor"
ROOT = Path(__file__).resolve().parents[2]


def _run(*argv: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)


def _out(*argv: str) -> str:
    completed = _run(*argv)
    if completed.returncode != 0:
        raise SystemExit(f"{' '.join(argv)} failed:\n{completed.stderr}")
    return completed.stdout.strip()


@dataclass(frozen=True)
class CheckedCommit:
    """The pushed head commit the checks run on, and the base they compare against."""

    sha: str
    base: str
    repository: str
    recorded: list[str] = field(default_factory=list)

    @classmethod
    def current(cls, base: str) -> CheckedCommit:
        if _out("git", "status", "--porcelain", "--untracked-files=no"):
            raise SystemExit(
                "the working tree has uncommitted changes; commit them so the status names what was checked"
            )
        sha = _out("git", "rev-parse", "HEAD")
        branch = _out("git", "rev-parse", "--abbrev-ref", "HEAD")
        remote = _run("git", "rev-parse", f"origin/{branch}")
        if remote.returncode != 0 or remote.stdout.strip() != sha:
            raise SystemExit(
                f"push {branch} first: a status only counts on the commit the PR shows"
            )
        repository = "/".join(
            _out("git", "remote", "get-url", "origin")
            .removesuffix(".git")
            .split("/")[-2:]
        )
        fork_point = _out("git", "merge-base", base, "HEAD")
        return cls(sha, fork_point, repository)

    def changed_python(self) -> tuple[str, ...]:
        listed = _out(
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            f"{self.base}...HEAD",
            "--",
            PACKAGE,
        )
        return tuple(path for path in listed.splitlines() if path.endswith(".py"))

    def rerun_ci(self) -> None:
        """Restart this commit's CI run so its jobs see the statuses just recorded."""
        listed = _out(
            "gh",
            "run",
            "list",
            "--commit",
            self.sha,
            "--workflow",
            "integration-tests.yml",
            "--json",
            "databaseId,status",
            "--limit",
            "1",
        )
        runs = json.loads(listed or "[]")
        if not runs:
            print(
                "   no CI run for this commit yet; its jobs will read the statuses when it starts"
            )
            return
        run_id = str(runs[0]["databaseId"])
        if runs[0]["status"] != "completed":
            _run("gh", "run", "cancel", run_id)
            for _ in range(60):
                state = _out(
                    "gh", "run", "view", run_id, "--json", "status", "--jq", ".status"
                )
                if state == "completed":
                    break
                time.sleep(2)
        _out("gh", "run", "rerun", run_id)
        print(f"   CI run {run_id} restarted; jobs with a local pass finish in seconds")

    def record(self, context: str, description: str) -> bool:
        """Post the pass; False when GitHub refuses the write."""
        posted = _run(
            "gh",
            "api",
            f"repos/{self.repository}/statuses/{self.sha}",
            "-f",
            "state=success",
            "-f",
            f"context={context}",
            "-f",
            f"description={description[:140]}",
        )
        if posted.returncode != 0:
            print(
                f"   passed, but not recorded (CI will run it): {posted.stderr.strip()[:200]}"
            )
            return False
        return True


def diff_gate_report_shown(text: str) -> str:
    preamble, *sections = text.split("\n## ")
    new = [section for section in sections if section.startswith("NEW (")]
    others = [
        section.splitlines()[0]
        for section in sections
        if not section.startswith("NEW (")
    ]
    named = f"\n(not printed: {'; '.join(others)})\n" if others else "\n"
    return preamble + "".join(f"\n## {section}" for section in new) + named


@dataclass(frozen=True)
class LocalCheck(ABC):
    """Nominal base family for one local CI verification job."""

    context: str = ""
    modules: tuple[str, ...] = ()

    def missing(self) -> tuple[str, ...]:
        return tuple(
            module
            for module in self.modules
            if importlib.util.find_spec(module) is None
        )

    @abstractmethod
    def passed(self, commit: CheckedCommit) -> str | None:
        """Execute the check and return a short status summary when green."""

    def run(self, commit: CheckedCommit) -> bool:
        print(f"== {self.context}", flush=True)
        if missing := self.missing():
            print(f"   {sys.executable} lacks {', '.join(missing)}; nothing recorded")
            return False
        description = self.passed(commit)
        if description is None:
            return False
        if commit.record(self.context, description):
            commit.recorded.append(self.context)
            print(f"   recorded on {commit.sha[:12]}: {description}")
        return True


@dataclass(frozen=True)
class MypyGrowth(LocalCheck):
    """Run ``.github/scripts/mypy_growth_gate.py`` against the branch fork point."""

    context: str = "local/mypy-growth-gate"
    modules: tuple[str, ...] = ("mypy",)

    def passed(self, commit: CheckedCommit) -> str | None:
        completed = _run(
            sys.executable,
            ".github/scripts/mypy_growth_gate.py",
            "--base-ref",
            commit.base,
        )
        print(completed.stdout + completed.stderr)
        last = (completed.stdout.strip().splitlines() or ["mypy growth passed"])[0]
        return last if completed.returncode == 0 else None


@dataclass(frozen=True)
class DiffGate(LocalCheck):
    """Run ``nominal_refactor_advisor --diff-base <fork_point> --fail-on-new``."""

    context: str = "local/nra-diff-gate"

    def passed(self, commit: CheckedCommit) -> str | None:
        changed = commit.changed_python()
        if not changed:
            return "no changed Python files"
        completed = _run(
            sys.executable,
            "-m",
            PACKAGE,
            *changed,
            "--diff-base",
            commit.base,
            "--fail-on-new",
        )
        summary = next(
            (
                line
                for line in completed.stdout.splitlines()
                if line.startswith("Changed Python files")
            ),
            "diff gate passed",
        )
        print(diff_gate_report_shown(completed.stdout) + completed.stderr[-2000:])
        return summary if completed.returncode == 0 else None


@dataclass(frozen=True)
class DocsAndWheel(LocalCheck):
    """Build Sphinx docs, build wheel, and verify isolated venv install + CLI smoke."""

    context: str = "local/docs-and-wheel-smoke"
    modules: tuple[str, ...] = ("sphinx", "build")

    def passed(self, commit: CheckedCommit) -> str | None:
        del commit
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            steps = (
                (
                    sys.executable,
                    "-m",
                    "sphinx",
                    "-E",
                    "-q",
                    "-b",
                    "html",
                    "docs/source",
                    str(work / "html"),
                ),
                (
                    sys.executable,
                    "-m",
                    "build",
                    "--wheel",
                    "--outdir",
                    str(work / "dist"),
                ),
                (sys.executable, "-m", "venv", str(work / "venv")),
            )
            for step in steps:
                completed = _run(*step)
                if completed.returncode != 0:
                    print(completed.stdout[-3000:] + completed.stderr[-3000:])
                    return None
            wheel = next((work / "dist").glob("*.whl"))
            python = str(work / "venv" / "bin" / "python")
            for step in (
                (python, "-m", "pip", "install", "-q", str(wheel)),
                (python, "-m", PACKAGE, "--help"),
            ):
                completed = _run(*step, cwd=work)
                if completed.returncode != 0:
                    print(completed.stdout[-3000:] + completed.stderr[-3000:])
                    return None
        return f"docs built, {wheel.name} installs and runs"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument(
        "--wheel",
        action="store_true",
        help="also build the docs and smoke-test the wheel",
    )
    args = parser.parse_args()
    _out("git", "fetch", "-q", "origin")
    commit = CheckedCommit.current(args.base_ref)
    checks: list[LocalCheck] = [MypyGrowth(), DiffGate()]
    if args.wheel:
        checks.append(DocsAndWheel())
    failed = [check.context for check in checks if not check.run(commit)]
    if not failed and commit.recorded:
        commit.rerun_ci()
    print(json.dumps({"sha": commit.sha, "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
