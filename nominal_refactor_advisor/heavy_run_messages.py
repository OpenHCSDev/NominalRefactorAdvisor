"""Analysis-scoped heavy request payloads and invocation owners.

Leaf-light envelope types (`HeavyRequest`, `HeavyAnswer`, `ExecutionOptions`,
`NativeExecutionOptions`, `ThinCliExecutionOptions`, `AdmittedInLane`,
`HeavyRequestOwner`, `code_identity`) live in `heavy_run_envelope` and are
re-exported here for callers that also construct analysis-scoped requests.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from importlib import import_module
import pickle
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

from nominal_refactor_advisor.analysis_scope import (
    AnalysisPathScope,
    SubmittedAnalysisPathScope,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.resident_store import ExecutionCancelled, ExecutionWorkingDirectory
from nominal_refactor_advisor.heavy_run_envelope import (
    AdmittedInLane as AdmittedInLane,
    ExecutionOptions as ExecutionOptions,
    HeavyAnswer as HeavyAnswer,
    HeavyRequest as HeavyRequest,
    HeavyRequestOwner as HeavyRequestOwner,
    NativeExecutionOptions as NativeExecutionOptions,
    SubmittedInputReceipt as SubmittedInputReceipt,
    ThinCliExecutionOptions as ThinCliExecutionOptions,
    code_identity as code_identity,
    detector_suite_semantic_identity as detector_suite_semantic_identity,
    type_checker_semantic_identity as type_checker_semantic_identity,
    unification_semantic_identity as unification_semantic_identity,
)
from nominal_refactor_advisor.sdk_environment import with_virtual_env
from nominal_refactor_advisor.heavy_run_reservations import (
    AdmissionLane,
    ResidentDiffLane,
    ResidentQueryLane,
)
from nominal_refactor_advisor.submission_inputs import (
    SubmittedDiffInputs,
    SubmittedSourceCorpus,
)


@dataclass(frozen=True, kw_only=True)
class CapturedSourceRequest(HeavyRequest):
    """A request captures its declared reader roots before entering the queue."""

    reader_roots: tuple[Path, ...]

    def capture_inputs(self) -> SubmittedSourceCorpus:
        return SubmittedSourceCorpus.capture(self.reader_roots)


@dataclass(frozen=True, kw_only=True)
class AnalysisRequest(CapturedSourceRequest):
    """An analysis belongs to its resolved input root, independently of launch cwd."""

    scope: SubmittedAnalysisPathScope
    execution_options: ExecutionOptions

    @property
    def cancels_on_caller_exit(self) -> bool:
        return self.execution_options.mutates_workspace

    def invoke(self) -> int:
        with InstalledModule.with_virtual_env(self.virtual_env), self.scope.activated():
            if not self.cancels_on_caller_exit:
                return self.execution_options.invoke()
            with ExecutionCancelled.guard_caller(self.caller.is_alive):
                ExecutionCancelled.require_live_caller(action="execution")
                return self.execution_options.invoke()

    def memory_workload_identity(
        self, inputs: Callable[[], SubmittedInputReceipt],
    ) -> str | None:
        domain = self.execution_options.memory_workload_identity()
        if not domain:
            return None
        receipt = inputs()
        return self.admission_lane.workload_identity(
            domain,
            receipt.module_count,
            lambda: self._captured_memory_identity(domain, receipt),
        )

    def _captured_memory_identity(
        self, domain: str, inputs: SubmittedInputReceipt,
    ) -> str:
        """Fingerprint retained inputs from their receipt, without loading source bytes."""
        request_inputs = tuple(
            (item.name, getattr(self, item.name))
            for item in fields(self)
            if item.name not in ("operation", "caller")
        )
        digest = hashlib.sha256(b'nra-memory-workload-v2\0')
        digest.update(pickle.dumps(
            (domain, request_inputs, inputs),
            protocol=pickle.HIGHEST_PROTOCOL,
        ))
        return digest.hexdigest()

    @property
    def resource_directory(self) -> str:
        return str(self.scope.primary_analysis_root)

    @property
    def admission_lane(self) -> AdmissionLane:
        return self.execution_options.admission_lane


@dataclass(frozen=True, kw_only=True)
class DiffAnalysisRequest(AnalysisRequest):
    """A diff request retains its submitted Git identities, not just a ref spelling."""

    diff_inputs: SubmittedDiffInputs

    @property
    def admission_lane(self) -> AdmissionLane:
        return ResidentDiffLane()

    def invoke(self) -> int:
        with self.diff_inputs.activated():
            return super().invoke()


@dataclass(frozen=True)
class QueryInvocation(HeavyRequestOwner):
    """Nominal `HeavyRequestOwner` for a validated `nra query` CLI invocation."""

    query_argv: tuple[str, ...]
    primary_root: Path
    reader_roots: tuple[Path, ...]

    @property
    def heavy_request(self) -> HeavyRequest:
        return QueryRequest(
            argv=("query", *self.query_argv),
            cwd=str(ExecutionWorkingDirectory.current()),
            virtual_env=os.environ.get("VIRTUAL_ENV"),
            reader_roots=self.reader_roots,
            invocation=self,
        )


@dataclass(frozen=True, kw_only=True)
class QueryRequest(CapturedSourceRequest):
    """A read-only `nra query` request executed inside the shared resident pool."""

    invocation: QueryInvocation

    @property
    def cancels_on_caller_exit(self) -> bool:
        return True

    @property
    def resource_directory(self) -> str:
        return str(self.invocation.primary_root)

    @property
    def admission_lane(self) -> AdmissionLane:
        return ResidentQueryLane()

    def invoke(self) -> int:
        with with_virtual_env(self.virtual_env):
            query_mod = import_module(".query", __package__)
            return int(query_mod.run_query_argv(self.invocation.query_argv))


class AnalysisInvocation(HeavyRequestOwner):
    """Parsed inputs supply the same root to execution and host admission."""

    argv: tuple[str, ...]

    @property
    def cache_root(self) -> Path:
        return self.path_scope.primary_analysis_root

    @property
    @abstractmethod
    def path_scope(self) -> AnalysisPathScope:
        """The selected analysis and reporting roles, resolved before enqueue."""
        raise NotImplementedError

    @property
    def analysis_roots(self) -> tuple[Path, ...]:
        """The complete resolved analysis scope, before report filtering."""
        return self.path_scope.analysis_roots

    @property
    def reader_roots(self) -> tuple[Path, ...]:
        """Repository readers beside primary and external context modules."""
        return tuple(dict.fromkeys((
            *self.analysis_roots,
            *self.path_scope.report_roots,
            *(DeclaredRoot.enclosing_repo_root(root) or root for root in self.analysis_roots),
        )))

    @property
    @abstractmethod
    def execution_options(self) -> ExecutionOptions:
        """The options already resolved by this invocation's declared owner."""
        raise NotImplementedError

    @property
    def request_owner(self) -> AnalysisInvocation:
        return self

    def create_request(self) -> AnalysisRequest:
        return AnalysisRequest(
            argv=self.argv,
            scope=SubmittedAnalysisPathScope.capture(self.path_scope),
            reader_roots=self.reader_roots,
            execution_options=self.execution_options,
        )

    @property
    def heavy_request(self) -> AnalysisRequest:
        return self.request_owner.create_request()


@dataclass(frozen=True, kw_only=True)
class ParsedAnalysisInvocation(AnalysisInvocation):
    """Parser output and its original argument vector belong to one invocation."""

    args: argparse.Namespace
    argv: tuple[str, ...]


