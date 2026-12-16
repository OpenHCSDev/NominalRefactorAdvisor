"""Codemod phases reported through the shared CLI run scope."""

from nominal_refactor_advisor.cli_progress import CliProgress
from nominal_refactor_advisor.codemod_arguments import CodemodArguments
from nominal_refactor_advisor.heavy_run_progress import CodemodStageProgress


class CodemodProgress(CliProgress):
    """The codemod command's progress label; existing phase callers share the scope."""

    command_prefix = CodemodArguments.command_prefix
    heavy_progress_type = CodemodStageProgress
