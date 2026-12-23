from nominal_refactor_advisor.cli_progress import CliProgress
from nominal_refactor_advisor.codemod_arguments import CodemodArguments
from nominal_refactor_advisor.heavy_run_progress import CodemodStageProgress
class CodemodProgress(CliProgress):
    command_prefix = CodemodArguments.command_prefix
    heavy_progress_type = CodemodStageProgress
