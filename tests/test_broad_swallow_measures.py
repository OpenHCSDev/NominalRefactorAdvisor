import ast
import pytest
from nominal_refactor_advisor.audit.source_measures import BroadSwallow


def _count(code: str) -> int:
    tree = ast.parse(code)
    return sum(BroadSwallow.occurrences(node) for node in ast.walk(tree))


@pytest.mark.parametrize(
    "code",
    [
        """
try:
    work()
except ValueError as error:
    return FakeCarrier(error).to_wire()
""",
        """
try:
    work()
except OSError as error:
    return LoggedRunFailure(log, error).record()
""",
        """
try:
    work()
except (GitCommandError, OSError) as error:
    logger.debug("deferred: %s", error)
    target[key] = CheckoutHistory(checkout)
""",
        """
try:
    work()
except ValueError as error:
    return str(error)
""",
        """
try:
    work()
except RuntimeError as error:
    return _error(f"failed: {type(error).__name__}")
""",
    ],
)
def test_broad_swallow_rejects_ephemeral_wrappers_and_uncarried_fallbacks(code: str) -> None:
    assert _count(code) == 1


@pytest.mark.parametrize(
    "code",
    [
        """
try:
    work()
except ValueError as error:
    return ToolsCallResult.failed(error)
""",
        """
try:
    work()
except OSError as error:
    return command.hidden(identity, error)
""",
        """
try:
    os.execvpe(cmd[0], cmd, env)
except OSError as error:
    os.write(error_fd, str(error.errno).encode())
    os._exit(126)
""",
        """
try:
    work()
except OSError as error:
    return FieldCodec.encode(CommsToolFailed(error))
""",
    ],
)
def test_broad_swallow_accepts_nominal_carriers_delegation_and_pure_reports(code: str) -> None:
    assert _count(code) == 0
