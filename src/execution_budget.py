
from contextvars import ContextVar
from time import monotonic


execution_deadline: ContextVar[float | None] = ContextVar(
    "execution_deadline",
    default=None,
)


def remaining_budget() -> float | None:
    """Return the remaining budget for the current execution."""

    deadline = execution_deadline.get()

    if deadline is None:
        return None

    remaining = deadline - monotonic()

    if remaining <= 0:
        raise TimeoutError(
            "Execution deadline exceeded"
        )

    return remaining


def bounded_timeout(
    default_timeout: int | float,
) -> int | float:
    """Bound a dependency timeout by the remaining budget."""

    remaining = remaining_budget()

    if remaining is None:
        return default_timeout

    return min(default_timeout, remaining)
