"""Thread-safe inference concurrency and queue control."""

from collections import deque
from contextlib import contextmanager
from threading import Condition
from time import monotonic
from math import isfinite
from typing import Iterator

from src.execution_budget import remaining_budget


class InferenceCapacityError(RuntimeError):
    """Raised when inference capacity is exhausted."""


class InferenceQueueTimeoutError(InferenceCapacityError):
    """Raised when the inference queue wait expires."""


class InferenceConcurrencyController:
    """Manage bounded inference admission and FIFO waiting."""

    def __init__(
        self,
        max_concurrent: int = 1,
        max_queue_size: int = 0,
        queue_timeout: float = 10.0,
    ):
        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent < 1
        ):
            raise ValueError(
                "max_concurrent must be a positive integer"
            )

        if (
            isinstance(max_queue_size, bool)
            or not isinstance(max_queue_size, int)
            or max_queue_size < 0
        ):
            raise ValueError(
                "max_queue_size must be a nonnegative integer"
            )

        if (
            isinstance(queue_timeout, bool)
            or not isinstance(queue_timeout, (int, float))
            or not isfinite(queue_timeout)
            or queue_timeout <= 0
        ):
            raise ValueError(
                "queue_timeout must be finite and positive"
            )

        self._max_concurrent = max_concurrent
        self._max_queue_size = max_queue_size
        self._queue_timeout = float(queue_timeout)

        self._condition = Condition()
        self._queue = deque()

        self._active = 0
        self._peak = 0
        self._accepted = 0
        self._rejected = 0
        self._completed = 0
        self._failed = 0

        self._queued = 0
        self._peak_waiting = 0
        self._queue_full = 0
        self._queue_timeouts = 0

    def _admit(self):
        self._active += 1
        self._accepted += 1
        self._peak = max(self._peak, self._active)

    @contextmanager
    def acquire(self) -> Iterator[None]:
        """Acquire capacity or wait in the bounded FIFO queue."""

        with self._condition:
            remaining_budget()

            if (
                self._active < self._max_concurrent
                and not self._queue
            ):
                self._admit()

            else:
                if len(self._queue) >= self._max_queue_size:
                    self._rejected += 1
                    self._queue_full += 1

                    raise InferenceCapacityError(
                        "Inference capacity exhausted."
                    )

                ticket = object()
                self._queue.append(ticket)
                self._queued += 1

                self._peak_waiting = max(
                    self._peak_waiting,
                    len(self._queue),
                )

                deadline = monotonic() + self._queue_timeout

                try:
                    while True:
                        try:
                            execution_remaining = remaining_budget()

                        except TimeoutError:
                            self._rejected += 1
                            raise

                        remaining = deadline - monotonic()

                        if remaining <= 0:
                            self._rejected += 1
                            self._queue_timeouts += 1

                            raise InferenceQueueTimeoutError(
                                "Inference queue wait expired."
                            )

                        if (
                            self._queue[0] is ticket
                            and self._active < self._max_concurrent
                        ):
                            self._queue.popleft()
                            self._admit()
                            self._condition.notify_all()
                            break

                        wait_timeout = remaining

                        if execution_remaining is not None:
                            wait_timeout = min(
                                remaining,
                                execution_remaining,
                            )

                        self._condition.wait(
                            timeout=wait_timeout
                        )

                finally:
                    if ticket in self._queue:
                        self._queue.remove(ticket)
                        self._condition.notify_all()

        failed = False

        try:
            yield

        except BaseException:
            failed = True
            raise

        finally:
            with self._condition:
                self._active -= 1

                if failed:
                    self._failed += 1
                else:
                    self._completed += 1

                self._condition.notify_all()

    def snapshot(self) -> dict[str, int]:
        """Return backward-compatible inference metrics."""

        with self._condition:
            return {
                "max_concurrent": self._max_concurrent,
                "active": self._active,
                "peak": self._peak,
                "accepted": self._accepted,
                "rejected": self._rejected,
                "completed": self._completed,
                "failed": self._failed,
                "available": (
                    self._max_concurrent - self._active
                ),
            }

    def queue_snapshot(self) -> dict[str, int | float]:
        """Return queue-specific metrics."""

        with self._condition:
            return {
                "max_queue_size": self._max_queue_size,
                "queue_timeout": self._queue_timeout,
                "waiting": len(self._queue),
                "queued": self._queued,
                "peak_waiting": self._peak_waiting,
                "queue_full": self._queue_full,
                "queue_timeouts": self._queue_timeouts,
            }


inference_controller = InferenceConcurrencyController(
    max_concurrent=1,
    max_queue_size=2,
    queue_timeout=10.0,
)
