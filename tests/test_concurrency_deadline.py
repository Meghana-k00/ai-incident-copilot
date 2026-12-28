"""Tests for deadline-aware inference admission."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import monotonic, sleep

import pytest

from src.concurrency import (
    InferenceConcurrencyController,
    InferenceQueueTimeoutError,
)

from src.execution_budget import execution_deadline


@contextmanager
def budget(seconds):
    token = execution_deadline.set(
        monotonic() + seconds
    )

    try:
        yield
    finally:
        execution_deadline.reset(token)


def wait_until(predicate, timeout=3):
    deadline = monotonic() + timeout

    while not predicate():
        if monotonic() >= deadline:
            pytest.fail("Expected queue state not reached")

        sleep(0.001)


def test_expired_deadline_rejected():
    controller = InferenceConcurrencyController()

    with budget(-1):
        with pytest.raises(
            TimeoutError,
            match="Execution deadline exceeded",
        ):
            with controller.acquire():
                pytest.fail("Expired request admitted")

    assert controller.snapshot()["accepted"] == 0
    assert controller.snapshot()["active"] == 0
    assert controller.snapshot()["available"] == 1


def test_valid_deadline_admitted():
    controller = InferenceConcurrencyController()

    with budget(5):
        with controller.acquire():
            assert controller.snapshot()["active"] == 1

    assert controller.snapshot()["completed"] == 1


def test_execution_deadline_limits_queue_wait():
    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=10,
    )

    def worker():
        with budget(0.1):
            with controller.acquire():
                pytest.fail("Expired request admitted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            start = monotonic()
            future = pool.submit(worker)

            with pytest.raises(
                TimeoutError,
                match="Execution deadline exceeded",
            ):
                future.result(timeout=3)

            assert monotonic() - start < 3

    assert controller.queue_snapshot()["waiting"] == 0
    assert controller.queue_snapshot()["queue_timeouts"] == 0
    assert controller.snapshot()["rejected"] == 1


def test_queue_timeout_precedes_execution_deadline():
    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=0.1,
    )

    def worker():
        with budget(5):
            with controller.acquire():
                pytest.fail("Expired request admitted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            with pytest.raises(InferenceQueueTimeoutError):
                future.result(timeout=3)

    assert controller.queue_snapshot()["queue_timeouts"] == 1
    assert controller.queue_snapshot()["waiting"] == 0


def test_expired_ticket_cleanup():
    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=5,
    )

    def worker():
        with budget(0.1):
            with controller.acquire():
                pytest.fail("Expired request admitted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            with pytest.raises(TimeoutError):
                future.result(timeout=3)

            assert controller.queue_snapshot()["waiting"] == 0
            assert controller.snapshot()["active"] == 1

    assert controller.snapshot()["active"] == 0


def test_capacity_recovery_after_deadline():
    controller = InferenceConcurrencyController(
        max_queue_size=1
    )

    def worker():
        with budget(0.1):
            with controller.acquire():
                pytest.fail("Expired request admitted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            with pytest.raises(TimeoutError):
                future.result(timeout=3)

    with budget(5):
        with controller.acquire():
            assert controller.snapshot()["active"] == 1

    assert controller.snapshot()["available"] == 1
    assert controller.snapshot()["completed"] == 2


def test_queued_request_admitted_before_deadline():
    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=10,
    )

    def worker():
        with budget(5):
            with controller.acquire():
                return "admitted"

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            wait_until(
                lambda: controller.queue_snapshot()
                ["waiting"] == 1
            )

        assert future.result(timeout=3) == "admitted"

    assert controller.snapshot()["completed"] == 2
    assert controller.queue_snapshot()["waiting"] == 0


def test_no_execution_deadline():
    controller = InferenceConcurrencyController(
        max_queue_size=1
    )

    token = execution_deadline.set(None)

    try:
        with controller.acquire():
            assert controller.snapshot()["active"] == 1
    finally:
        execution_deadline.reset(token)

    assert controller.snapshot()["completed"] == 1
    assert controller.snapshot()["available"] == 1
