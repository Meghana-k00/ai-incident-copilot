"""Tests for inference concurrency control."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from src.concurrency import (
    InferenceCapacityError,
    InferenceConcurrencyController,
)


@pytest.mark.parametrize(
    "capacity", [0, -1, True, False, 1.5, "1", None]
)
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        InferenceConcurrencyController(capacity)


def test_initial_state():
    controller = InferenceConcurrencyController()

    assert controller.snapshot() == {
        "max_concurrent": 1,
        "active": 0,
        "peak": 0,
        "accepted": 0,
        "rejected": 0,
        "completed": 0,
        "failed": 0,
        "available": 1,
    }


def test_successful_admission():
    controller = InferenceConcurrencyController()

    with controller.acquire():
        state = controller.snapshot()
        assert state["active"] == 1
        assert state["available"] == 0
        assert state["accepted"] == 1
        assert state["peak"] == 1


def test_capacity_rejection():
    controller = InferenceConcurrencyController()

    with controller.acquire():
        with pytest.raises(InferenceCapacityError):
            with controller.acquire():
                pytest.fail("Capacity limit exceeded")

        assert controller.snapshot()["rejected"] == 1


def test_permit_release():
    controller = InferenceConcurrencyController()

    with controller.acquire():
        pass

    state = controller.snapshot()

    assert state["active"] == 0
    assert state["available"] == 1
    assert state["completed"] == 1


def test_exception_recovery():
    controller = InferenceConcurrencyController()

    with pytest.raises(RuntimeError):
        with controller.acquire():
            raise RuntimeError("Simulated inference failure")

    state = controller.snapshot()

    assert state["active"] == 0
    assert state["available"] == 1
    assert state["failed"] == 1
    assert state["completed"] == 0

    with controller.acquire():
        pass

    assert controller.snapshot()["completed"] == 1


def test_configurable_capacity():
    controller = InferenceConcurrencyController(2)

    with controller.acquire():
        with controller.acquire():
            state = controller.snapshot()

            assert state["active"] == 2
            assert state["peak"] == 2
            assert state["available"] == 0

            with pytest.raises(InferenceCapacityError):
                with controller.acquire():
                    pytest.fail("Capacity limit exceeded")

    assert controller.snapshot()["available"] == 2


@pytest.mark.parametrize("capacity", [1, 2, 3])
def test_thread_safe_admission(capacity):
    controller = InferenceConcurrencyController(capacity)

    workers = 8
    start = Barrier(workers)
    attempted = Barrier(workers)
    release = Event()

    def worker():
        start.wait(timeout=10)

        try:
            with controller.acquire():
                attempted.wait(timeout=10)

                if not release.wait(timeout=10):
                    raise TimeoutError("Release timed out")

                return True

        except InferenceCapacityError:
            attempted.wait(timeout=10)
            return False

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:
        futures = [
            executor.submit(worker)
            for _ in range(workers)
        ]

        release.set()

        results = [
            future.result(timeout=15)
            for future in futures
        ]

    state = controller.snapshot()

    assert sum(results) == capacity
    assert state["peak"] == capacity
    assert state["accepted"] == capacity
    assert state["rejected"] == workers - capacity
    assert state["completed"] == capacity
    assert state["active"] == 0
    assert state["available"] == capacity


def test_metrics_consistency():
    controller = InferenceConcurrencyController()

    with controller.acquire():
        with pytest.raises(InferenceCapacityError):
            with controller.acquire():
                pass

    with pytest.raises(ValueError):
        with controller.acquire():
            raise ValueError("Simulated failure")

    state = controller.snapshot()

    assert state["accepted"] == 2
    assert state["completed"] == 1
    assert state["failed"] == 1
    assert state["rejected"] == 1

    assert state["accepted"] == (
        state["completed"]
        + state["failed"]
        + state["active"]
    )


def test_repeated_execution_no_permit_leak():
    controller = InferenceConcurrencyController()

    for _ in range(1000):
        with controller.acquire():
            assert controller.snapshot()["active"] == 1

    state = controller.snapshot()

    assert state["accepted"] == 1000
    assert state["completed"] == 1000
    assert state["active"] == 0
    assert state["available"] == 1
    assert state["peak"] == 1
    assert state["rejected"] == 0
    assert state["failed"] == 0
