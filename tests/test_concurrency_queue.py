"""Tests for bounded FIFO inference queuing."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import pytest

from src.concurrency import (
    InferenceConcurrencyController,
    InferenceCapacityError,
    InferenceQueueTimeoutError,
    inference_controller,
)


def wait_until(predicate, timeout=3):
    deadline = monotonic() + timeout

    while not predicate():
        if monotonic() >= deadline:
            pytest.fail("Expected queue state not reached")

        sleep(0.001)


@pytest.mark.parametrize(
    "size", [-1, True, False, 1.5, "2", None]
)
def test_invalid_queue_size(size):
    with pytest.raises(ValueError):
        InferenceConcurrencyController(
            max_queue_size=size
        )


@pytest.mark.parametrize(
    "timeout",
    [0, -1, True, False, "10", None,
     float("inf"), float("nan")]
)
def test_invalid_queue_timeout(timeout):
    with pytest.raises(ValueError):
        InferenceConcurrencyController(
            queue_timeout=timeout
        )


def test_default_queue_disabled():
    controller = InferenceConcurrencyController()

    assert (
        controller.queue_snapshot()
        ["max_queue_size"] == 0
    )


def test_shared_application_queue_configuration():
    state = inference_controller.snapshot()
    queue = inference_controller.queue_snapshot()

    assert state["max_concurrent"] == 1
    assert queue["max_queue_size"] == 2
    assert queue["queue_timeout"] == 10.0


def test_initial_queue_metrics():
    controller = InferenceConcurrencyController(
        max_queue_size=2
    )

    assert controller.queue_snapshot() == {
        "max_queue_size": 2,
        "queue_timeout": 10.0,
        "waiting": 0,
        "queued": 0,
        "peak_waiting": 0,
        "queue_full": 0,
        "queue_timeouts": 0,
    }


def test_waiting_request_admitted():
    controller = InferenceConcurrencyController(
        max_queue_size=1
    )

    entered = Event()

    def worker():
        with controller.acquire():
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            wait_until(
                lambda: controller.queue_snapshot()
                ["waiting"] == 1
            )

            assert not entered.is_set()

        future.result(timeout=5)

    assert entered.is_set()
    assert controller.snapshot()["completed"] == 2
    assert controller.queue_snapshot()["waiting"] == 0


def test_fifo_ordering():
    controller = InferenceConcurrencyController(
        max_queue_size=3
    )

    order = []

    def worker(number):
        with controller.acquire():
            order.append(number)

    with ThreadPoolExecutor(max_workers=3) as pool:
        with controller.acquire():
            futures = []

            for number in range(1, 4):
                futures.append(
                    pool.submit(worker, number)
                )

                wait_until(
                    lambda: controller.queue_snapshot()
                    ["waiting"] == number
                )

            assert order == []

        for future in futures:
            future.result(timeout=5)

    assert order == [1, 2, 3]
    assert controller.snapshot()["peak"] == 1
    assert controller.queue_snapshot()["waiting"] == 0


def test_queue_full_rejection():
    controller = InferenceConcurrencyController(
        max_queue_size=1
    )

    def worker():
        with controller.acquire():
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            wait_until(
                lambda: controller.queue_snapshot()
                ["waiting"] == 1
            )

            with pytest.raises(InferenceCapacityError):
                with controller.acquire():
                    pytest.fail("Queue limit exceeded")

        future.result(timeout=5)

    assert controller.queue_snapshot()["queue_full"] == 1
    assert controller.snapshot()["rejected"] == 1


def test_queue_timeout_cleanup():
    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=0.1,
    )

    def worker():
        with controller.acquire():
            pytest.fail("Expired request admitted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with controller.acquire():
            future = pool.submit(worker)

            with pytest.raises(InferenceQueueTimeoutError):
                future.result(timeout=5)

            assert (
                controller.queue_snapshot()["waiting"] == 0
            )

    assert controller.queue_snapshot()["queue_timeouts"] == 1
    assert controller.snapshot()["rejected"] == 1

    with controller.acquire():
        pass

    assert controller.snapshot()["available"] == 1


def test_failure_releases_waiting_request():
    controller = InferenceConcurrencyController(
        max_queue_size=1
    )

    def worker():
        with controller.acquire():
            return "completed"

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError):
            with controller.acquire():
                future = pool.submit(worker)

                wait_until(
                    lambda: controller.queue_snapshot()
                    ["waiting"] == 1
                )

                raise RuntimeError("Simulated failure")

        assert future.result(timeout=5) == "completed"

    state = controller.snapshot()

    assert state["failed"] == 1
    assert state["completed"] == 1
    assert state["active"] == 0
    assert state["available"] == 1


def test_queue_metrics_consistency():
    controller = InferenceConcurrencyController(
        max_queue_size=2
    )

    def worker():
        with controller.acquire():
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        with controller.acquire():
            futures = []

            for count in range(1, 3):
                futures.append(pool.submit(worker))

                wait_until(
                    lambda: controller.queue_snapshot()
                    ["waiting"] == count
                )

            with pytest.raises(InferenceCapacityError):
                with controller.acquire():
                    pass

        for future in futures:
            future.result(timeout=5)

    state = controller.snapshot()
    queue = controller.queue_snapshot()

    assert state["accepted"] == 3
    assert state["completed"] == 3
    assert state["rejected"] == 1
    assert state["active"] == 0
    assert state["available"] == 1

    assert queue["queued"] == 2
    assert queue["peak_waiting"] == 2
    assert queue["queue_full"] == 1
    assert queue["queue_timeouts"] == 0
    assert queue["waiting"] == 0
