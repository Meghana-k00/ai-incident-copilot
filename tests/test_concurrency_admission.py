"""Validate concurrency and guarded LLM admission."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import monotonic, sleep
from unittest.mock import Mock, patch
from urllib.error import URLError

import pytest
from pydantic import BaseModel

from src.llm_client import (
    OllamaClient,
    LLMAdmissionError,
    LLMConnectionError,
)

from src.concurrency import (
    InferenceConcurrencyController,
    InferenceCapacityError,
    InferenceQueueTimeoutError,
)

from src.execution_budget import execution_deadline


class TestOutputSchema(BaseModel):
    __test__ = False
    answer: str


PROMPT = "Analyze the incident."


@contextmanager
def budget(seconds):
    token = execution_deadline.set(
        monotonic() + seconds
    )

    try:
        yield
    finally:
        execution_deadline.reset(token)


@pytest.fixture
def guarded_transport():
    guard = Mock()

    client = OllamaClient(
        admission_guard=guard,
        max_retries=0,
    )

    opener = Mock()

    with patch(
        "src.llm_client.urllib.request.build_opener",
        return_value=opener,
    ):
        yield client, guard, opener


def test_capacity_rejection_preserves_guard(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController()

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with controller.acquire():
            with pytest.raises(InferenceCapacityError):
                client.generate_structured(
                    PROMPT, TestOutputSchema
                )

    guard.assert_not_called()
    opener.open.assert_not_called()

    assert controller.snapshot()["active"] == 0
    assert controller.snapshot()["rejected"] == 1


def test_queue_full_preserves_guard(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=5,
    )

    def waiting_request():
        with controller.acquire():
            pass

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with controller.acquire():
                future = pool.submit(waiting_request)

                deadline = monotonic() + 3

                while (
                    controller.queue_snapshot()["waiting"] != 1
                ):
                    assert monotonic() < deadline
                    sleep(0.001)

                with pytest.raises(InferenceCapacityError):
                    client.generate_structured(
                        PROMPT, TestOutputSchema
                    )

            future.result(timeout=5)

    guard.assert_not_called()
    opener.open.assert_not_called()

    assert controller.queue_snapshot()["queue_full"] == 1
    assert controller.snapshot()["active"] == 0


def test_queue_timeout_preserves_guard(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=0.1,
    )

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with controller.acquire():
            with pytest.raises(InferenceQueueTimeoutError):
                client.generate_structured(
                    PROMPT, TestOutputSchema
                )

    guard.assert_not_called()
    opener.open.assert_not_called()

    assert controller.queue_snapshot()["waiting"] == 0
    assert controller.queue_snapshot()["queue_timeouts"] == 1
    assert controller.snapshot()["active"] == 0


def test_expired_deadline_preserves_guard(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController()

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with budget(-1):
            with pytest.raises(TimeoutError):
                client.generate_structured(
                    PROMPT, TestOutputSchema
                )

    guard.assert_not_called()
    opener.open.assert_not_called()

    assert controller.snapshot()["accepted"] == 0
    assert controller.snapshot()["active"] == 0


def test_waiting_deadline_preserves_guard(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController(
        max_queue_size=1,
        queue_timeout=10,
    )

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with controller.acquire():
            with budget(0.1):
                with pytest.raises(TimeoutError):
                    client.generate_structured(
                        PROMPT, TestOutputSchema
                    )

    guard.assert_not_called()
    opener.open.assert_not_called()

    assert controller.queue_snapshot()["waiting"] == 0
    assert controller.snapshot()["active"] == 0


def test_guard_executes_inside_acquired_capacity(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController()

    def validate_guard(prompt):
        assert controller.snapshot()["active"] == 1

    guard.side_effect = validate_guard

    opener.open.side_effect = URLError(
        "Simulated connection failure"
    )

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with pytest.raises(LLMConnectionError):
            client.generate_structured(
                PROMPT, TestOutputSchema
            )

    guard.assert_called_once_with(PROMPT)
    opener.open.assert_called_once()

    assert controller.snapshot()["active"] == 0
    assert controller.snapshot()["available"] == 1
    assert controller.snapshot()["failed"] == 1


def test_guard_rejection_releases_capacity(
    guarded_transport,
):
    client, guard, opener = guarded_transport

    controller = InferenceConcurrencyController()

    guard.side_effect = LLMAdmissionError(
        "Simulated admission rejection"
    )

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with pytest.raises(LLMAdmissionError):
            client.generate_structured(
                PROMPT, TestOutputSchema
            )

    guard.assert_called_once()
    opener.open.assert_not_called()

    assert controller.snapshot()["active"] == 0
    assert controller.snapshot()["available"] == 1
    assert controller.snapshot()["failed"] == 1


def test_capacity_rejection_does_not_retry():
    controller = InferenceConcurrencyController()

    client = OllamaClient(max_retries=2)

    with patch(
        "src.llm_client.inference_controller",
        controller,
    ):
        with patch(
            "src.llm_client.urllib.request.urlopen"
        ) as transport:
            with controller.acquire():
                with pytest.raises(InferenceCapacityError):
                    client.generate_structured(
                        PROMPT, TestOutputSchema
                    )

            transport.assert_not_called()

    assert controller.snapshot()["rejected"] == 1
    assert controller.snapshot()["active"] == 0

@pytest.mark.parametrize(
    "error_type",
    [
        InferenceCapacityError,
        InferenceQueueTimeoutError,
        TimeoutError,
        RuntimeError,
    ],
)
def test_overload_failure_blocks_fallback(error_type):
    from src.model_router import (
        classify_recovery_failure,
        RecoveryStatus,
        RecoveryReason,
    )

    error = error_type("Simulated execution failure")

    decision = classify_recovery_failure(error)

    assert decision.status == RecoveryStatus.BLOCKED
    assert (
        decision.reason
        == RecoveryReason.NON_RECOVERABLE_FAILURE
    )
    assert decision.candidate_allowed is False
