"""REST API inference overload protection tests."""

from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from src.main import app

from src.concurrency import (
    InferenceCapacityError,
    InferenceQueueTimeoutError,
)


@pytest.mark.parametrize(
    "architecture,investigator",
    [
        ("single_agent", "investigate_incident"),
        ("multi_agent", "investigate_incident_multi_agent"),
    ],
)
@pytest.mark.parametrize(
    "error_type,expected_message",
    [
        (
            InferenceCapacityError,
            "Inference capacity exhausted. Please retry later.",
        ),
        (
            InferenceQueueTimeoutError,
            "Inference queue wait expired. Please retry later.",
        ),
    ],
)
def test_rest_overload_response(
    architecture,
    investigator,
    error_type,
    expected_message,
):
    sensitive_message = "internal-sensitive-test-marker"

    incident = Mock()

    with patch(
        "src.main.database.get_incident_by_id",
        return_value=incident,
    ):
        with patch(
            f"src.main.{investigator}",
            side_effect=error_type(sensitive_message),
        ) as mocked_investigator:

            client = TestClient(app)

            response = client.post(
                "/incidents/1/investigate",
                params={"architecture": architecture},
            )

    assert response.status_code == 503

    assert response.json() == {
        "detail": expected_message
    }

    assert response.headers["Retry-After"] == "10"

    assert sensitive_message not in response.text

    mocked_investigator.assert_called_once()


def test_existing_runtime_error_response_preserved():
    incident = Mock()

    with patch(
        "src.main.database.get_incident_by_id",
        return_value=incident,
    ):
        with patch(
            "src.main.investigate_incident",
            side_effect=RuntimeError(
                "Existing runtime failure"
            ),
        ):
            client = TestClient(app)

            response = client.post(
                "/incidents/1/investigate"
            )

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Existing runtime failure"
    }

    assert "Retry-After" not in response.headers


def test_missing_incident_response_preserved():
    with patch(
        "src.main.database.get_incident_by_id",
        return_value=None,
    ):
        with patch(
            "src.main.investigate_incident"
        ) as investigator:

            client = TestClient(app)

            response = client.post(
                "/incidents/999999/investigate"
            )

    assert response.status_code == 404

    assert response.json() == {
        "detail": "Incident not found"
    }

    investigator.assert_not_called()
