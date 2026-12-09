
import json
import sys

from pathlib import Path
from unittest.mock import Mock

import pytest

from evaluation import run_comparative_evaluation as runner


@pytest.fixture
def custom_dataset(tmp_path):
    path = tmp_path / "holdout_cases.json"

    cases = [
        {
            "case_id": "HOLD001",
            "category": "technical_incident",
            "difficulty": "medium",
            "input": "Investigate the reported database timeout.",
            "reference_context": [
                "Database connection timeout was reported."
            ],
            "expected_behaviour": [
                "Preserve the reported observation."
            ],
            "expected_category": "technical_incident",
            "should_escalate": False,
        }
    ]

    path.write_text(
        json.dumps(cases),
        encoding="utf-8",
    )

    return path


def run_main(monkeypatch, arguments):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_comparative_evaluation"] + arguments,
    )
    runner.main()


def test_default_report_metadata():
    report = runner.build_report(
        case_results=[],
        total_dataset_cases=10,
        run_faithfulness=True,
    )

    assert report["dataset_type"] == "adapted_golden_regression"
    assert report["dataset_path"] == str(runner.DATASET_PATH)


def test_holdout_report_metadata(custom_dataset):
    report = runner.build_report(
        case_results=[],
        total_dataset_cases=1,
        run_faithfulness=True,
        dataset_type="synthetic_holdout",
        dataset_path=custom_dataset,
    )

    assert report["dataset_type"] == "synthetic_holdout"
    assert report["dataset_path"] == str(custom_dataset)


def test_holdout_report_limitation():
    report = runner.build_report(
        case_results=[],
        total_dataset_cases=15,
        run_faithfulness=True,
        dataset_type="synthetic_holdout",
    )

    assert any(
        "Separate synthetic holdout" in item
        for item in report["limitations"]
    )

    assert not any(
        "Development regression dataset" in item
        for item in report["limitations"]
    )


def test_custom_report_limitation():
    report = runner.build_report(
        case_results=[],
        total_dataset_cases=1,
        run_faithfulness=False,
        dataset_type="custom",
    )

    assert any(
        "independence and provenance" in item
        for item in report["limitations"]
    )


def test_default_dataset_cannot_be_holdout(
    monkeypatch,
    capsys,
):
    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            ["--dataset-type", "synthetic_holdout"],
        )

    assert exc.value.code == 2
    assert "cannot be classified" in capsys.readouterr().err


def test_custom_dataset_protects_default_report(
    monkeypatch,
    capsys,
    custom_dataset,
):
    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            ["--dataset", str(custom_dataset)],
        )

    assert exc.value.code == 2
    assert "separate --output" in capsys.readouterr().err


def test_output_cannot_overwrite_dataset(
    monkeypatch,
    capsys,
    custom_dataset,
):
    original = custom_dataset.read_bytes()

    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            [
                "--dataset", str(custom_dataset),
                "--output", str(custom_dataset),
            ],
        )

    assert exc.value.code == 2
    assert "cannot overwrite" in capsys.readouterr().err
    assert custom_dataset.read_bytes() == original


def test_missing_dataset_rejected(
    monkeypatch,
    capsys,
    tmp_path,
):
    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            [
                "--dataset", str(tmp_path / "missing.json"),
                "--output", str(tmp_path / "report.json"),
            ],
        )

    assert exc.value.code == 2
    assert "Unable to load dataset" in capsys.readouterr().err


def test_invalid_json_dataset_rejected(
    monkeypatch,
    capsys,
    tmp_path,
):
    dataset = tmp_path / "invalid.json"
    dataset.write_text("{invalid", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            [
                "--dataset", str(dataset),
                "--output", str(tmp_path / "report.json"),
            ],
        )

    assert exc.value.code == 2
    assert "Unable to load dataset" in capsys.readouterr().err


def test_empty_dataset_rejected(
    monkeypatch,
    capsys,
    tmp_path,
):
    dataset = tmp_path / "empty.json"
    dataset.write_text("[]", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            [
                "--dataset", str(dataset),
                "--output", str(tmp_path / "report.json"),
            ],
        )

    assert exc.value.code == 2
    assert "non-empty list" in capsys.readouterr().err


def test_unknown_holdout_case_rejected(
    monkeypatch,
    capsys,
    custom_dataset,
    tmp_path,
):
    with pytest.raises(SystemExit) as exc:
        run_main(
            monkeypatch,
            [
                "--dataset", str(custom_dataset),
                "--output", str(tmp_path / "report.json"),
                "--case-id", "UNKNOWN",
            ],
        )

    assert exc.value.code == 2
    assert "Unknown case ID" in capsys.readouterr().err


@pytest.mark.parametrize(
    "dataset_arguments,expected_type",
    [
        ([], "custom"),
        (
            ["--dataset-type", "synthetic_holdout"],
            "synthetic_holdout",
        ),
        (
            ["--dataset-type", "custom"],
            "custom",
        ),
    ],
)
def test_custom_dataset_execution(
    monkeypatch,
    custom_dataset,
    tmp_path,
    dataset_arguments,
    expected_type,
):
    output = tmp_path / "report.json"

    retriever = Mock()
    retriever_factory = Mock(return_value=retriever)

    pair_result = {"case_id": "HOLD001"}
    evaluate_pair = Mock(return_value=pair_result)

    build_report = Mock(
        return_value={
            "summary": {},
            "retrieval_summary": {},
        }
    )

    monkeypatch.setattr(
        runner,
        "AdvancedRetriever",
        retriever_factory,
    )
    monkeypatch.setattr(
        runner,
        "evaluate_case_pair",
        evaluate_pair,
    )
    monkeypatch.setattr(
        runner,
        "build_report",
        build_report,
    )

    original = custom_dataset.read_bytes()

    run_main(
        monkeypatch,
        [
            "--dataset", str(custom_dataset),
            "--output", str(output),
            "--skip-faithfulness",
        ] + dataset_arguments,
    )

    retriever_factory.assert_called_once()
    evaluate_pair.assert_called_once()

    pair_kwargs = evaluate_pair.call_args.kwargs

    assert pair_kwargs["case"]["case_id"] == "HOLD001"
    assert pair_kwargs["retriever"] is retriever
    assert pair_kwargs["run_faithfulness"] is False

    report_kwargs = build_report.call_args.kwargs

    assert report_kwargs["dataset_type"] == expected_type
    assert report_kwargs["dataset_path"] == custom_dataset
    assert report_kwargs["total_dataset_cases"] == 1
    assert report_kwargs["case_results"] == [pair_result]

    assert output.exists()
    assert custom_dataset.read_bytes() == original
