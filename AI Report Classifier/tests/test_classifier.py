import csv
import json
from unittest.mock import Mock, patch

import pytest
import requests

import main


def test_parse_model_response_accepts_valid_json():
    response = json.dumps(
        {
            "category": "Bug",
            "explanation": "The report describes an application failure.",
        }
    )

    category, explanation = main.parse_model_response(response)

    assert category == "Bug"
    assert explanation == "The report describes an application failure."


def test_parse_model_response_accepts_case_and_code_fence():
    response = """```json
    {"category": " feature request ", "explanation": "  It proposes  new dark mode. "}
    ```"""

    category, explanation = main.parse_model_response(response)

    assert category == "Feature Request"
    assert explanation == "It proposes new dark mode."


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("not json", "not a JSON object"),
        ('{"category":"Invalid","explanation":"Bad"}', "category must be"),
        ('{"category":"Bug"}', "explanation"),
    ],
)
def test_parse_model_response_rejects_invalid_response(response, message):
    with pytest.raises(main.ClassificationError, match=message):
        main.parse_model_response(response)


def test_classify_report_uses_ollama(monkeypatch):
    http_response = Mock()
    http_response.raise_for_status.return_value = None
    http_response.json.return_value = {
        "response": json.dumps(
            {
                "category": "Question",
                "explanation": "The user asks how to complete a task.",
            }
        )
    }

    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: http_response,
    )

    assert main.classify_report("How do I export?") == (
        "Question",
        "The user asks how to complete a task.",
    )


def test_classify_report_handles_connection_error(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("server unavailable")

    monkeypatch.setattr(requests, "post", fail)

    with pytest.raises(main.ClassificationError, match="Could not connect"):
        main.classify_report("A report")


def test_write_results_creates_csv(tmp_path):
    output = tmp_path / "results.csv"
    main.write_results(
        [
            ("bug.txt", "Bug", "An error is reported."),
            ("question.txt", "", "Error: model unavailable."),
        ],
        output,
    )

    with output.open("r", encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert rows == [
        {
            "filename": "bug.txt",
            "category": "Bug",
            "explanation": "An error is reported.",
        },
        {
            "filename": "question.txt",
            "category": "",
            "explanation": "Error: model unavailable.",
        },
    ]
