import csv
import json
import re
import sys
from pathlib import Path
from typing import Iterable

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"
CATEGORIES = ("Bug", "Question", "Feature Request")
CSV_COLUMNS = ("filename", "category", "explanation")


class ClassificationError(Exception):
    """Raised when a report cannot be classified."""


def build_prompt(report_text: str) -> str:
    return (
        "Classify the following software report into exactly one of these categories: "
        "Bug, Question, or Feature Request.\n\n"
        "Return only a valid JSON object with exactly these keys:\n"
        '- "category": one of Bug, Question, or Feature Request\n'
        '- "explanation": a short explanation of the classification\n\n'
        "Do not add any text outside the JSON object.\n\n"
        f"Report:\n{report_text}"
    )


def parse_model_response(response_text: str) -> tuple[str, str]:
    """Extract and validate a category and explanation from a model response."""
    text = response_text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ClassificationError(
                "Invalid model response: response was not a JSON object."
            )
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ClassificationError(
                "Invalid model response: response did not contain valid JSON."
            ) from exc

    if not isinstance(parsed, dict):
        raise ClassificationError("Invalid model response: JSON was not an object.")

    category = parsed.get("category")
    explanation = parsed.get("explanation")

    if not isinstance(category, str):
        raise ClassificationError("Invalid model response: category is missing.")

    normalized_category = next(
        (valid for valid in CATEGORIES if valid.lower() == category.strip().lower()),
        None,
    )
    if normalized_category is None:
        raise ClassificationError(
            "Invalid model response: category must be Bug, Question, or Feature Request."
        )

    if not isinstance(explanation, str) or not explanation.strip():
        raise ClassificationError(
            "Invalid model response: explanation is missing or empty."
        )

    return normalized_category, " ".join(explanation.strip().split())


def classify_report(
    report_text: str,
    model: str = MODEL,
    ollama_url: str = OLLAMA_URL,
    timeout: int = 60,
) -> tuple[str, str]:
    payload = {
        "model": model,
        "prompt": build_prompt(report_text),
        "stream": False,
        "format": "json",
    }

    try:
        response = requests.post(ollama_url, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.Timeout as exc:
        raise ClassificationError(
            f"Ollama request timed out after {timeout} seconds."
        ) from exc
    except requests.RequestException as exc:
        raise ClassificationError(f"Could not connect to Ollama: {exc}") from exc

    try:
        response_data = response.json()
    except requests.JSONDecodeError as exc:
        raise ClassificationError(
            "Invalid Ollama response: the server did not return JSON."
        ) from exc

    response_text = response_data.get("response")
    if not isinstance(response_text, str):
        raise ClassificationError(
            "Invalid Ollama response: the 'response' field is missing."
        )

    return parse_model_response(response_text)


def read_reports(reports_dir: Path) -> Iterable[tuple[str, str]]:
    for report_path in sorted(reports_dir.glob("*.txt"), key=lambda path: path.name.lower()):
        try:
            yield report_path.name, report_path.read_text(encoding="utf-8")
        except OSError as exc:
            yield report_path.name, f"__READ_ERROR__:{exc}"


def write_results(results: Iterable[tuple[str, str, str]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for filename, category, explanation in results:
            writer.writerow(
                {
                    "filename": filename,
                    "category": category,
                    "explanation": explanation,
                }
            )


def process_reports(reports_dir: Path, model: str = MODEL) -> list[tuple[str, str, str]]:
    results: list[tuple[str, str, str]] = []

    for filename, report_text in read_reports(reports_dir):
        if report_text.startswith("__READ_ERROR__:"):
            results.append(
                (
                    filename,
                    "",
                    f"Error reading report: {report_text.split(':', 1)[1]}",
                )
            )
            continue

        try:
            category, explanation = classify_report(report_text, model=model)
            results.append((filename, category, explanation))
        except ClassificationError as exc:
            results.append((filename, "", f"Error: {exc}"))
        except Exception as exc:
            results.append(
                (
                    filename,
                    "",
                    f"Unexpected error during classification: {exc}",
                )
            )

    return results


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    reports_dir = project_dir / "reports"

    if not reports_dir.exists():
        print(f"Error: reports folder not found at {reports_dir}", file=sys.stderr)
        return 1

    results = process_reports(reports_dir)
    output_path = reports_dir / "classification_results.csv"
    write_results(results, output_path)

    print(f"Classification complete. Results saved to {output_path}")
    for filename, category, explanation in results:
        status = category if category else "Unclassified"
        print(f"{filename}: {status} - {explanation}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
