# AI Report Classifier

A Python command-line project that reads text reports and uses a locally running
Ollama model (`qwen2.5:3b`) to classify each one as:

- `Bug`
- `Question`
- `Feature Request`

Each result includes a short explanation. Output is written to
`reports/classification_results.csv` with the columns `filename`, `category`, and
`explanation`.

## Requirements

- Python 3.10 or newer
- Ollama running locally
- The model available locally:

  ```text
  ollama pull qwen2.5:3b
  ```

Install Python dependencies only after reviewing `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

## Usage

Place `.txt` files in the `reports` folder, then run:

```powershell
python main.py
```

The program processes files alphabetically and creates
`reports/classification_results.csv`.

## Error behavior

Missing reports, unreadable files, Ollama connection failures, timeouts, and
invalid model responses are reported without stopping the rest of the batch.
For these cases, `category` is left blank and the explanation describes the
error. Successful classifications always use exactly one of the three allowed
categories.

## Tests

After installing the test dependency, run:

```powershell
python -m pytest
```
