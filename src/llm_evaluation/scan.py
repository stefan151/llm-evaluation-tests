"""Scan a table and evaluate the model on the findings using MCP."""

import argparse
import csv
import io
import json
import logging
import sqlite3
from contextlib import closing
from importlib.resources import as_file, files
from itertools import islice
from math import isfinite
from pathlib import Path
from typing import TextIO
from urllib.parse import urlsplit
from urllib.request import urlopen

from jsonschema import ValidationError
from openai import APIConnectionError, APITimeoutError, OpenAIError

from llm_evaluation.cases import hash_cases
from llm_evaluation.quality import LAYERS, Cell, Row
from llm_evaluation.reporting import DEFAULT_REPORT_DIR, report_run, write_report
from llm_evaluation.runner import evaluation_exit_code, run_evals
from llm_evaluation.scan_alerts import build_scan_cases
from llm_evaluation.settings import load_model_settings
from llm_evaluation.summary import summarize_run

LOGGER = logging.getLogger(__name__)
MAX_DATASET_ROWS = 10_000


def _cell(value: object, row_number: int, column: str) -> Cell:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (str, int)) or (isinstance(value, float) and isfinite(value)):
        return value
    raise ValueError(f"Row {row_number}, column {column!r}, must contain a scalar value or null.")


def _read_csv(stream: TextIO, limit: int) -> tuple[list[str], list[Row], bool]:
    """Read the header and rows, keeping nonblank CSV cells as text."""
    reader = csv.reader(stream, strict=True)
    columns = next(reader, [])
    if not columns or any(not column.strip() for column in columns) or len(set(columns)) != len(columns):
        raise ValueError("CSV must have distinct, nonempty column names in the first row.")
    rows: list[Row] = []
    for row_number, row in enumerate(islice(reader, limit), start=1):
        if len(row) != len(columns):
            raise ValueError(f"CSV data row {row_number} has {len(row)} fields. Expected {len(columns)}.")
        rows.append(tuple(value if value.strip() else None for value in row))
    try:
        truncated = len(rows) == limit and next(reader, None) is not None
    except csv.Error:
        # A malformed row after the prefix still means the input was truncated.
        truncated = True
    return columns, rows, truncated


def _read_json(stream: TextIO, limit: int) -> tuple[list[str], list[Row], bool]:
    """Turn JSON records into rows with the same column order."""
    document = json.load(stream)
    records = document.get("rows") if isinstance(document, dict) else document
    if not isinstance(records, list):
        raise ValueError('JSON must contain an array of objects or a {"rows": [...]} object.')
    truncated = len(records) > limit
    records = records[:limit]
    if any(not isinstance(record, dict) for record in records):
        raise ValueError('JSON must contain an array of objects or a {"rows": [...]} object.')
    # Fields can first appear in later records. Earlier rows get a missing cell for them.
    columns = list(dict.fromkeys(column for record in records for column in record))
    rows = [
        tuple(_cell(record.get(column), row_number, column) for column in columns)
        for row_number, record in enumerate(records, start=1)
    ]
    return columns, rows, truncated


READERS = {"csv": _read_csv, "json": _read_json}


def _read_sqlite(path: Path, table: str, limit: int) -> tuple[list[str], list[Row], bool]:
    """Read one table or view through a read-only SQLite connection."""
    # Quote the whole name so spaces and embedded quotes work in table names.
    identifier = '"' + table.replace('"', '""') + '"'
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        result = connection.execute(f"SELECT * FROM {identifier} LIMIT ?", (limit + 1,))
        columns = [column[0] for column in result.description]
        rows = [
            tuple(_cell(value, row_number, column) for column, value in zip(columns, row, strict=True))
            for row_number, row in enumerate(islice(result, limit), start=1)
        ]
        truncated = result.fetchone() is not None
    return columns, rows, truncated


def _read_table(
    source: str, file_format: str | None, table: str | None, limit: int
) -> tuple[str, list[str], list[Row], bool]:
    """Return the dataset name, column names, and rows from any supported source."""
    if "://" in source:
        url = urlsplit(source)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("Dataset URL must use HTTP or HTTPS.")
        if table is not None:
            raise ValueError("--table requires a local SQLite database file.")
        path = Path(url.path)
        LOGGER.debug("Fetching dataset %r over %s", path.name or "download", url.scheme.upper())
        with urlopen(source, timeout=30) as response:
            content_type = response.headers.get_content_type()
            LOGGER.debug("Dataset response content type is %r", content_type)
            if content_type in {"text/html", "application/xhtml+xml"}:
                raise ValueError("Dataset URL returned a webpage. Supply a URL that returns CSV or JSON.")
            if file_format is None:
                # API URLs often have no file extension. Use the response type when it identifies the format.
                if content_type == "application/json" or content_type.endswith("+json"):
                    file_format = "json"
                elif content_type in {"application/csv", "text/csv"}:
                    file_format = "csv"
            with io.TextIOWrapper(response, encoding="utf-8-sig", newline="") as stream:
                return path.name or "download", *_read_stream(stream, path, file_format, limit)

    path = Path(source)
    if table is not None:
        LOGGER.debug("Reading table or view %r from SQLite file %r", table, path.name)
        return f"{path.name}/{table}", *_read_sqlite(path, table, limit)
    LOGGER.debug("Opening local dataset %r", path.name)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return path.name, *_read_stream(stream, path, file_format, limit)


def _read_stream(stream: TextIO, path: Path, file_format: str | None, limit: int) -> tuple[list[str], list[Row], bool]:
    format_name = file_format or path.suffix.lower().lstrip(".")
    if format_name not in READERS:
        raise ValueError("Use --format csv or --format json for an unnamed format, or --table for SQLite.")
    LOGGER.debug("Parsing %s rows", format_name.upper())
    return READERS[format_name](stream, limit)


def _evaluate_dataset(
    dataset: str, columns: list[str], rows: list[Row], findings: dict, api: str, prompt: str, rules: dict, rules_path: Path,
    *, batch_rows: int | None = None, repeat: int = 1,
) -> tuple[dict, dict[str, dict]]:
    cases = build_scan_cases(dataset, columns, rows, findings, rules, batch_rows=batch_rows)
    settings = load_model_settings()
    LOGGER.debug("Evaluating %d cases from a table of %d rows", len(cases), len(rows))
    evaluation, diagnostics = run_evals(cases, hash_cases(cases), settings, api, prompt, rules_path=rules_path,
                                        repeat=repeat)
    evaluation["passed"] = sum(not case["failures"] for case in evaluation["cases"])
    return evaluation, diagnostics


def main(argv: list[str]) -> int:
    """Compare the model's answers with Python's checks on the same dataset."""
    catalog = files("llm_evaluation").joinpath("data").joinpath("quality_layers.json")
    rules = {rule["check"]: rule for rule in json.loads(catalog.read_text(encoding="utf-8"))}
    parser = argparse.ArgumentParser(
        prog="python -m llm_evaluation scan",
        description=__doc__,
        epilog="\n".join(f"{name:<11}{rules[name]['description']}" for name in LAYERS),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="CSV or JSON file or URL, or a local SQLite file")
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument("--format", choices=READERS, help="Set the format when it cannot be detected")
    source_options.add_argument("--table", help="Read this table or view from a local SQLite database")
    parser.add_argument("--layer", choices=LAYERS, help="Run one layer. By default, run all layers")
    parser.add_argument("--columns", nargs="+", help="Limit the scan to these columns")
    parser.add_argument(
        "--max-rows", type=int, default=MAX_DATASET_ROWS,
        help="Use the first N rows for both Python and the model (default: %(default)s)",
    )
    parser.add_argument("--api", choices=("chat", "responses"), default="chat")
    parser.add_argument("--prompt", choices=("baseline", "candidate"), default="candidate")
    parser.add_argument("--batch-rows", type=int, help="Split only the missing-value check into batches of this size")
    parser.add_argument("--repeat", type=int, default=1, help="Run the same cases again to measure consistency")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Save run files under this folder (default: %(default)s)")
    parser.add_argument("--debug", action="store_true", help="Show parsing, rule lookup, and grading on stderr")
    args = parser.parse_args(argv)

    try:
        with report_run("scan", args.report_dir, args.debug) as run_dir:
            if not 1 <= args.max_rows <= MAX_DATASET_ROWS:
                raise ValueError(f"--max-rows must be between 1 and {MAX_DATASET_ROWS:,}.")
            if args.batch_rows is not None and args.batch_rows < 1:
                raise ValueError("--batch-rows must be positive.")
            LOGGER.info("Row limit=%d, API=%s, prompt=%s", args.max_rows, args.api, args.prompt)
            dataset, columns, rows, truncated = _read_table(args.dataset, args.format, args.table, args.max_rows)
            LOGGER.debug("Parsed %d rows and %d columns from %r", len(rows), len(columns), dataset)
            if truncated:
                LOGGER.info("Both sides will use the first %d rows of a larger input", args.max_rows)
            if args.columns:
                unknown_columns = set(args.columns) - set(columns)
                if unknown_columns:
                    raise ValueError(f"Unknown columns: {', '.join(sorted(unknown_columns))}.")
                # Project the rows once so every layer uses the same column selection.
                selected = list(dict.fromkeys(args.columns))
                indexes = [columns.index(column) for column in selected]
                columns = selected
                rows = [tuple(row[index] for index in indexes) for row in rows]
            if args.debug:
                for row_number, row in enumerate(rows[:3], start=1):
                    LOGGER.debug("Parsed row %d (up to 8 columns): %.400r", row_number, dict(zip(columns[:8], row[:8], strict=True)))
            layers = [args.layer] if args.layer else LAYERS
            if not columns or not rows:
                raise ValueError("The dataset needs at least one column and one data row for model evaluation.")
            LOGGER.debug("Running layers %s on columns %r", ", ".join(layers), columns)
            findings = {name: LAYERS[name](columns, rows) for name in layers}
            with as_file(catalog) as rules_path:
                evaluation, diagnostics = _evaluate_dataset(
                    dataset, columns, rows, findings, args.api, args.prompt, rules, rules_path,
                    batch_rows=args.batch_rows, repeat=args.repeat,
                )
            report = {
                "dataset": dataset,
                "rows_scanned": len(rows),
                "input": {"row_limit": args.max_rows, "truncated": truncated,
                          "profile_batch_rows": args.batch_rows, "columns": columns},
                "model_evaluation": evaluation,
            }
            report_json = json.dumps(report, indent=2, allow_nan=False)
            write_report(run_dir / "report.json", report_json)
            write_report(run_dir / "summary.txt", summarize_run(report, diagnostics, findings))
            LOGGER.info("Graded %d checks on %d rows, %d passed", len(evaluation["cases"]), len(rows), evaluation["passed"])
    except APITimeoutError:
        parser.error("The model request timed out. Retry with a lower --max-rows limit or fewer columns.")
    except APIConnectionError:
        parser.error("Could not connect to the model endpoint. Start the configured model server and retry.")
    except ValidationError as error:
        parser.error(error.message)
    except (OSError, ValueError, csv.Error, sqlite3.Error, RuntimeError, OpenAIError) as error:
        parser.error(str(error))

    print(report_json)
    return evaluation_exit_code(evaluation)
