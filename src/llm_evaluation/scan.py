"""Load a table and run data-quality layers from the command line."""

import argparse
import csv
import io
import json
import sqlite3
from contextlib import closing
from importlib.resources import files
from math import isfinite
from pathlib import Path
from typing import TextIO
from urllib.parse import urlsplit
from urllib.request import urlopen

from llm_evaluation.quality import LAYERS, Cell, Row


def _cell(value: object, row_number: int, column: str) -> Cell:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (str, int)) or (isinstance(value, float) and isfinite(value)):
        return value
    raise ValueError(f"Row {row_number}, column {column!r}, must contain a scalar value or null.")


def _read_csv(stream: TextIO) -> tuple[list[str], list[Row]]:
    """Read the header and rows, keeping nonblank CSV cells as text."""
    reader = csv.reader(stream, strict=True)
    columns = next(reader, [])
    if not columns or any(not column.strip() for column in columns) or len(set(columns)) != len(columns):
        raise ValueError("CSV must have distinct, nonempty column names in the first row.")
    rows = []
    for row_number, row in enumerate(reader, start=1):
        if len(row) != len(columns):
            raise ValueError(f"CSV data row {row_number} has {len(row)} fields. Expected {len(columns)}.")
        rows.append(tuple(value if value.strip() else None for value in row))
    return columns, rows


def _read_json(stream: TextIO) -> tuple[list[str], list[Row]]:
    """Turn JSON records into rows with the same column order."""
    document = json.load(stream)
    records = document.get("rows") if isinstance(document, dict) else document
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError('JSON must contain an array of objects or a {"rows": [...]} object.')
    # Fields can first appear in later records. Earlier rows get a missing cell for them.
    columns = list(dict.fromkeys(column for record in records for column in record))
    rows = [
        tuple(_cell(record.get(column), row_number, column) for column in columns)
        for row_number, record in enumerate(records, start=1)
    ]
    return columns, rows


READERS = {"csv": _read_csv, "json": _read_json}


def _read_sqlite(path: Path, table: str) -> tuple[list[str], list[Row]]:
    """Read one table or view through a read-only SQLite connection."""
    # Quote the whole name so spaces and embedded quotes work in table names.
    identifier = '"' + table.replace('"', '""') + '"'
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        result = connection.execute(f"SELECT * FROM {identifier}")
        columns = [column[0] for column in result.description]
        rows = [
            tuple(_cell(value, row_number, column) for column, value in zip(columns, row))
            for row_number, row in enumerate(result, start=1)
        ]
    return columns, rows


def _read_table(
    source: str, file_format: str | None, table: str | None
) -> tuple[str, list[str], list[Row]]:
    """Return the dataset name, column names, and rows from any supported source."""
    if "://" in source:
        url = urlsplit(source)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("Dataset URL must use HTTP or HTTPS.")
        if table is not None:
            raise ValueError("--table requires a local SQLite database file.")
        path = Path(url.path)
        with urlopen(source, timeout=30) as response:
            content_type = response.headers.get_content_type()
            if content_type in {"text/html", "application/xhtml+xml"}:
                raise ValueError("Dataset URL returned a webpage. Supply a URL that returns CSV or JSON.")
            if file_format is None:
                # API URLs often have no file extension. Use the response type when it identifies the format.
                if content_type == "application/json" or content_type.endswith("+json"):
                    file_format = "json"
                elif content_type in {"application/csv", "text/csv"}:
                    file_format = "csv"
            with io.TextIOWrapper(response, encoding="utf-8-sig", newline="") as stream:
                return path.name or "download", *_read_stream(stream, path, file_format)

    path = Path(source)
    if table is not None:
        return f"{path.name}/{table}", *_read_sqlite(path, table)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return path.name, *_read_stream(stream, path, file_format)


def _read_stream(stream: TextIO, path: Path, file_format: str | None) -> tuple[list[str], list[Row]]:
    format_name = file_format or path.suffix.lower().lstrip(".")
    if format_name not in READERS:
        raise ValueError("Use --format csv or --format json for an unnamed format, or --table for SQLite.")
    return READERS[format_name](stream)


def main(argv: list[str]) -> int:
    """Read the selected dataset, run its quality checks, and print a JSON report."""
    descriptions = json.loads(files(__package__).joinpath("data", "quality_layers.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(
        prog="python -m llm_evaluation scan",
        description=__doc__,
        epilog="\n".join(f"{name:<11}{descriptions[name]}" for name in LAYERS),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="CSV or JSON file or URL, or a local SQLite file")
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument("--format", choices=READERS, help="Set the format when it cannot be detected")
    source_options.add_argument("--table", help="Read this table or view from a local SQLite database")
    parser.add_argument("--layer", choices=LAYERS, help="Run one layer. By default, run all layers")
    parser.add_argument("--columns", nargs="+", help="Limit the scan to these columns")
    args = parser.parse_args(argv)

    try:
        dataset, columns, rows = _read_table(args.dataset, args.format, args.table)
        if args.columns:
            unknown_columns = set(args.columns) - set(columns)
            if unknown_columns:
                raise ValueError(f"Unknown columns: {', '.join(sorted(unknown_columns))}.")
            # Project the rows once so every layer uses the same column selection.
            selected = list(dict.fromkeys(args.columns))
            indexes = [columns.index(column) for column in selected]
            columns = selected
            rows = [tuple(row[index] for index in indexes) for row in rows]
        layers = [args.layer] if args.layer else LAYERS
        report = {
            "dataset": dataset,
            "rows_scanned": len(rows),
            "layers": {name: LAYERS[name](columns, rows) for name in layers},
        }
    except (OSError, ValueError, csv.Error, sqlite3.Error) as error:
        parser.error(str(error))

    print(json.dumps(report, indent=2, allow_nan=False))
    return 0
