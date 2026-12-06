"""Fetch and scan the two public UCI datasets used for triage."""

import csv
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from llm_alert_workflow.alerts import sample_alert
from llm_alert_workflow.knowledge import requirements_for


SOURCES = {
    "bike_hourly": {
        "uci_id": 275,
        "url": "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "archive": "bike-sharing.zip",
        "member": "hour.csv",
        "sha256": "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
        "source": "https://doi.org/10.24432/C5W894",
        "columns": ("dteday", "hr", "casual", "registered", "cnt"),
    },
    "beijing_pm25": {
        "uci_id": 381,
        "url": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
        "archive": "beijing-pm25.zip",
        "member": "PRSA_data_2010.1.1-2014.12.31.csv",
        "sha256": "4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c",
        "api_sha256": "670a47f8c76eb5de5936354a4c5de70ce5d5da76e2483c9df3884030aded8016",
        "source": "https://doi.org/10.24432/C5JS49",
        "columns": ("year", "month", "day", "hour", "pm2.5"),
    },
}


def dataset_path(data_dir: Path, dataset: str) -> Path:
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {', '.join(SOURCES)}.")
    root = data_dir.resolve()
    path = (root / f"{dataset}.csv").resolve()
    if path.parent != root:
        raise ValueError("Dataset path must be inside the configured data directory.")
    return path


def fetch_dataset(data_dir: Path, dataset: str) -> Path:
    path = dataset_path(data_dir, dataset)
    source = SOURCES[dataset]
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == source["sha256"]:
        return path

    archive_path = data_dir / source["archive"]
    if archive_path.is_file():
        archive_bytes = archive_path.read_bytes()
    else:
        with urlopen(source["url"], timeout=45) as response:
            archive_bytes = response.read()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        contents = archive.read(source["member"])
    if sha256(contents).hexdigest() != source["sha256"]:
        raise ValueError(f"Source checksum changed for {dataset!r}.")

    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as temporary:
        staging = Path(temporary) / path.name
        staging.write_bytes(contents)
        staging.replace(path)
    return path


def _number(value: str, conversion):
    if value.strip().upper() in {"", "NA", "NAN"}:
        return None
    number = conversion(value)
    if not isfinite(number):
        raise ValueError(f"Expected a finite number, got {value!r}.")
    return number


def _normalize(dataset: str, raw: dict, index: int) -> dict:
    record_id = f"r{index:06d}"
    if dataset == "bike_hourly":
        return {
            "record_id": record_id,
            "timestamp": f"{raw['dteday']}T{int(raw['hr']):02d}:00",
            "casual": _number(raw["casual"], int),
            "registered": _number(raw["registered"], int),
            "rentals": _number(raw["cnt"], int),
        }
    year, month, day, hour = (int(raw[key]) for key in ("year", "month", "day", "hour"))
    return {
        "record_id": record_id,
        "timestamp": f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:00",
        "pm25": _number(raw["pm2.5"], float),
    }


def _read_rows(contents: bytes, dataset: str, label: str) -> list[dict]:
    rows = []
    reader = csv.DictReader(StringIO(contents.decode("utf-8-sig"), newline=""), strict=True)
    headers = reader.fieldnames or []
    if not set(SOURCES[dataset]["columns"]).issubset(headers) or len(headers) != len(set(headers)):
        raise ValueError(f"{label} is missing required columns or contains repeated headers.")
    for index, raw in enumerate(reader, start=1):
        if None in raw or any(value is None for value in raw.values()):
            raise ValueError(f"{label} line {reader.line_num} has the wrong number of fields.")
        try:
            rows.append(_normalize(dataset, raw, index))
        except ValueError as error:
            raise ValueError(f"{label} line {reader.line_num}: {error}") from error
    if not rows:
        raise ValueError(f"{label} has no observations.")
    return rows


def _find_issues(rows: list[dict], requirement: dict) -> list[dict]:
    field = requirement["field"]
    check = requirement["check"]
    if check == "duplicate":
        counts = Counter(row[field] for row in rows if row[field] is not None)
        return [row for row in rows if counts[row[field]] > 1]
    if check == "missing":
        return [row for row in rows if row[field] is None]
    if check == "range":
        return [row for row in rows if row[field] is not None and row[field] < requirement["min"]]
    if check == "consistency":
        components = requirement["components"]
        return [
            row for row in rows
            if row[field] is not None
            and all(row[key] is not None for key in components)
            and row[field] != sum(row[key] for key in components)
        ]
    raise ValueError(f"Unknown check {check!r} in requirement {requirement['id']}.")


def scan_dataset(data_dir: Path, dataset: str) -> dict:
    path = dataset_path(data_dir, dataset)
    contents = path.read_bytes()
    return _scan_rows(dataset, _read_rows(contents, dataset, path.name), sha256(contents).hexdigest())


def scan_api_dataset(dataset: str) -> dict:
    """Fetch one pinned UCI CSV through the repository API and scan it in memory."""
    source = SOURCES[dataset]
    uci_id = source["uci_id"]
    host = "https://archive.ics.uci.edu"
    csv_url = f"{host}/static/public/{uci_id}/data.csv"
    with urlopen(f"{host}/api/dataset?id={uci_id}", timeout=45) as response:
        payload = json.load(response)
    metadata = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(metadata, dict) or metadata.get("data_url") != csv_url:
        raise ValueError(f"UCI did not return the expected CSV link for {dataset!r}.")
    with urlopen(csv_url, timeout=45) as response:
        contents = response.read()
    digest = sha256(contents).hexdigest()
    if digest != source.get("api_sha256", source["sha256"]):
        raise ValueError(f"UCI API CSV checksum changed for {dataset!r}.")
    return _scan_rows(dataset, _read_rows(contents, dataset, f"UCI dataset {uci_id}"), digest)


def _scan_rows(dataset: str, rows: list[dict], digest: str) -> dict:
    findings = {}
    alerts = {}
    for requirement in requirements_for(dataset):
        affected = _find_issues(rows, requirement)
        requirement_id = requirement["id"]
        findings[requirement_id] = {
            "affected_rows": len(affected),
            "record_ids": [row["record_id"] for row in affected],
        }
        alert = sample_alert(requirement["check"], requirement["field"], rows, affected)
        alert["dataset"] = dataset
        alerts[requirement_id] = alert
    return {
        "dataset": dataset,
        "source": SOURCES[dataset]["source"],
        "sha256": digest,
        "rows_scanned": len(rows),
        "findings": findings,
        "alerts": alerts,
    }
