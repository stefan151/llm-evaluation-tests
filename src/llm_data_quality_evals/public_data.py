"""Turn public-data scans into labeled cases for pytest."""

import argparse
import csv
from pathlib import Path
from zipfile import BadZipFile

from data_quality_checks import public_data

from data_quality_checks.orders import write_report
from llm_data_quality_evals.reference import label_case


def label_scan(scan: dict) -> dict:
    report = scan.copy()
    alerts = report.pop("alerts")
    cases = []
    for rule_id, alert in alerts.items():
        affected_ids = report["findings"][rule_id]["record_ids"]
        case = label_case(rule_id, alert, affected_ids)
        case["expected"]["requirement_id"] = rule_id
        cases.append(case)
    report["cases"] = cases
    return report


def scan_dataset(data_dir: Path, dataset: str) -> dict:
    return label_scan(public_data.scan_dataset(data_dir, dataset))


def scan_api_dataset(dataset: str) -> dict:
    return label_scan(public_data.scan_api_dataset(dataset))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("reports/public"))
    args = parser.parse_args()
    scans = []
    cases = []
    try:
        for dataset in public_data.SOURCES:
            path = public_data.fetch_dataset(args.data_dir, dataset)
            scan = scan_dataset(args.data_dir, dataset)
            cases.extend(scan.pop("cases"))
            scans.append(scan)
            print(f"{path.name}: {scan['rows_scanned']:,} rows")
            for rule_id, finding in scan["findings"].items():
                print(f"  {rule_id}: {finding['affected_rows']:,} affected rows")
        target = args.data_dir / "rag-cases.json"
        write_report(target, {"scans": scans, "cases": cases})
    except (OSError, ValueError, csv.Error, BadZipFile, KeyError) as error:
        parser.error(str(error))
    print(f"Wrote {len(cases)} eval cases to {target}.")


if __name__ == "__main__":
    main()
