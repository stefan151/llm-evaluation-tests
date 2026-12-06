"""Build eval cases from a sample orders CSV."""

import argparse
import csv
from pathlib import Path

from data_quality_checks import orders
from data_quality_checks.orders import generate_orders, write_report

from llm_data_quality_evals.reference import label_case


def scan_orders(path: Path) -> dict:
    report = orders.scan_orders(path)
    alerts = report.pop("alerts")
    report["cases"] = [
        label_case(f"batch_{check}_{alert['field']}", alert, report["findings"][check]["record_ids"])
        for check, alert in alerts.items()
    ]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Write a reproducible synthetic orders CSV")
    generate.add_argument("csv", type=Path)
    generate.add_argument("--rows", type=int, default=10_000)
    generate.add_argument("--seed", type=int, default=42)
    scan = commands.add_parser("scan", help="Scan every row and write findings with eval cases")
    scan.add_argument("csv", type=Path)
    scan.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.command == "generate":
            generate_orders(args.csv, args.rows, args.seed)
            print(f"Generated {args.rows:,} orders at {args.csv} (seed {args.seed}).")
            return

        if args.csv.resolve() == args.output.resolve():
            raise ValueError("Use different paths for the input CSV and output report.")
        report = scan_orders(args.csv)
        write_report(args.output, report)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    print(f"Scanned {report['rows_scanned']:,} orders.")
    for check, finding in report["findings"].items():
        print(f"{check} on {finding['field']}: {finding['affected_rows']:,} affected rows")
    print(f"Wrote all findings and {len(report['cases'])} alert evals to {args.output}.")


if __name__ == "__main__":
    main()
