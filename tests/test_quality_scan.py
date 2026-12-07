import io
import json
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from llm_evaluation.__main__ import main


class QualityScanTests(unittest.TestCase):
    def scan(self, *args):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["scan", *args]), 0)
        return json.loads(stdout.getvalue())

    def test_unknown_csv_dataset_runs_all_layers_by_default(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "orders.csv"
            path.write_text("order_id,amount,active\nA,10,true\nA,10,true\nA,11,false\nB,12,true\nC,100,\n", encoding="utf-8")

            report = self.scan("--dataset", str(path))
            key_report = self.scan("--dataset", str(path), "--layer", "duplicates", "--columns", "order_id")

        self.assertEqual(report["rows_scanned"], 5)
        layers = report["layers"]
        self.assertEqual(set(layers), {"profile", "duplicates", "outliers"})
        self.assertEqual(layers["profile"]["columns"]["amount"], {
            "type": "integer", "missing_count": 0, "distinct_count": 4,
            "sample_values": ["10", "11", "12", "100"], "min": 10, "max": 100,
        })
        self.assertEqual(layers["profile"]["columns"]["active"]["missing_count"], 1)
        self.assertEqual(layers["duplicates"]["groups"], [[1, 2]])
        self.assertEqual(layers["outliers"]["columns"]["amount"]["rows"], [{"row_number": 5, "value": 100}])
        self.assertEqual(set(key_report["layers"]), {"duplicates"})
        self.assertEqual(key_report["layers"]["duplicates"]["groups"], [[1, 2, 3]])

    def test_json_endpoint_without_file_extension_uses_its_content_type(self):
        response = io.BytesIO(b'{"rows":[{"sku":"001","quantity":2.5},{"sku":"002"}]}')
        response.headers = Message()
        response.headers["Content-Type"] = "application/json; charset=utf-8"

        with patch("llm_evaluation.scan.urlopen", return_value=response):
            report = self.scan("--dataset", "https://example.invalid/inventory", "--layer", "profile")

        columns = report["layers"]["profile"]["columns"]
        self.assertEqual(report["rows_scanned"], 2)
        self.assertEqual(columns["sku"]["type"], "string")
        self.assertEqual(columns["quantity"]["missing_count"], 1)
        self.assertEqual(columns["quantity"]["max"], 2.5)

    def test_local_sqlite_table_feeds_the_same_layers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "inventory #1.sqlite"
            with closing(sqlite3.connect(path)) as connection:
                with connection:
                    connection.execute('CREATE TABLE "order items" (amount INTEGER)')
                    connection.executemany('INSERT INTO "order items" VALUES (?)', [(4,), (4,), (7,)])

            report = self.scan("--dataset", str(path), "--table", "order items")

        self.assertEqual(report["rows_scanned"], 3)
        self.assertEqual(report["layers"]["profile"]["columns"]["amount"]["min"], 4)
        self.assertEqual(report["layers"]["duplicates"]["duplicate_row_count"], 1)


if __name__ == "__main__":
    unittest.main()
