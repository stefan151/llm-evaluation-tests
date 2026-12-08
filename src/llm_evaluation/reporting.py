"""Save diagnostics and reports for each evaluation run."""

import logging
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from openai import APIStatusError

from llm_evaluation.debug import debug_logging

DEFAULT_REPORT_DIR = Path("reports") / "runs"
LOGGER = logging.getLogger(__name__)


@contextmanager
def report_run(command: str, root: Path, debug: bool):
    """Open the log before reading inputs so failed runs leave diagnostics too."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{command}-{timestamp}-", dir=root.resolve()))
    with debug_logging(debug, run_dir / "debug.log"):
        print(f"Run files: {run_dir}", file=sys.stderr)
        LOGGER.info("Started %s", command)
        started = perf_counter()
        try:
            yield run_dir
        except (Exception, KeyboardInterrupt) as error:
            # The API error body can contain model input or credentials.
            if isinstance(error, APIStatusError):
                detail = f"Model request failed with HTTP {error.status_code} ({type(error).__name__})"
            else:
                detail = f"{type(error).__name__} — {error}" if str(error) else type(error).__name__
            LOGGER.error("%s", detail)
            try:
                write_report(run_dir / "summary.txt", f"Evaluation ended with an error.\n\n{detail}\n\nSee debug.log for the execution trace.")
            except OSError:
                LOGGER.warning("Could not save the error summary")
            raise
        finally:
            LOGGER.info("Elapsed time %.2f seconds", perf_counter() - started)


def write_report(path: Path, contents: str) -> None:
    """Replace the report only after it has been fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_report = Path(directory) / path.name
        temporary_report.write_text(contents + "\n", encoding="utf-8")
        temporary_report.replace(path)
