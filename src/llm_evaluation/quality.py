"""Run data-quality layers on tabular rows."""

import logging
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from math import isfinite
from statistics import quantiles

LOGGER = logging.getLogger(__name__)

Cell = str | int | float | bool | None
Row = tuple[Cell, ...]
# A value like "0012" may be an ID, so keep its leading zeros.
NUMBER = re.compile(r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
IQR_MULTIPLIER = Decimal("1.5")
SAMPLE_SIZE = 5


def _number(value: Cell) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    if not NUMBER.fullmatch(text):
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    approximate = float(number)
    if not isfinite(approximate) or (number and approximate == 0):
        return None
    return number


def _json_number(number: Decimal) -> int | float | str:
    """Use a string when converting a decimal to a float would round it."""
    if number == number.to_integral_value():
        return int(number)
    approximate = float(number)
    if isfinite(approximate) and Decimal(str(approximate)) == number:
        return approximate
    return str(number)


def _numeric_observations(rows: list[Row], index: int) -> list[tuple[int, Decimal]]:
    """Collect numeric values with their original row numbers.

    Skip missing cells. A populated cell that can't be read as a number
    makes the whole column ineligible for numeric stats.
    """
    observations = []
    for row_number, row in enumerate(rows, start=1):
        value = row[index]
        if value is None:
            continue
        number = _number(value)
        if number is None:
            return []
        observations.append((row_number, number))
    return observations


def profile(columns: list[str], rows: list[Row]) -> dict:
    """Summarize each column's type, missing cells, distinct values, and range.

    Samples show the first few distinct values in input order.
    Numeric columns also get a minimum and maximum.
    """
    profiles = {}
    for index, name in enumerate(columns):
        values = [row[index] for row in rows if row[index] is not None]
        distinct = {(type(value), value): value for value in values}
        numbers = [value for _, value in _numeric_observations(rows, index)]
        if not values:
            kind = "empty"
        elif numbers:
            exponents = [number.as_tuple().exponent for number in numbers]
            kind = "integer" if all(isinstance(exponent, int) and exponent >= 0 for exponent in exponents) else "number"
        elif all(isinstance(value, bool) or str(value).strip().lower() in {"true", "false"} for value in values):
            kind = "boolean"
        elif all(isinstance(value, str) for value in values):
            kind = "string"
        else:
            kind = "mixed"

        column = {
            "type": kind,
            "missing_count": len(rows) - len(values),
            "distinct_count": len(distinct),
            "sample_values": list(distinct.values())[:SAMPLE_SIZE],
        }
        if numbers:
            column["min"] = _json_number(min(numbers))
            column["max"] = _json_number(max(numbers))
        LOGGER.debug(
            "Profile for %r: type=%s, missing=%d, distinct=%d, min=%r, max=%r",
            name, kind, column["missing_count"], column["distinct_count"], column.get("min"), column.get("max"),
        )
        profiles[name] = column
    return {"columns": profiles}


def duplicates(columns: list[str], rows: list[Row]) -> dict:
    """Report groups of equal rows using one-based row numbers.

    The duplicate count measures extra copies. Three identical rows count as two.
    """
    groups = defaultdict(list)
    for row_number, row in enumerate(rows, start=1):
        # Include the type because Python considers True and 1 equal.
        key = tuple((type(value), value) for value in row)
        groups[key].append(row_number)
    repeated = [positions for positions in groups.values() if len(positions) > 1]
    duplicate_count = sum(len(positions) - 1 for positions in repeated)
    LOGGER.debug("Compared rows on %r (duplicate groups=%d, extra copies=%d)", columns, len(repeated), duplicate_count)
    if LOGGER.isEnabledFor(logging.DEBUG):
        for positions in repeated[:3]:
            LOGGER.debug("Duplicate match at rows %r (%d rows in this group)", positions[:8], len(positions))
    return {
        "columns": columns,
        "group_count": len(repeated),
        "duplicate_row_count": duplicate_count,
        "groups": repeated,
    }


def outliers(columns: list[str], rows: list[Row]) -> dict:
    """Report the cutoffs and flagged rows for each numeric column we can check."""
    findings = {}
    for index, name in enumerate(columns):
        observations = _numeric_observations(rows, index)
        if len(observations) < 2:
            LOGGER.debug("Skipped outliers for %r: need a numeric column with at least two values", name)
            continue
        first, _, third = quantiles([value for _, value in observations], method="inclusive")
        # Use the spread of the middle half of the values to set the cutoffs.
        distance = IQR_MULTIPLIER * (third - first)
        lower, upper = first - distance, third + distance
        flagged = [
            {"row_number": row_number, "value": _json_number(value)}
            for row_number, value in observations
            if value < lower or value > upper
        ]
        LOGGER.debug(
            "Outliers for %r: Q1=%s, Q3=%s, lower=%s, upper=%s, flagged=%d/%d",
            name, first, third, lower, upper, len(flagged), len(observations),
        )
        findings[name] = {
            "lower_bound": _json_number(lower),
            "upper_bound": _json_number(upper),
            "flagged_count": len(flagged),
            "rows": flagged,
        }
    return {"columns": findings}


LAYERS = {"profile": profile, "duplicates": duplicates, "outliers": outliers}
