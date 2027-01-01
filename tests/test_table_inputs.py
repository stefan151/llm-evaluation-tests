import io

import pytest

from llm_evaluation.quality import duplicates, outliers
from llm_evaluation.scan import _read_csv, _read_json


@pytest.mark.parametrize("source", ["a,a\n1,2\n", "a,b\n1\n"])
def test_csv_rejects_ambiguous_columns_and_ragged_rows(source):
    with pytest.raises(ValueError):
        _read_csv(io.StringIO(source), 5)


def test_json_fills_missing_keys_and_rejects_nested_cells():
    assert _read_json(io.StringIO('[{"a":1},{"b":false}]'), 5) == (
        ["a", "b"], [(1, None), (None, False)], False,
    )
    with pytest.raises(ValueError, match="scalar"):
        _read_json(io.StringIO('[{"a":[1]}]'), 5)


def test_duplicate_keys_keep_strings_booleans_and_numbers_distinct():
    result = duplicates(["value"], [(1,), (True,), (1.0,), ("1",), (1,)])
    assert result["groups"] == [[1, 5]]


def test_outliers_use_all_numeric_rows_and_keep_fence_values():
    rows = [(value,) for value in (-0.5, 1, 1, 1, 2, 2, 2, 4, None)]
    result = outliers(["value"], rows)["columns"]["value"]
    assert (result["lower_bound"], result["upper_bound"]) == (-0.5, 3.5)
    assert result["rows"] == [{"row_number": 8, "value": 4}]
