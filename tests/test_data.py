from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

from churnlens.data import FEATURE_COLUMNS, ID_COLUMN, TARGET, local_copy, parse_raw


def test_parse_renames_and_types(raw_rows: pd.DataFrame) -> None:
    frame = parse_raw(raw_rows)

    assert set(frame.columns) == {ID_COLUMN, *FEATURE_COLUMNS, TARGET}
    assert frame[TARGET].tolist() == [0, 1, 0]
    assert frame["total_charges"].dtype == float


def test_blank_total_charges_becomes_missing_for_new_customer(raw_rows: pd.DataFrame) -> None:
    frame = parse_raw(raw_rows)

    assert frame["total_charges"].isna().tolist() == [False, False, True]


def test_unlabelled_batch_validates_without_target(raw_rows: pd.DataFrame) -> None:
    frame = parse_raw(raw_rows.drop(columns="Churn"))

    assert TARGET not in frame


def _failed_checks(raw: pd.DataFrame) -> set[str]:
    with pytest.raises(pandera.errors.SchemaErrors) as caught:
        parse_raw(raw)
    return set(caught.value.failure_cases["check"].astype(str))


def test_unknown_category_is_rejected(raw_rows: pd.DataFrame) -> None:
    raw_rows.loc[0, "Contract"] = "Three year"

    assert any("isin" in check for check in _failed_checks(raw_rows))


def test_duplicate_customer_is_rejected(raw_rows: pd.DataFrame) -> None:
    raw_rows.loc[1, "customerID"] = raw_rows.loc[0, "customerID"]

    assert "field_uniqueness" in _failed_checks(raw_rows)


def test_missing_total_for_existing_customer_is_rejected(raw_rows: pd.DataFrame) -> None:
    raw_rows.loc[1, "TotalCharges"] = " "

    assert "total_charges missing for tenure > 0" in _failed_checks(raw_rows)


def test_implausible_total_is_rejected(raw_rows: pd.DataFrame) -> None:
    raw_rows.loc[0, "TotalCharges"] = "5000"

    assert "total_charges far above tenure x price" in _failed_checks(raw_rows)


def test_extra_column_is_rejected(raw_rows: pd.DataFrame) -> None:
    raw_rows["Region"] = "North"

    assert "column_in_schema" in _failed_checks(raw_rows)


def test_full_dataset_passes(customers: pd.DataFrame) -> None:
    assert len(customers) == 7043
    assert customers["total_charges"].isna().sum() == 11
    assert customers[TARGET].mean() == pytest.approx(0.2654, abs=1e-4)


def test_local_copy_passes_paths_through_and_fetches_uris(tmp_path: Path) -> None:
    source = tmp_path / "week.csv"
    source.write_text("a,b\n1,2\n")

    assert local_copy(str(source)) == source
    fetched = local_copy(source.as_uri())
    assert fetched.read_text() == "a,b\n1,2\n"
