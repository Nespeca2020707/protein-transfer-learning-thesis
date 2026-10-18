import shutil

import pandas as pd
import pytest

from thesis_repro.compare import compare, summary
from thesis_repro.results import ROOT


DATA = ROOT / "data/reference"


def copy_reference(directory):
    for name in ("runs", "shuffled", "sse"):
        shutil.copy2(DATA / f"{name}.csv", directory / f"{name}.csv")


def test_identical_tables_have_no_difference(tmp_path):
    copy_reference(tmp_path)
    table = compare(tmp_path)
    assert len(table) == 342 + 36 + 72
    assert (table.abs_diff == 0).all()
    assert summary(table).within_1e_12.sum() == len(table)


def test_reports_a_changed_value_and_rejects_a_missing_row(tmp_path):
    copy_reference(tmp_path)
    runs = pd.read_csv(tmp_path / "runs.csv")
    runs.loc[5, "value"] += 1e-3
    runs.to_csv(tmp_path / "runs.csv", index=False)
    table = compare(tmp_path)
    assert (table.abs_diff > 0).sum() == 1
    assert table.abs_diff.max() == pytest.approx(1e-3)
    runs.iloc[1:].to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(ValueError, match="exactly the reference rows"):
        compare(tmp_path)
