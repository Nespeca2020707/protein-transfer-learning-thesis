import io
import json
from pathlib import Path
import shutil
import tokenize

import numpy as np
import pandas as pd
import pytest

from thesis_repro.results import CLASSIFICATION, ROOT, load_inputs, paired_deltas, reproduce, validate_inputs, verify_checksums


DATA = ROOT / "data/reference"


def test_final_selection():
    runs, shuffled, probes = load_inputs(DATA)
    assert len(runs) == 342
    assert len(shuffled) == 36
    assert len(probes) == 72


def test_reproduces_independent_reference_tables(tmp_path):
    tables = reproduce(DATA, tmp_path, figures=False)
    expected = pd.read_csv(DATA / "expected_performance.csv")
    keys = ["cell", "condition", "fraction"]
    actual = tables["performance"].merge(expected, on=keys, suffixes=("_actual", "_expected"),
                                         validate="one_to_one")
    assert len(actual) == len(expected) == 54
    for column in ("mean", "sd", "n_runs"):
        np.testing.assert_allclose(actual[f"{column}_actual"], actual[f"{column}_expected"],
                                   atol=1e-12, rtol=0, equal_nan=True)
    expected = pd.read_csv(DATA / "expected_deltas.csv")
    expected["side"] = expected.comparison.str.split(":").str[0]
    actual = tables["paired_deltas"].merge(expected, on=["cell", "side", "fraction"],
                                           suffixes=("_actual", "_expected"), validate="one_to_one")
    assert len(actual) == len(expected) == 24
    for column in ("mean_delta", "sd_delta", "ci95_low", "ci95_high", "baseline_mean",
                   "transfer_mean", "n_units", "n_paired_runs"):
        np.testing.assert_allclose(actual[f"{column}_actual"], actual[f"{column}_expected"],
                                   atol=1e-12, rtol=0, equal_nan=True)


def test_regression_has_no_invented_uncertainty():
    runs, _, _ = load_inputs(DATA)
    deltas = paired_deltas(runs)
    regression = deltas[~deltas.cell.isin(CLASSIFICATION)]
    assert regression[["sd_delta", "ci95_low", "ci95_high"]].isna().all().all()
    assert (regression.n_units == 1).all()
    classification = deltas[deltas.cell.isin(CLASSIFICATION)]
    assert (classification.n_units == 5).all()
    assert set(classification.n_paired_runs) == {5, 15, 25}


@pytest.mark.parametrize("failure", ["missing", "duplicate", "nan", "sse_identity", "sse_missing",
                                     "shuffled_reference", "wrong_split", "wrong_metric", "extra_seed"])
def test_rejects_corrupted_design(failure):
    runs, shuffled, probes = load_inputs(DATA)
    if failure == "missing":
        runs = runs.iloc[1:]
    elif failure == "duplicate":
        runs = pd.concat([runs, runs.iloc[:1]])
    elif failure == "nan":
        runs.loc[0, "value"] = np.nan
    elif failure == "sse_identity":
        probes.loc[probes.arm == "A", "value"] += .001
    elif failure == "sse_missing":
        probes = probes.iloc[1:]
    elif failure == "shuffled_reference":
        shuffled.loc[shuffled.condition == "cond2", "value"] += .01
    elif failure == "wrong_split":
        probes.loc[probes.cell == "melt_ss3", "split"] = "fold_0"
    elif failure == "wrong_metric":
        runs.loc[0, "metric"] = "accuracy"
    elif failure == "extra_seed":
        runs.loc[0, "seed"] = 99
    with pytest.raises(ValueError):
        validate_inputs(runs, shuffled, probes)


def test_checksum_detects_altered_data(tmp_path):
    for path in DATA.iterdir():
        shutil.copy2(path, tmp_path / path.name)
    with (tmp_path / "runs.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_checksums(tmp_path)


def test_no_code_comments():
    for directory in (ROOT / "src", ROOT / "tests", ROOT / "vendor"):
        for path in directory.rglob("*.py"):
            tokens = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
            assert not any(token.type == tokenize.COMMENT for token in tokens), path


def test_generates_all_figures(tmp_path):
    reproduce(DATA, tmp_path)
    figures = list(tmp_path.glob("figures/*/*.pdf"))
    assert len(figures) == 18
    for path in figures:
        assert path.read_bytes().startswith(b"%PDF-")
        assert path.stat().st_size > 5000
