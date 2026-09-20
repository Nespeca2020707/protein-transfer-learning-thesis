import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


CELLS = ("allo_mcsa", "allo_ss3", "mcsa_ss3", "melt_ss3", "aav_melt", "aav_ss3")
CLASSIFICATION = frozenset(CELLS[:3])
FRACTIONS = ("20pct", "50pct", "100pct")
ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_checksums(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["sha256"].items():
        path = directory / filename
        require(path.is_file(), f"Missing reference file: {filename}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, f"Checksum mismatch: {filename}")
    return manifest


def load_inputs(directory):
    verify_checksums(directory)
    runs = pd.read_csv(directory / "runs.csv")
    shuffled = pd.read_csv(directory / "shuffled.csv")
    probes = pd.read_csv(directory / "sse.csv")
    validate_inputs(runs, shuffled, probes)
    return runs, shuffled, probes


def expected_run_keys():
    keys = set()
    for cell in CELLS:
        folds = range(5) if cell in CLASSIFICATION else (0,)
        for condition in (1, 2, 3, 4, 5):
            fractions = FRACTIONS if condition in (3, 5) else ("100pct",)
            for fraction in fractions:
                n = {"20pct": 5, "50pct": 3, "100pct": 1}[fraction]
                seeds = range(n) if cell in CLASSIFICATION else (0,)
                for fold in folds:
                    for seed in seeds:
                        keys.add((cell, condition, fraction, fold, seed))
    return keys


def validate_inputs(runs, shuffled, probes):
    columns = ["cell", "condition", "fraction", "fold", "seed"]
    keys = list(runs[columns].itertuples(index=False, name=None))
    require(len(keys) == len(set(keys)), "Duplicate main run")
    require(set(keys) == expected_run_keys(), "Main runs do not match the final design")
    for frame in (runs, shuffled, probes):
        require(np.isfinite(frame.value).all(), "Non-finite metric")
        expected_metric = frame.cell.map(lambda c: "auprc" if c in CLASSIFICATION else "spearman")
        require((frame.metric.str.lower() == expected_metric).all(), "Unexpected metric")
        require((frame.value <= 1).all(), "Metric above one")
        require((frame.value >= np.where(frame.cell.isin(CLASSIFICATION), 0, -1)).all(),
                "Metric below its valid range")
    probe_keys = set()
    for cell in CELLS:
        splits = [f"fold_{i}" for i in range(5)] if cell in CLASSIFICATION else [
            "mixed" if cell == "melt_ss3" else "one_vs_many"]
        probe_keys.update((cell, split, arm) for split in splits for arm in "ABCD")
    actual_probes = list(probes[["cell", "split", "arm"]].itertuples(index=False, name=None))
    require(len(actual_probes) == len(probe_keys) and set(actual_probes) == probe_keys,
            "SSE probes do not match the final design")
    for cell in CELLS:
        for arm, condition in (("A", 2), ("C", 4)):
            actual = probes[(probes.cell == cell) & (probes.arm == arm)].sort_values("split").value
            expected = runs[(runs.cell == cell) & (runs.condition == condition)].sort_values("fold").value
            require(np.allclose(actual, expected, atol=1e-12, rtol=0),
                    f"SSE identity violated: {cell}, {arm} != C{condition}")
    shuffled_keys = list(shuffled[["cell", "side", "condition"]].itertuples(index=False, name=None))
    expected_shuffled = {(cell, side, cond) for cell in CELLS for side, conds in
                         (("frozen", ("cond2", "Y-SHUFFLED", "cond4")),
                          ("warm", ("cond3", "Y-SHUFFLED", "cond5"))) for cond in conds}
    require(len(shuffled_keys) == len(expected_shuffled) and set(shuffled_keys) == expected_shuffled,
            "Shuffled controls do not match the final design")
    for cell in CELLS:
        for side in ("frozen", "warm"):
            part = shuffled[(shuffled.cell == cell) & (shuffled.side == side)]
            expected_split = ("fold_0" if side == "frozen" else "scale_f0_s0_100pct") if cell in CLASSIFICATION else (
                "mixed" if cell == "melt_ss3" else ("one_vs_many" if side == "frozen" else "scale_s0_100pct"))
            require(set(part.split) == {expected_split}, f"Wrong sentinel split: {cell}/{side}")
            for row in part.itertuples():
                if row.condition == "Y-SHUFFLED":
                    continue
                condition = int(row.condition.removeprefix("cond"))
                baseline = runs[(runs.cell == cell) & (runs.condition == condition) &
                                (runs.fraction == "100pct") & (runs.fold == 0) & (runs.seed == 0)]
                require(np.isclose(row.value, baseline.value.iloc[0], atol=1e-12, rtol=0),
                        f"Sentinel reference mismatch: {cell}/{side}/{row.condition}")


def summarize(runs):
    return runs.groupby(["cell", "metric", "condition", "fraction"], sort=False).value.agg(
        mean="mean", sd="std", n_runs="size").reset_index()


def paired_deltas(runs):
    records = []
    for cell in CELLS:
        part = runs[runs.cell == cell]
        for side, first, second, fractions in (("frozen", 2, 4, ("100pct",)),
                                               ("warm", 3, 5, FRACTIONS)):
            for fraction in fractions:
                baseline = part[(part.condition == first) & (part.fraction == fraction)]
                transfer = part[(part.condition == second) & (part.fraction == fraction)]
                paired = baseline.merge(transfer, on=["fold", "seed"], suffixes=("_b", "_t"),
                                        validate="one_to_one")
                require(len(paired) == len(baseline) == len(transfer) and len(paired) > 0,
                        f"Incomplete pairing: {cell}/{side}/{fraction}")
                paired["delta"] = paired.value_t - paired.value_b
                units = paired.groupby("fold").delta.mean()
                n = len(units)
                mean = float(units.mean())
                sd = float(units.std()) if n > 1 else np.nan
                half = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
                records.append(dict(cell=cell, side=side, fraction=fraction, n_units=n,
                                    n_paired_runs=len(paired), baseline_mean=paired.value_b.mean(),
                                    transfer_mean=paired.value_t.mean(), mean_delta=mean, sd_delta=sd,
                                    ci95_low=mean-half, ci95_high=mean+half))
    return pd.DataFrame(records)


def shuffled_summary(shuffled):
    records = []
    for (cell, side), group in shuffled.groupby(["cell", "side"], sort=False):
        indexed = group.set_index("condition")
        first, second = ("cond2", "cond4") if side == "frozen" else ("cond3", "cond5")
        baseline, transfer, control = [float(indexed.loc[key, "value"]) for key in
                                       (first, second, "Y-SHUFFLED")]
        records.append(dict(cell=cell, label=group.label.iloc[0], side=side,
                            metric=group.metric.iloc[0], baseline_condition=first,
                            baseline=baseline, shuffled=control, transfer_condition=second,
                            transfer=transfer, transfer_minus_baseline=transfer-baseline,
                            transfer_minus_shuffled=transfer-control,
                            shuffled_minus_baseline=control-baseline))
    return pd.DataFrame(records)


def reproduce(data, output, figures=True):
    runs, shuffled, probes = load_inputs(data)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"performance": summarize(runs), "paired_deltas": paired_deltas(runs),
              "shuffled": shuffled_summary(shuffled),
              "sse": probes.groupby(["cell", "arm"], sort=False).value.agg(
                  mean="mean", sd="std", n_units="size").reset_index()}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.17g")
    if figures:
        from . import figures as plotting
        plotting.OUT = output / "figures"
        for cell in CELLS:
            plotting.make_cell(runs, tables["shuffled"], probes, cell)
    return tables


def main():
    parser = argparse.ArgumentParser(description="Reproduce the final thesis tables and figures.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "reference")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    reproduce(args.data, args.output, not args.no_figures)
    print(f"Validated 342 main result rows, 12 shuffled sentinels and 72 SSE probes. Output: {args.output}")


if __name__ == "__main__":
    main()
