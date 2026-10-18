import argparse
from pathlib import Path

import pandas as pd

from .results import ROOT, require


KEYS = {"runs": ["cell", "condition", "fraction", "fold", "seed"],
        "shuffled": ["cell", "side", "condition"],
        "sse": ["cell", "split", "arm"]}


def compare(recomputed, reference=ROOT / "data" / "reference"):
    tables = []
    for name, keys in KEYS.items():
        new = pd.read_csv(Path(recomputed) / f"{name}.csv")
        old = pd.read_csv(Path(reference) / f"{name}.csv")
        merged = old.merge(new[keys + ["value"]], on=keys, how="outer", suffixes=("_reference", "_recomputed"),
                           validate="one_to_one", indicator=True)
        require((merged["_merge"] == "both").all() and len(merged) == len(old) == len(new),
                f"Recomputed {name}.csv does not contain exactly the reference rows")
        merged = merged.drop(columns="_merge")
        merged.insert(0, "table", name)
        merged["abs_diff"] = (merged.value_recomputed - merged.value_reference).abs()
        tables.append(merged)
    return pd.concat(tables, ignore_index=True)


def summary(table):
    group = table.condition.astype(str)
    group = group.where(table.table != "shuffled", table.side.astype(str) + " " + group)
    group = group.where(table.table != "sse", "arm " + table.arm.astype(str))
    return table.assign(group=group).groupby(["table", "group"], sort=False).abs_diff.agg(
        rows="size", max_abs_diff="max", within_1e_12=lambda d: int((d <= 1e-12).sum())).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Compare recomputed results with the thesis reference values.")
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    table = compare(args.work / "recomputed")
    table.to_csv(args.work / "comparison.csv", index=False, float_format="%.17g")
    print(summary(table).to_string(index=False))
    print(f"{int((table.abs_diff <= 1e-12).sum())} of {len(table)} values within 1e-12; "
          f"largest absolute difference {table.abs_diff.max():.3g}. Rows: {args.work / 'comparison.csv'}")


if __name__ == "__main__":
    main()
