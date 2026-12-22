#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd

KEY_COLS = ["build_params", "search_params", "algorithm", "K", "num_threads"]
AVG_COLS = ["hops", "cmps", "QPS", "knn_recall", "label_recall", "group_time"]

def hmean(s):
    s = s.dropna()
    s = s[s > 0]
    if s.empty:
        return float("nan")
    return len(s) / (1.0 / s).sum()

def read_tsv(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, sep="\t", dtype="string")
    for c in AVG_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["K"] = pd.to_numeric(df["K"], errors="coerce").astype("Int64")
    df["num_threads"] = pd.to_numeric(df["num_threads"], errors="coerce").astype("Int64")
    return df

def main():
    ap = argparse.ArgumentParser(description="Merge aggregated.tsv files and average duplicate configs")
    ap.add_argument("inputs", nargs="+", help="Paths to aggregated.tsv files (you can use shell glob)")
    ap.add_argument("--output_path", required=True, help="Output TSV path")
    args = ap.parse_args()

    dfs = [read_tsv(Path(p)) for p in args.inputs]
    df = pd.concat(dfs, ignore_index=True)

    aggs = {c: (hmean if c == "QPS" else "mean") for c in AVG_COLS}
    out = (
        df.groupby(KEY_COLS, dropna=False, as_index=False)
          .agg(aggs)
          .sort_values(KEY_COLS)
    )

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False, float_format="%.9f")

if __name__ == "__main__":
    main()