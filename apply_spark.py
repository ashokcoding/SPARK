"""Apply the trained SPARK model to one interval of data.

    python apply_spark.py --date 2022-06-05
    python apply_spark.py --file my_data.csv --tau 0.5
"""
import argparse
import warnings
from pathlib import Path

import joblib
import pandas as pd

from spark_lr.evaluate import apply_frozen_model, build_inference_table, merge_positive_windows

# some scikit-learn builds raise harmless overflow warnings in matrix products
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

MODEL_FILE = Path(__file__).parent / "spark_lr" / "spark_model_v1.joblib"
COLUMNS = ["Datetime", "B_r", "B_t", "B_n", "V_r", "V_t", "V_n", "ProtonDensity"]


def read_table(path):
    raw = pd.read_csv(path, sep=None, engine="python")
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {', '.join(missing)}")
    return raw


def main():
    parser = argparse.ArgumentParser(description="Apply the trained SPARK model to one interval.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--date", help="PSP day, YYYY-MM-DD (FIELDS and SPAN-I data are downloaded)")
    source.add_argument("--file", help="CSV or tab-separated table with your own data")
    threshold = parser.add_mutually_exclusive_group()
    threshold.add_argument("--tau", type=float, help="probability threshold")
    threshold.add_argument("--top", type=float, default=0.05,
                           help="without --tau, flag this fraction of windows (default 0.05)")
    parser.add_argument("--out", default="spark", help="prefix of the output files")
    args = parser.parse_args()

    if args.date:
        from spark_lr.load_later_encounters import load_encounter_day
        raw = load_encounter_day(args.date)
    else:
        raw = read_table(args.file)
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw = raw.dropna(subset=["Datetime"]).sort_values("Datetime").reset_index(drop=True)

    blob = joblib.load(MODEL_FILE)
    X = build_inference_table(raw)
    X["probability"] = apply_frozen_model(X, blob["model"], blob["feature_columns"])
    good = X.loc[X["valid"], "probability"]
    if good.empty:
        raise SystemExit("No valid windows in this interval.")

    tau = args.tau if args.tau is not None else float(good.quantile(1.0 - args.top))
    flag = ((X["probability"] >= tau) & X["valid"]).astype(int)
    events = merge_positive_windows(X["win_start"], X["win_end"], flag, X["probability"])
    if events.empty:
        events = pd.DataFrame(columns=["start_time", "end_time", "duration_s", "mean_prob"])

    X[["win_start", "win_end", "probability", "valid"]].to_csv(f"{args.out}_windows.csv", index=False)
    events.to_csv(f"{args.out}_events.csv", index=False)

    print(f"valid windows: {len(good)}   median probability: {good.median():.3f}")
    print(f"threshold: {tau:.3f}   flagged windows: {int(flag.sum())}   events: {len(events)}")
    print(f"written: {args.out}_windows.csv, {args.out}_events.csv")
    saturated = (good >= 0.99).mean()
    if saturated > 0.25:
        print(f"WARNING: {saturated:.0%} of valid windows have probability >= 0.99. A threshold "
              "separates windows poorly here, so inspect the events before using them.")


if __name__ == "__main__":
    main()
