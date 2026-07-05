#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]

TUNING_FOLD_COUNT = 6
EVALUATION_FOLD_COUNT = 3

BASE_COLUMNS = ["open", "high", "low", "close"]
FEATURE_COLUMNS = [
    "RSI_14",
    "MACD_line",
    "MACD_signal",
    "MACD_hist",
    "range",
    "body",
    "signed_body",
    "upper_shadow",
    "lower_shadow",
    "return_1",
    "log_return",
    "true_range",
    "ATR_14",
]

PROFILE_DEFAULTS = {
    "h4": {
        "data": PROJECT_ROOT / "EURUSD_H4_25Oct17.csv",
        "sep": "\t",
        "datetime_format": "%Y.%m.%d %H:%M",
        "s0_fold_root": PROJECT_ROOT / "results" / "splits" / "tvt_v02" / "h4",
    },
    "d1": {
        "data": PROJECT_ROOT / "EURUSD_D1_25Oct17.csv",
        "sep": "\t",
        "datetime_format": "%Y.%m.%d %H:%M",
        "s0_fold_root": PROJECT_ROOT / "results" / "splits" / "tvt_v02" / "d1",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build S1 feature datasets and fold splits using the TVT v02 S0 schedule."
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=sorted(PROFILE_DEFAULTS),
        default=sorted(PROFILE_DEFAULTS),
        help="Profiles to build.",
    )
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=EXPERIMENT_ROOT,
        help="Output root for the S1 experiment.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite generated CSV and metadata files.",
    )
    return parser.parse_args()


def parse_sep(raw: str) -> str:
    val = raw.strip().lower()
    if val in {"\\t", "tab", "t"}:
        return "\t"
    return raw


def load_data(path: Path, sep: str) -> pd.DataFrame:
    candidates = [sep, r"[\s\t]+", ",", "\t"]
    last_exc: Exception | None = None
    for candidate in candidates:
        try:
            df = pd.read_csv(path, sep=candidate, engine="python")
        except Exception as exc:
            last_exc = exc
            continue
        if df.shape[1] == 1:
            continue
        return df
    if last_exc:
        raise last_exc
    raise ValueError(f"Unable to parse file: {path}")


def find_ohlc(df: pd.DataFrame, columns: str | None = None) -> pd.DataFrame:
    if columns:
        parts = [c.strip() for c in re.split(r"[,;]", columns) if c.strip()]
        if len(parts) != 4:
            raise ValueError("--columns must provide exactly 4 names for OHLC.")
        out = df[parts].astype("float64").copy()
        out.columns = BASE_COLUMNS
        return out

    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    norm_cols = work.columns.tolist()

    def pick_first(candidates: list[str]) -> str | None:
        return candidates[0] if candidates else None

    open_col = pick_first([c for c in norm_cols if c in {"open", "o"} or "open" in c])
    high_col = pick_first([c for c in norm_cols if c in {"high", "h"} or "high" in c])
    low_col = pick_first([c for c in norm_cols if c in {"low", "l"} or "low" in c])
    close_col = pick_first([c for c in norm_cols if c in {"close", "c"} or "close" in c])

    if None in (open_col, high_col, low_col, close_col):
        numeric_candidates = [c for c in norm_cols if pd.api.types.is_numeric_dtype(work[c])]
        if len(numeric_candidates) >= 4:
            open_col, high_col, low_col, close_col = numeric_candidates[:4]

    if None in (open_col, high_col, low_col, close_col):
        raise ValueError(f"Unable to infer OHLC columns from headers: {df.columns.tolist()}")

    out = work[[open_col, high_col, low_col, close_col]].astype("float64").copy()
    out.columns = BASE_COLUMNS
    return out


def prepare_source_dataframe(profile: str) -> pd.DataFrame:
    defaults = PROFILE_DEFAULTS[profile]
    data_path = defaults["data"]
    if not data_path.exists():
        raise FileNotFoundError(f"Source data not found: {data_path}")

    raw = load_data(data_path, parse_sep(defaults["sep"]))
    dt_series = pd.to_datetime(raw.iloc[:, 0], format=defaults["datetime_format"], errors="coerce")
    valid_mask = dt_series.notna()
    if not valid_mask.any():
        raise ValueError(f"No valid datetimes parsed for {profile}.")

    raw = raw.loc[valid_mask].reset_index(drop=True)
    dt_series = dt_series.loc[valid_mask].reset_index(drop=True)
    ohlc = find_ohlc(raw).reset_index(drop=True)
    if len(ohlc) != len(dt_series):
        raise ValueError(f"OHLC rows and datetime rows do not match for {profile}.")

    ohlc.insert(0, "datetime", dt_series)
    return ohlc.sort_values("datetime").reset_index(drop=True)


def add_s1_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_ = out["open"]
    prev_close = close.shift(1)

    out["range"] = high - low
    out["signed_body"] = close - open_
    out["body"] = out["signed_body"].abs()
    out["upper_shadow"] = (high - pd.concat([open_, close], axis=1).max(axis=1)).clip(lower=0.0)
    out["lower_shadow"] = (pd.concat([open_, close], axis=1).min(axis=1) - low).clip(lower=0.0)
    out["return_1"] = close.pct_change()
    out["log_return"] = np.log(close / prev_close)

    tr_components = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    out["true_range"] = tr_components.max(axis=1)
    out["ATR_14"] = out["true_range"].rolling(window=14, min_periods=14).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    rsi = rsi.mask((avg_gain == 0.0) & (avg_loss > 0.0), 0.0)
    rsi = rsi.mask((avg_gain == 0.0) & (avg_loss == 0.0), 50.0)
    out["RSI_14"] = rsi

    ema_fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["MACD_line"] = ema_fast - ema_slow
    out["MACD_signal"] = out["MACD_line"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["MACD_hist"] = out["MACD_line"] - out["MACD_signal"]

    clean = out[["datetime", *BASE_COLUMNS, *FEATURE_COLUMNS]].replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(subset=[*BASE_COLUMNS, *FEATURE_COLUMNS]).reset_index(drop=True)
    for col in [*BASE_COLUMNS, *FEATURE_COLUMNS]:
        clean[col] = clean[col].astype("float32")
    return clean


def ensure_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing path without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


def merge_segment(segment_path: Path, features: pd.DataFrame) -> pd.DataFrame:
    segment = pd.read_csv(segment_path, parse_dates=["datetime"])
    merged = segment[["datetime"]].merge(features, on="datetime", how="inner")
    if merged.empty:
        raise RuntimeError(f"No rows left after feature merge for {segment_path}")
    return merged


def format_ts(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def write_fold_outputs(profile: str, features: pd.DataFrame, out_root: Path, overwrite: bool) -> list[dict]:
    s0_root = PROFILE_DEFAULTS[profile]["s0_fold_root"]
    if not s0_root.exists():
        raise FileNotFoundError(f"S0 fold root not found: {s0_root}")

    fold_dirs = sorted([p for p in s0_root.glob("fold*") if p.is_dir()])
    if not fold_dirs:
        raise RuntimeError(f"No fold directories found under {s0_root}")

    out_split_root = out_root / "splits" / profile
    out_split_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    for fold_dir in fold_dirs:
        fold_num = int(fold_dir.name.replace("fold", ""))
        out_fold_dir = out_split_root / f"fold{fold_num:02d}"
        out_fold_dir.mkdir(parents=True, exist_ok=True)

        train_df = merge_segment(fold_dir / "train_core.csv", features)
        val_df = merge_segment(fold_dir / "validation.csv", features)
        test_df = merge_segment(fold_dir / "test.csv", features)
        combined_df = pd.concat(
            [
                train_df.assign(segment="train_core"),
                val_df.assign(segment="validation"),
                test_df.assign(segment="test"),
            ],
            ignore_index=True,
        )

        outputs = {
            "train_core.csv": train_df,
            "validation.csv": val_df,
            "test.csv": test_df,
            "combined.csv": combined_df,
        }
        for name, frame in outputs.items():
            path = out_fold_dir / name
            ensure_output(path, overwrite)
            frame.to_csv(path, index=False)

        metadata = {
            "profile": profile,
            "scenario": "S1",
            "fold": fold_num,
            "train_core_start": format_ts(train_df["datetime"].min()),
            "train_core_end": format_ts(train_df["datetime"].max()),
            "validation_start": format_ts(val_df["datetime"].min()),
            "validation_end": format_ts(val_df["datetime"].max()),
            "test_start": format_ts(test_df["datetime"].min()),
            "test_end": format_ts(test_df["datetime"].max()),
            "train_core_samples": int(len(train_df)),
            "validation_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "combined_samples": int(len(combined_df)),
            "base_columns": BASE_COLUMNS,
            "feature_columns": FEATURE_COLUMNS,
        }
        metadata_path = out_fold_dir / "metadata.json"
        ensure_output(metadata_path, overwrite)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        summary_rows.append({k: v for k, v in metadata.items() if k not in {"base_columns", "feature_columns"}})

    write_schedules(out_split_root, profile, summary_rows, overwrite)
    return summary_rows


def write_csv(path: Path, frame: pd.DataFrame, overwrite: bool) -> None:
    ensure_output(path, overwrite)
    frame.to_csv(path, index=False)


def write_json(path: Path, payload: dict, overwrite: bool) -> None:
    ensure_output(path, overwrite)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_schedules(out_split_root: Path, profile: str, summary_rows: list[dict], overwrite: bool) -> None:
    schedule_df = pd.DataFrame(summary_rows).sort_values("fold").reset_index(drop=True)
    write_csv(out_split_root / "fold_schedule.csv", schedule_df, overwrite)

    if len(schedule_df) < TUNING_FOLD_COUNT + EVALUATION_FOLD_COUNT:
        raise RuntimeError(
            f"Need at least {TUNING_FOLD_COUNT + EVALUATION_FOLD_COUNT} folds, found {len(schedule_df)}."
        )

    recent_window = schedule_df.tail(TUNING_FOLD_COUNT + EVALUATION_FOLD_COUNT).reset_index(drop=True)
    tuning_df = recent_window.head(TUNING_FOLD_COUNT)
    evaluation_df = recent_window.tail(EVALUATION_FOLD_COUNT)

    write_csv(out_split_root / "fold_schedule_recent_window.csv", recent_window, overwrite)
    write_csv(out_split_root / "fold_schedule_last6.csv", tuning_df, overwrite)
    write_csv(out_split_root / "fold_schedule_tuning.csv", tuning_df, overwrite)
    write_csv(out_split_root / "fold_schedule_last3.csv", evaluation_df, overwrite)
    write_csv(out_split_root / "fold_schedule_evaluation.csv", evaluation_df, overwrite)

    scope = {
        "profile": profile,
        "scenario": "S1",
        "source_schedule": str(PROFILE_DEFAULTS[profile]["s0_fold_root"].resolve()),
        "total_folds": int(len(schedule_df)),
        "tuning_policy": {
            "description": "Use the 6 complete folds immediately preceding the final evaluation window.",
            "folds": [int(v) for v in tuning_df["fold"].tolist()],
        },
        "evaluation_policy": {
            "description": "Use the latest 3 complete folds for final comparative evaluation.",
            "folds": [int(v) for v in evaluation_df["fold"].tolist()],
        },
        "overlap": False,
        "feature_columns": FEATURE_COLUMNS,
    }
    write_json(out_split_root / "fold_scope_tvt_v02_s1.json", scope, overwrite)


def build_profile(profile: str, out_root: Path, overwrite: bool) -> dict:
    source = prepare_source_dataframe(profile)
    features = add_s1_features(source)

    feature_path = out_root / "data" / "features" / profile / f"eurusd_{profile}_s1_features.csv"
    write_csv(feature_path, features, overwrite)

    fold_rows = write_fold_outputs(profile, features, out_root, overwrite)
    feature_summary = {
        "profile": profile,
        "scenario": "S1",
        "source_data": str(PROFILE_DEFAULTS[profile]["data"].resolve()),
        "source_rows": int(len(source)),
        "feature_rows": int(len(features)),
        "dropped_warmup_rows": int(len(source) - len(features)),
        "feature_path": str(feature_path.resolve()),
        "first_datetime": format_ts(features["datetime"].min()),
        "last_datetime": format_ts(features["datetime"].max()),
        "base_columns": BASE_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,
        "fold_count": len(fold_rows),
    }
    write_json(out_root / "metadata" / f"dataset_manifest_{profile}.json", feature_summary, overwrite)
    return feature_summary


def main() -> None:
    args = parse_args()
    out_root = args.experiment_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for profile in args.profiles:
        summaries.append(build_profile(profile, out_root, args.overwrite))

    combined = {
        "scenario": "S1",
        "experiment_root": str(out_root),
        "profiles": summaries,
        "feature_columns": FEATURE_COLUMNS,
    }
    write_json(out_root / "metadata" / "dataset_manifest.json", combined, args.overwrite)
    for summary in summaries:
        print(
            f"{summary['profile']}: wrote {summary['feature_rows']} feature rows, "
            f"{summary['fold_count']} folds -> {summary['feature_path']}"
        )


if __name__ == "__main__":
    main()
