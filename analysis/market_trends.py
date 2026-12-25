"""Construction-year and rental-market summaries from the original Divar CSV.

Run from the repository root: python -m analysis.market_trends --data "00. Datasets/Divar.csv"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["construction_year", "cat2_slug", "created_at_month", "transformed_rent", "rent_value"]
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def as_number(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.translate(DIGITS).str.replace(r"[,٬\s]", "", regex=True)
    return pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)


def construction_summary(values: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Count explicitly recorded Jalali years; do not invent a year for older bands."""
    normalized = as_number(values)
    valid = normalized.between(1200, 1500) & normalized.mod(1).eq(0)
    years = normalized.loc[valid].astype(int)
    counts = years.value_counts().sort_index().rename_axis("construction_year").reset_index(name="listings")
    return counts, {"input_rows": len(values), "valid_years": len(years), "excluded_or_unknown": len(values) - len(years)}


def rental_summary(frame: pd.DataFrame, low: float = 0.01, high: float = 0.90,
                   rent_cap: float | None = 800_000_000, min_count: int = 10) -> tuple[pd.DataFrame, dict]:
    """Compare untrimmed and filtered transformed-rent aggregates by listing month.

    Quantiles are applied globally over valid residential-rent observations.
    A cap on raw rent_value is optional. This describes listings, not transactions.
    """
    if not 0 <= low < high <= 1:
        raise ValueError("Require 0 <= low < high <= 1.")
    if min_count < 1:
        raise ValueError("min_count must be positive.")
    if rent_cap is not None and (not np.isfinite(rent_cap) or rent_cap <= 0):
        raise ValueError("rent_cap must be finite and positive, or None.")
    rent = frame.loc[frame["cat2_slug"].eq("residential-rent")].copy()
    rent["month"] = pd.to_datetime(rent["created_at_month"], errors="coerce").dt.to_period("M")
    rent["value"] = as_number(rent["transformed_rent"])
    valid = rent.loc[rent["month"].notna() & rent["value"].gt(0)].copy()
    if valid.empty:
        raise ValueError("No residential rent rows with a valid date and positive transformed rent.")
    lower, upper = valid["value"].quantile([low, high]).tolist()
    filtered = valid.loc[valid["value"].between(lower, upper)].copy()
    if rent_cap is not None:
        raw = as_number(filtered["rent_value"])
        filtered = filtered.loc[raw.ge(0) & raw.lt(rent_cap)]
    raw_stats = valid.groupby("month")["value"].agg(raw_count="count", raw_mean="mean", raw_median="median")
    filtered_stats = filtered.groupby("month")["value"].agg(
        filtered_count="count", filtered_mean="mean", filtered_median="median"
    )
    monthly = raw_stats.join(filtered_stats).reset_index()
    monthly["filtered_count"] = monthly["filtered_count"].fillna(0).astype(int)
    monthly["reportable"] = monthly["filtered_count"].ge(min_count)
    monthly["month"] = monthly["month"].astype(str)
    meta = {
        "residential_rent_rows": len(rent), "valid_date_and_positive_rent": len(valid),
        "filtered_rows": len(filtered), "months_meeting_min_count": int(monthly["reportable"].sum()),
        "quantile_low": low, "quantile_high": high, "lower_cutoff": float(lower),
        "upper_cutoff": float(upper), "raw_rent_cap": rent_cap, "min_count": min_count,
        "target_column": "transformed_rent", "calendar_binning": "Gregorian source month"
    }
    return monthly, meta


def month_labels(months: pd.Series, calendar: str) -> list[str]:
    if calendar == "gregorian":
        return months.tolist()
    try:
        import jdatetime
    except ImportError as exc:
        raise ValueError("Install jdatetime to use --calendar jalali.") from exc
    # The source records Gregorian months, not day-level dates. Label their first
    # days in Jalali without claiming to have re-aggregated into Jalali months.
    return [
        jdatetime.date.fromgregorian(date=pd.Timestamp(month + "-01").date()).strftime("%Y-%m-%d")
        for month in months
    ]


def write_plots(construction: pd.DataFrame, monthly: pd.DataFrame, output: Path, calendar: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(construction["construction_year"], construction["listings"], color="#156b79")
    ax.set(title="Recorded construction years", xlabel="Construction year (Jalali)", ylabel="Listings")
    fig.tight_layout()
    fig.savefig(output / "construction_years.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(monthly))
    ax.plot(x, monthly["raw_median"], color="#6b7280", label="Untrimmed median", marker="o")
    visible = monthly["reportable"]
    ax.plot(x, monthly["filtered_mean"].where(visible), color="#156b79", label="Filtered mean", marker="o")
    ax.plot(x, monthly["filtered_median"].where(visible), color="#d97706", label="Filtered median", marker=".")
    labels = month_labels(monthly["month"], calendar)
    stride = max(1, (len(x) + 11) // 12)
    ax.set_xticks(x[::stride], labels[::stride], rotation=35, ha="right")
    ax.set(title="Residential rental listings: monthly transformed rent",
           xlabel="Gregorian source month" if calendar == "gregorian" else "Jalali date of Gregorian month start",
           ylabel="Transformed rent (source CSV units)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "rent_trends.png", dpi=150)
    plt.close(fig)


def run(data: Path, output: Path, low: float, high: float, rent_cap: float | None,
        min_count: int, calendar: str) -> dict:
    frame = pd.read_csv(data, usecols=COLUMNS, low_memory=False)
    construction, construction_meta = construction_summary(frame["construction_year"])
    monthly, rent_meta = rental_summary(frame, low, high, rent_cap, min_count)
    # Fail before creating partial outputs if requested calendar is unavailable.
    month_labels(monthly["month"], calendar)
    output.mkdir(parents=True, exist_ok=True)
    construction.to_csv(output / "construction_years.csv", index=False)
    monthly.to_csv(output / "rent_trends.csv", index=False)
    write_plots(construction, monthly, output, calendar)
    report = {"input_rows": len(frame), "construction": construction_meta, "rent": rent_meta,
              "plot_calendar": calendar}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("00. Datasets/Divar.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/market_trends"))
    parser.add_argument("--quantile-low", type=float, default=0.01)
    parser.add_argument("--quantile-high", type=float, default=0.90)
    parser.add_argument("--rent-cap", type=float, default=800_000_000,
                        help="Set to 0 to disable the raw-rent cap.")
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument("--calendar", choices=["gregorian", "jalali"], default="gregorian")
    args = parser.parse_args()
    try:
        report = run(args.data, args.output, args.quantile_low, args.quantile_high,
                     None if args.rent_cap == 0 else args.rent_cap, args.min_count, args.calendar)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
