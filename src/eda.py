"""
src/eda.py
==========
Exploratory Data Analysis (EDA) module for the Bar Inventory Forecasting pipeline.

This module performs descriptive analysis on the cleaned transaction-level
DataFrame and produces a 4-panel visualisation saved as a PNG file. It is
designed to run after data loading and validation but before model training,
giving analysts a quick overview of demand patterns.

Analyses performed
------------------
1. Average consumption by day of week -- identifies which days drive the
   highest demand (e.g., weekends vs. weekdays).
2. Average consumption by bar -- ranks bars by their average per-record
   consumption, highlighting high-volume locations.
3. Top 10 bars by total consumption -- shows which bars consume the most
   volume in aggregate over the full dataset period.
4. Distribution of consumption -- histogram of non-zero consumption values
   to understand the spread and skewness of demand.

Additionally, the module adds EDA-specific temporal features to the DataFrame
(day name, hour, week of year) that are useful for ad-hoc analysis but are
not passed to the ML models (which use the leaner feature set from
feature_engineering.py).

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> Models -> Forecasting -> Inventory

Output
------
A 4-panel PNG chart saved to the path specified by cfg["paths"]["eda_chart"].

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    paths.eda_chart : File path for the saved visualisation PNG
"""

import matplotlib.pyplot as plt
import pandas as pd


# Ordered list of day names used to reindex the day-of-week aggregation
# so the bar chart always displays Monday to Sunday left to right.
_DAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


def run_eda(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Perform exploratory data analysis and generate a 4-panel visualisation.

    The function enriches the input DataFrame with additional temporal
    features (day name, hour, week of year), prints summary statistics to
    stdout, and saves a 4-panel chart to disk.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction-level DataFrame produced by
        DataLoader.validate(). Must contain at minimum:
            - datetime    : datetime64 column
            - bar         : bar name string
            - consumed_ml : consumption in ml (float/int)

    cfg : dict
        Full configuration dictionary parsed from conf/config.yaml.
        Reads cfg["paths"]["eda_chart"] for the output file path.

    Returns
    -------
    pd.DataFrame
        A copy of df enriched with the following additional columns:
            - date         : date portion of datetime
            - day_of_week  : integer 0 (Mon) to 6 (Sun)
            - day_of_month : integer 1 to 31
            - month        : integer 1 to 12
            - week_of_year : ISO week number
            - hour         : hour of day (0 to 23)
            - is_weekend   : 1 if Fri/Sat/Sun, else 0
            - day_name     : human-readable day name string

    Notes
    -----
    - Only non-zero consumption rows are included in the histogram to avoid
      distorting the distribution with zero-consumption records (e.g., days
      when a bar was closed or a brand was out of stock).
    - The chart is saved at 300 DPI for print-quality output.

    Example
    -------
    >>> from src.eda import run_eda
    >>> df_enriched = run_eda(df_clean, cfg)
    """
    # Work on a copy so the original DataFrame is not mutated
    df = df.copy()

    # ------------------------------------------------------------------
    # Add temporal features for EDA (not used by ML models)
    # ------------------------------------------------------------------

    # Date only (no time component) -- useful for daily grouping in analysis
    df["date"] = df["datetime"].dt.date

    # Integer day of week: 0 = Monday, 6 = Sunday
    df["day_of_week"] = df["datetime"].dt.dayofweek

    # Day within the month (1 to 31)
    df["day_of_month"] = df["datetime"].dt.day

    # Month of year (1 to 12)
    df["month"] = df["datetime"].dt.month

    # ISO week number -- useful for spotting weekly seasonality
    df["week_of_year"] = df["datetime"].dt.isocalendar().week

    # Hour of day -- useful if intra-day patterns are of interest
    df["hour"] = df["datetime"].dt.hour

    # Weekend flag: Friday (4), Saturday (5), Sunday (6) are considered
    # weekend days in a hospitality context (bars are busier Thu-Sun).
    df["is_weekend"] = df["day_of_week"].isin([4, 5, 6]).astype(int)

    # Human-readable day name for chart labels
    df["day_name"] = df["day_of_week"].apply(lambda x: _DAY_NAMES[x])

    # ------------------------------------------------------------------
    # Summary statistics printed to stdout
    # ------------------------------------------------------------------

    # Average consumption per day of week -- reindex to enforce Mon to Sun order
    avg_by_day = (
        df.groupby("day_name")["consumed_ml"]
        .mean()
        .reindex(_DAY_NAMES)
    )
    print("\n[EDA] Average Consumption by Day of Week (ml):")
    print(avg_by_day.to_string())

    # Average consumption per bar -- sorted descending to highlight top bars
    avg_by_bar = (
        df.groupby("bar")["consumed_ml"]
        .mean()
        .sort_values(ascending=False)
    )
    print("\n[EDA] Average Consumption by Bar (ml):")
    print(avg_by_bar.to_string())

    # Top 10 bars by total consumption volume
    top_bars = (
        df.groupby("bar")["consumed_ml"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    print("\n[EDA] Top 10 Bars by Total Consumption (ml):")
    print(top_bars.to_string())

    # ------------------------------------------------------------------
    # 4-panel visualisation
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Panel 1: Average consumption by day of week (bar chart)
    ax1 = axes[0, 0]
    avg_by_day.plot(kind="bar", color="steelblue", ax=ax1)
    ax1.set_title("Average Consumption by Day of Week", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Day of Week")
    ax1.set_ylabel("Average Consumption (ml)")
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Average consumption by bar (horizontal bar chart)
    ax2 = axes[0, 1]
    avg_by_bar.plot(kind="barh", color="coral", ax=ax2)
    ax2.set_title("Average Consumption by Bar", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Average Consumption (ml)")
    ax2.set_ylabel("Bar Name")
    ax2.grid(axis="x", alpha=0.3)

    # Panel 3: Top 10 bars by total consumption (bar chart)
    ax3 = axes[1, 0]
    top_bars.plot(kind="bar", color="lightgreen", ax=ax3)
    ax3.set_title("Top 10 Bars by Total Consumption", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Bar Name")
    ax3.set_ylabel("Total Consumption (ml)")
    ax3.tick_params(axis="x", rotation=45)
    # Align long bar names to the right for readability
    for label in ax3.get_xticklabels():
        label.set_ha("right")
    ax3.grid(axis="y", alpha=0.3)

    # Panel 4: Distribution of non-zero consumption values (histogram)
    ax4 = axes[1, 1]
    non_zero = df[df["consumed_ml"] > 0]["consumed_ml"]
    non_zero.hist(bins=50, color="purple", alpha=0.7, ax=ax4)
    ax4.set_title("Distribution of Consumption (non-zero)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Consumption (ml)")
    ax4.set_ylabel("Frequency")
    ax4.grid(axis="y", alpha=0.3)

    # Adjust spacing between panels
    plt.tight_layout()

    # Save the figure to the configured output path
    chart_path = cfg["paths"]["eda_chart"]
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close(fig)  # Release memory -- important in long-running pipelines

    print(f"\n[EDA] Visualisation saved to: {chart_path}")

    return df
