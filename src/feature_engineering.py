"""
src/feature_engineering.py
===========================
Time-series feature engineering module for the Bar Inventory Forecasting pipeline.

This module transforms the raw daily consumption DataFrame (produced by
DataLoader.aggregate_daily()) into a feature-rich DataFrame suitable for
training the XGBoost model and for use during iterative multi-step forecasting.

Features created
----------------
Calendar features (derived from the date column ds):
    - dow         : Day of week (0 = Monday, 6 = Sunday)
    - month       : Month of year (1 to 12)
    - is_weekend  : Binary flag -- 1 if Saturday or Sunday, else 0
    - day_of_year : Ordinal day within the year (1 to 366)

Lag features (configurable via model.lag_windows in config.yaml):
    - lag_1  : Consumption 1 day ago (captures yesterday's demand)
    - lag_7  : Consumption 7 days ago (captures same-day-last-week pattern)
    - lag_14 : Consumption 14 days ago (captures two-week seasonality)

Rolling statistics:
    - roll_mean_7 : 7-day rolling mean of consumption, shifted by 1 day
                    to avoid data leakage (uses only past values)

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> Models -> Forecasting -> Inventory

Design notes
------------
- All lag and rolling features are computed per item_key using
  groupby + transform / shift to prevent cross-item leakage.
- Rows with NaN lag values (the first N rows of each item's history) are
  dropped after feature creation; the caller receives a clean DataFrame.
- The function is intentionally stateless (pure function) so it can be
  called on any slice of data without side effects.

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    model.lag_windows        : List of lag periods in days, e.g. [1, 7, 14]
    model.rolling_mean_window: Window size for the rolling mean feature
"""

import pandas as pd


def create_features(data: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Add calendar, lag, and rolling-mean features to a daily consumption DataFrame.

    The function operates on the item_key grouping so that lag values
    never bleed across different bar-brand combinations.

    Parameters
    ----------
    data : pd.DataFrame
        Daily consumption DataFrame produced by DataLoader.aggregate_daily().
        Must contain at minimum the columns:
            - ds       : datetime64 date column
            - y        : daily consumption in ml (target variable)
            - item_key : composite bar-brand identifier

    cfg : dict
        Full configuration dictionary parsed from conf/config.yaml.
        Reads cfg["model"]["lag_windows"] and
        cfg["model"]["rolling_mean_window"].

    Returns
    -------
    pd.DataFrame
        A copy of data with additional feature columns appended.
        Rows containing NaN values (due to lag computation at the start of
        each item's history) are dropped and the index is reset.

    Notes
    -----
    - is_weekend uses weekday indices 5 (Saturday) and 6 (Sunday),
      consistent with pandas dt.dayofweek convention.
    - The rolling mean is shifted by 1 day (shift(1)) before rolling
      to ensure only past values are used -- preventing data leakage.

    Example
    -------
    >>> from src.feature_engineering import create_features
    >>> daily_feat = create_features(daily, cfg)
    >>> print(daily_feat.columns.tolist())
    ['bar', 'brand', 'ds', 'y', 'item_key', 'dow', 'month',
     'is_weekend', 'day_of_year', 'lag_1', 'lag_7', 'lag_14', 'roll_mean_7']
    """
    # Work on a copy to avoid mutating the caller's DataFrame
    df = data.copy()

    # ------------------------------------------------------------------
    # Calendar features
    # ------------------------------------------------------------------
    # Day of week: 0 = Monday, 6 = Sunday
    df["dow"] = df["ds"].dt.dayofweek

    # Month of year: 1 = January, 12 = December
    df["month"] = df["ds"].dt.month

    # Weekend flag: Saturday (5) and Sunday (6) typically see higher demand
    # in bar environments, making this a strong predictor.
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)

    # Day of year: captures annual seasonality (e.g., holiday periods)
    df["day_of_year"] = df["ds"].dt.dayofyear

    # ------------------------------------------------------------------
    # Lag features -- computed per item to prevent cross-item leakage
    # ------------------------------------------------------------------
    lag_windows = cfg["model"]["lag_windows"]  # e.g. [1, 7, 14]

    for lag in lag_windows:
        # shift(lag) within each item group gives the consumption lag days ago
        df[f"lag_{lag}"] = df.groupby("item_key")["y"].shift(lag)

    # ------------------------------------------------------------------
    # Rolling mean feature -- uses only past values (shift before rolling)
    # ------------------------------------------------------------------
    roll_window = cfg["model"]["rolling_mean_window"]  # e.g. 7

    df["roll_mean_7"] = df.groupby("item_key")["y"].transform(
        # shift(1) ensures we use yesterday's value as the most recent input,
        # then roll over the past roll_window days.
        lambda x: x.shift(1).rolling(roll_window, min_periods=1).mean()
    )

    # ------------------------------------------------------------------
    # Drop rows with NaN values introduced by lag computation
    # ------------------------------------------------------------------
    # The first max(lag_windows) rows of each item will have NaN lags.
    # Dropping them ensures the model only trains on complete feature rows.
    df = df.dropna().reset_index(drop=True)

    print(
        f"[FeatureEngineering] Features created: {len(df):,} rows after dropping NaN lags | "
        f"Columns added: dow, month, is_weekend, day_of_year, "
        + ", ".join(f"lag_{l}" for l in lag_windows)
        + f", roll_mean_{roll_window}"
    )

    return df
