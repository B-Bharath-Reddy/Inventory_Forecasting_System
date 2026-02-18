"""
src/models/prophet_model.py
============================
Facebook Prophet-based per-item demand forecasting model wrapper.

This module trains one Prophet model per bar-brand combination and
evaluates each model's accuracy on a held-out validation slice. The
trained models are stored in a dictionary keyed by item_key so the
forecasting engine can retrieve them at inference time.

Design philosophy
-----------------
Prophet is chosen as the per-item model because:

- It natively handles weekly and yearly seasonality without manual
  feature engineering.
- It is robust to missing dates (common in bar inventory data where
  some brands are not served every day).
- It supports external regressors (is_weekend, lag_7) that
  capture domain-specific demand drivers.

Items with fewer than model.min_model_history days of history are
skipped -- their Prophet MAE is set to np.inf so the forecasting engine
falls back to XGBoost or the mean-based fallback.

Training strategy
-----------------
- For each item, the data is split 80/20 (configurable via
  model.prophet.train_split_ratio) chronologically.
- Two external regressors are added:
    - is_weekend : Binary flag for Saturday/Sunday
    - lag_7      : Consumption 7 days ago (same-day-last-week signal)
- The lag_7 column in the future (validation) DataFrame is populated
  using the last 7 known training values followed by shifted validation
  values -- this approximates what would be available in production.

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> ProphetForecaster -> Forecasting -> Inventory

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    model.min_model_history            : Minimum days of history required
    model.prophet.weekly_seasonality   : Enable weekly seasonality
    model.prophet.yearly_seasonality   : Enable yearly seasonality
    model.prophet.train_split_ratio    : Fraction of data used for training
    model.prophet.min_train_rows       : Minimum rows after NaN drop

Dependencies
------------
- prophet          : Facebook Prophet time-series forecasting library
- sklearn.metrics  : mean_absolute_error for per-item evaluation
- pandas           : DataFrame operations
- numpy            : np.inf sentinel for skipped items
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from prophet import Prophet


class ProphetForecaster:
    """
    Per-item Prophet demand forecaster for all bar-brand combinations.

    Trains one Prophet model per item_key (bar-brand pair) when
    sufficient historical data is available. Items with insufficient
    history are assigned an infinite MAE so the forecasting engine
    automatically falls back to XGBoost or the mean-based fallback.

    Attributes
    ----------
    cfg : dict
        Full configuration dictionary from conf/config.yaml.
    models : dict[str, Prophet]
        Mapping of item_key to trained Prophet model.
        Populated by train_all().
    mae_per_item : dict[str, float]
        Mapping of item_key to validation MAE (or np.inf if skipped).
        Populated by train_all().

    Example
    -------
    >>> prophet_forecaster = ProphetForecaster(cfg)
    >>> prophet_forecaster.train_all(daily)
    >>> mae = prophet_forecaster.mae_per_item["Johnson's Bar_Smirnoff"]
    """

    def __init__(self, cfg: dict) -> None:
        """
        Initialise the ProphetForecaster with the application configuration.

        Parameters
        ----------
        cfg : dict
            Full configuration dictionary parsed from conf/config.yaml.
        """
        self.cfg = cfg

        # Trained Prophet models keyed by item_key
        self.models: dict[str, Prophet] = {}

        # Per-item validation MAE (np.inf for items that were skipped)
        self.mae_per_item: dict[str, float] = {}

    def train_all(self, daily: pd.DataFrame) -> "ProphetForecaster":
        """
        Train one Prophet model per bar-brand item and evaluate on validation data.

        Iterates over all unique item_key values in daily. For each
        item, it:
            1. Checks whether the item has enough history (min_model_history).
            2. Adds is_weekend and lag_7 regressors.
            3. Drops NaN rows introduced by the lag feature.
            4. Checks whether the resulting training set meets min_train_rows.
            5. Splits the data 80/20 chronologically.
            6. Trains a Prophet model with the configured seasonality settings.
            7. Evaluates on the validation slice and stores the MAE.

        Parameters
        ----------
        daily : pd.DataFrame
            Daily aggregated consumption DataFrame produced by
            DataLoader.aggregate_daily(). Must contain columns:
            item_key, ds (datetime64), y (float).

        Returns
        -------
        ProphetForecaster
            Returns self to allow method chaining.

        Notes
        -----
        - Prophet requires the input DataFrame to have exactly two columns
          named ds and y (plus any regressor columns).
        - The lag_7 column in the validation future DataFrame is
          constructed by concatenating the last 7 training values with the
          shifted validation values. This is an approximation of the
          lag values that would be available in a real deployment.
        - Items that fail any of the data-sufficiency checks are assigned
          mae_per_item[key] = np.inf and are not stored in self.models.
        """
        prophet_cfg = self.cfg["model"]["prophet"]
        min_history = self.cfg["model"]["min_model_history"]
        train_ratio = prophet_cfg["train_split_ratio"]
        min_train_rows = prophet_cfg["min_train_rows"]

        total_items = daily["item_key"].nunique()
        trained_count = 0
        skipped_count = 0

        print(f"[Prophet] Training per-item models for {total_items} items...")

        for key, group in daily.groupby("item_key"):
            # Check 1: Minimum history requirement.
            # Items with fewer than min_history days cannot produce reliable
            # forecasts; assign infinite MAE to trigger fallback.
            if len(group) < min_history:
                self.mae_per_item[key] = np.inf
                skipped_count += 1
                continue

            # Prepare Prophet input DataFrame.
            # Prophet requires exactly ds and y columns (plus regressors).
            df_p = group[["ds", "y"]].copy()

            # Add weekend regressor: Saturday (5) and Sunday (6)
            df_p["is_weekend"] = df_p["ds"].dt.weekday.isin([5, 6]).astype(int)

            # Add lag_7 regressor: consumption 7 days ago (same-day-last-week)
            df_p["lag_7"] = df_p["y"].shift(7)

            # Drop NaN rows introduced by the lag_7 shift
            df_p = df_p.dropna()

            # Check 2: Minimum training rows after NaN drop.
            if len(df_p) < min_train_rows:
                self.mae_per_item[key] = np.inf
                skipped_count += 1
                continue

            # Chronological 80/20 split
            split_idx = int(len(df_p) * train_ratio)
            train_p = df_p.iloc[:split_idx]
            test_p = df_p.iloc[split_idx:]

            # Train Prophet model
            m = Prophet(
                weekly_seasonality=prophet_cfg["weekly_seasonality"],
                yearly_seasonality=prophet_cfg["yearly_seasonality"],
            )
            # Register external regressors before fitting
            m.add_regressor("is_weekend")
            m.add_regressor("lag_7")
            m.fit(train_p)

            # Build future DataFrame for validation.
            # The future DataFrame must include the regressor columns.
            future = test_p[["ds", "is_weekend"]].copy()

            # Approximate lag_7 for the validation period:
            # - First 7 rows: use the last 7 known training values
            # - Remaining rows: use the shifted validation y values
            lag_7_values = (
                list(train_p["y"].tail(7))
                + list(test_p["y"].shift(7).iloc[7:])
            )
            future["lag_7"] = lag_7_values
            future = future.dropna()

            # Skip if no valid future rows remain after NaN drop
            if len(future) == 0:
                self.mae_per_item[key] = np.inf
                skipped_count += 1
                continue

            # Generate predictions and compute MAE
            forecast = m.predict(future)
            mae = mean_absolute_error(
                test_p.loc[future.index, "y"],
                forecast["yhat"],
            )

            # Store the trained model and its validation MAE
            self.mae_per_item[key] = mae
            self.models[key] = m
            trained_count += 1

        print(
            f"[Prophet] Done. Trained: {trained_count} | "
            f"Skipped (insufficient data): {skipped_count}"
        )
        return self
