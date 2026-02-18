"""
src/forecasting.py
==================
Demand-During-Lead-Time (DDLT) forecasting engine.

This module is the decision layer of the Bar Inventory Forecasting pipeline.
For each bar-brand item it selects the best available forecasting strategy
and returns the total predicted consumption over the lead-time horizon
(default: 3 days).

Model selection hierarchy
--------------------------
For each item_key the engine evaluates three strategies in priority order:

1. Prophet (preferred when trained and MAE < XGBoost MAE)
   - Uses the per-item Prophet model stored in ProphetForecaster.models.
   - Generates a future DataFrame with is_weekend and lag_7 regressors
     and sums the yhat values over the lead-time window.

2. XGBoost (used when Prophet is unavailable or less accurate)
   - Requires at least 30 days of history for the item.
   - Performs iterative multi-step forecasting: predicts one day at a time,
     appending each prediction to the history so that lag features for the
     next step can be computed correctly.
   - This avoids the direct multi-step bias where all steps use the same
     stale lag values.

3. Fallback (mean-based, used when data is insufficient for ML)
   - Computes the historical mean daily consumption and multiplies by the
     lead-time window.
   - Used for items with fewer than 30 days of history.

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> Models -> Forecasting -> Inventory

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    business.lead_time_days : Number of days to forecast ahead (DDLT window)
    model.lag_windows       : Lag periods used during iterative XGBoost steps

Dependencies
------------
- pandas   : DataFrame operations
- numpy    : np.inf sentinel and numerical utilities
- datetime : timedelta for date arithmetic
"""

import numpy as np
import pandas as pd
from datetime import timedelta

from src.models.xgboost_model import XGBoostForecaster
from src.models.prophet_model import ProphetForecaster


def get_ddl_forecast(
    key: str,
    daily: pd.DataFrame,
    daily_feat: pd.DataFrame,
    xgb_forecaster: XGBoostForecaster,
    prophet_forecaster: ProphetForecaster,
    cfg: dict,
) -> tuple[float, str]:
    """
    Compute the total forecasted consumption over the lead-time window for one item.

    Selects the best available model (Prophet > XGBoost > Fallback) based on
    validation MAE and returns the summed demand forecast for the next
    lead_time_days days.

    Parameters
    ----------
    key : str
        Composite item identifier in the format "<bar>_<brand>".
    daily : pd.DataFrame
        Daily aggregated consumption DataFrame (output of
        DataLoader.aggregate_daily()). Used for history lookup and
        fallback mean computation.
    daily_feat : pd.DataFrame
        Feature-engineered daily DataFrame (output of create_features()).
        Used as the starting state for iterative XGBoost forecasting.
    xgb_forecaster : XGBoostForecaster
        Trained XGBoost forecaster instance. Provides mae_per_item and
        the predict() method.
    prophet_forecaster : ProphetForecaster
        Trained Prophet forecaster instance. Provides mae_per_item and
        the models dictionary.
    cfg : dict
        Full configuration dictionary parsed from conf/config.yaml.

    Returns
    -------
    tuple[float, str]
        A 2-tuple of:
            - ddlt_ml (float): Total forecasted consumption in ml over
              the lead-time window.
            - model_used (str): One of "Prophet", "XGBoost",
              or "Fallback" -- indicates which strategy was selected.

    Notes
    -----
    - The XGBoost iterative loop appends each day's prediction to a running
      history DataFrame so that lag features (lag_1, lag_7, lag_14) for the
      next step are computed from the most recent available values (a mix of
      real history and prior predictions).
    - Predictions are clipped to zero at the end of each step to prevent
      negative demand values from propagating through the lag chain.

    Example
    -------
    >>> ddlt_ml, model_used = get_ddl_forecast(
    ...     key="Johnson's Bar_Smirnoff",
    ...     daily=daily,
    ...     daily_feat=daily_feat,
    ...     xgb_forecaster=xgb_forecaster,
    ...     prophet_forecaster=prophet_forecaster,
    ...     cfg=cfg,
    ... )
    >>> print(f"Forecast: {ddlt_ml:.1f} ml using {model_used}")
    """
    # Read lead-time window from config
    lead_time_days = cfg["business"]["lead_time_days"]
    lag_windows = cfg["model"]["lag_windows"]

    # Retrieve per-item MAE scores for model selection
    xgb_mae = xgb_forecaster.mae_per_item.get(key, np.inf)
    prophet_mae = prophet_forecaster.mae_per_item.get(key, np.inf)

    # Filter the daily history for this specific item
    group = daily[daily["item_key"] == key].copy()

    # ==========================================================================
    # STRATEGY 1: PROPHET
    # Preferred when a Prophet model was trained AND its MAE beats XGBoost.
    # ==========================================================================
    if prophet_mae < xgb_mae and key in prophet_forecaster.models:
        m = prophet_forecaster.models[key]

        # Build a future DataFrame extending lead_time_days beyond the
        # last known date. make_future_dataframe includes all historical
        # dates plus the new forecast horizon.
        future = m.make_future_dataframe(periods=lead_time_days)

        # Add the weekend regressor for the future dates
        future["is_weekend"] = future["ds"].dt.weekday.isin([5, 6]).astype(int)

        # Approximate lag_7 for the forecast horizon using the last 7 known
        # consumption values. For days beyond 7, pad with zeros (conservative).
        future["lag_7"] = (
            list(group["y"].tail(7))
            + [0] * max(0, lead_time_days - 7)
        )

        # Generate the forecast and sum only the new (future) rows
        fc = m.predict(future)
        ddlt_ml = fc["yhat"].tail(lead_time_days).sum()

        # Clip to zero -- Prophet can produce negative yhat for low-demand items
        ddlt_ml = max(0.0, ddlt_ml)
        return ddlt_ml, "Prophet"

    # ==========================================================================
    # STRATEGY 2: XGBOOST (iterative multi-step)
    # Used when Prophet is unavailable or less accurate, and the item has
    # at least 30 days of history to provide meaningful lag features.
    # ==========================================================================
    elif len(group) > 30:
        # Retrieve the last 60 rows of feature-engineered data for this item
        # as the starting state for the iterative forecast loop.
        item_feat = daily_feat[daily_feat["item_key"] == key].tail(60).copy()

        # If no feature rows exist (e.g., all rows were dropped due to NaN lags),
        # fall back to the mean-based estimate.
        if len(item_feat) == 0:
            return group["y"].mean() * lead_time_days, "Fallback"

        forecasts = []                    # Accumulates per-day predictions
        current_state = item_feat.copy()  # Running history (grows each step)

        for i in range(lead_time_days):
            # Build the feature row for the next forecast date
            new_row = current_state.iloc[-1:].copy()
            new_date = current_state["ds"].max() + timedelta(days=i + 1)

            # Update calendar features for the new date
            new_row["ds"] = new_date
            new_row["dow"] = new_date.dayofweek
            new_row["is_weekend"] = 1 if new_date.weekday() >= 5 else 0
            new_row["month"] = new_date.month
            new_row["day_of_year"] = new_date.dayofyear

            # Update lag features from running history.
            # Append the most recent prediction to the history so that
            # lag_1 for the next step reflects the current step's prediction.
            hist = current_state.copy()
            if forecasts:
                # Append a minimal row with just the predicted y and date
                hist = pd.concat(
                    [
                        hist,
                        pd.DataFrame(
                            [{"y": max(0.0, forecasts[-1]),
                              "ds": new_date - timedelta(days=1)}]
                        ),
                    ],
                    ignore_index=True,
                )

            # Compute lag features from the updated history
            for lag in lag_windows:
                if len(hist) >= lag:
                    new_row[f"lag_{lag}"] = hist["y"].iloc[-lag]
                else:
                    # Not enough history -- use the mean as a safe fallback
                    new_row[f"lag_{lag}"] = hist["y"].mean()

            # Compute the rolling mean from the last 7 values in history
            recent_7 = hist["y"].tail(7)
            new_row["roll_mean_7"] = recent_7.mean()

            # Predict -- reshape to (1, n_features) as XGBoost expects a 2D array.
            X_input = new_row[xgb_forecaster.feature_cols].values.reshape(1, -1)
            pred = float(xgb_forecaster.model.predict(X_input)[0])

            # Clip negative predictions to zero (demand cannot be negative)
            pred = max(0.0, pred)

            forecasts.append(pred)

            # Append the new row to the running state for the next iteration
            new_row["y"] = pred
            current_state = pd.concat([current_state, new_row], ignore_index=True)

        return sum(forecasts), "XGBoost"

    # ==========================================================================
    # STRATEGY 3: FALLBACK (mean-based)
    # Used when the item has fewer than 30 days of history -- not enough for
    # reliable lag-based ML forecasting.
    # ==========================================================================
    else:
        mean_demand = group["y"].mean()
        return mean_demand * lead_time_days, "Fallback"
