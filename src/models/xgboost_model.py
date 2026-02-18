"""
src/models/xgboost_model.py
============================
XGBoost-based demand forecasting model wrapper.

This module wraps the XGBoost gradient-boosted tree regressor in a clean
class interface that integrates with the Bar Inventory Forecasting pipeline.

Design philosophy
-----------------
A single global XGBoost model is trained across all bar-brand combinations
simultaneously. This is intentional:

- It allows the model to learn cross-item patterns (e.g., weekends are busy
  across all bars, not just one).
- It avoids the cold-start problem for items with limited history.
- It produces a single, auditable model artefact rather than dozens of
  per-item models.

The model is evaluated per item after training so that the forecasting
engine can compare its accuracy against the per-item Prophet models and
select the better one for each bar-brand pair.

Training strategy
-----------------
- A time-based split is used: the last model.validation_days days
  of the dataset are held out as a validation set.
- Features used: all columns in the feature-engineered DataFrame except
  the target (y), the date (ds), and the identifier columns
  (bar, brand, item_key).

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> XGBoostForecaster -> Forecasting -> Inventory

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    model.validation_days          : Days held out for validation
    model.xgboost.n_estimators     : Number of boosting rounds
    model.xgboost.max_depth        : Maximum tree depth
    model.xgboost.learning_rate    : Shrinkage rate
    model.xgboost.n_jobs           : Parallel CPU threads (-1 = all)
    model.xgboost.random_state     : Random seed for reproducibility

Dependencies
------------
- xgboost          : Gradient-boosted tree implementation
- sklearn.metrics  : mean_absolute_error for per-item evaluation
- pandas           : DataFrame operations
- numpy            : Numerical utilities
"""

import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor


class XGBoostForecaster:
    """
    Global XGBoost demand forecaster for all bar-brand combinations.

    Trains a single XGBRegressor on the full feature-engineered dataset
    (minus the validation window) and computes per-item MAE on the held-out
    validation set.

    Attributes
    ----------
    cfg : dict
        Full configuration dictionary from conf/config.yaml.
    model : XGBRegressor or None
        The trained XGBoost model. None until train() is called.
    feature_cols : list[str] or None
        List of feature column names used during training.
        None until train() is called.
    mae_per_item : dict[str, float]
        Mapping of item_key to validation MAE.
        Empty until train() is called.

    Example
    -------
    >>> xgb_forecaster = XGBoostForecaster(cfg)
    >>> xgb_forecaster.train(daily_feat)
    >>> mae_dict = xgb_forecaster.mae_per_item
    """

    def __init__(self, cfg: dict) -> None:
        """
        Initialise the XGBoostForecaster with the application configuration.

        Parameters
        ----------
        cfg : dict
            Full configuration dictionary parsed from conf/config.yaml.
        """
        self.cfg = cfg

        # Model and metadata -- populated after train() is called
        self.model: XGBRegressor | None = None
        self.feature_cols: list[str] | None = None

        # Per-item MAE on the validation set -- populated after train()
        self.mae_per_item: dict[str, float] = {}

    def train(self, daily_feat: pd.DataFrame) -> "XGBoostForecaster":
        """
        Train the global XGBoost model using a time-based train/validation split.

        The last model.validation_days days of daily_feat are held out
        for validation. The model is trained on all remaining rows.

        After training, _evaluate_per_item() is called automatically to
        populate self.mae_per_item.

        Parameters
        ----------
        daily_feat : pd.DataFrame
            Feature-engineered daily DataFrame produced by
            create_features() in src/feature_engineering.py.
            Must contain columns: ds, y, bar, brand,
            item_key, and all feature columns.

        Returns
        -------
        XGBoostForecaster
            Returns self to allow method chaining.

        Notes
        -----
        - Feature columns are determined dynamically by excluding the
          non-feature columns (y, ds, bar, brand, item_key).
          This makes the class robust to changes in the feature set.
        """
        xgb_cfg = self.cfg["model"]["xgboost"]
        validation_days = self.cfg["model"]["validation_days"]

        # Time-based train/validation split.
        # Use the last validation_days days as the held-out validation set.
        # This mimics real-world deployment where the model is evaluated on
        # future data it has never seen.
        split_date = daily_feat["ds"].max() - timedelta(days=validation_days)
        train_df = daily_feat[daily_feat["ds"] <= split_date]
        test_df = daily_feat[daily_feat["ds"] > split_date]

        # Determine feature columns.
        # Exclude identifier and target columns; everything else is a feature.
        non_feature_cols = {"y", "ds", "bar", "brand", "item_key"}
        self.feature_cols = [
            c for c in daily_feat.columns if c not in non_feature_cols
        ]

        print(
            f"[XGBoost] Training on {len(train_df):,} rows | "
            f"Validating on {len(test_df):,} rows | "
            f"Features: {self.feature_cols}"
        )

        # Instantiate and train the model
        self.model = XGBRegressor(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            n_jobs=xgb_cfg["n_jobs"],
            random_state=xgb_cfg["random_state"],
        )
        self.model.fit(train_df[self.feature_cols], train_df["y"])

        # Evaluate per item on the validation set
        self._evaluate_per_item(test_df)

        print(
            f"[XGBoost] Training complete. "
            f"Items evaluated: {len(self.mae_per_item)}"
        )
        return self

    def _evaluate_per_item(self, test_df: pd.DataFrame) -> None:
        """
        Compute per-item Mean Absolute Error on the validation set.

        Iterates over each unique item_key in the validation DataFrame,
        generates predictions using the trained model, and stores the MAE
        in self.mae_per_item.

        Parameters
        ----------
        test_df : pd.DataFrame
            Held-out validation DataFrame (same schema as training data).

        Notes
        -----
        - Items with zero validation rows are skipped (their MAE is not set,
          so the forecasting engine will treat them as having infinite XGBoost
          MAE and prefer Prophet or Fallback).
        - This method is called automatically by train() and is not
          intended to be called directly by external code.
        """
        for key, group in test_df.groupby("item_key"):
            # Skip items with no validation data
            if len(group) == 0:
                continue

            # Predict on the validation rows for this item
            predictions = self.model.predict(group[self.feature_cols])

            # Store the MAE -- lower is better; used for model selection
            self.mae_per_item[key] = mean_absolute_error(group["y"], predictions)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate demand predictions for a given feature matrix.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix with the same columns as used during training
            (i.e., self.feature_cols).

        Returns
        -------
        np.ndarray
            Array of predicted consumption values in ml.

        Raises
        ------
        RuntimeError
            If train() has not been called before predict().
        """
        if self.model is None:
            raise RuntimeError("Call train() before predict().")

        # Ensure the input has the correct feature columns in the correct order
        return self.model.predict(X[self.feature_cols])
