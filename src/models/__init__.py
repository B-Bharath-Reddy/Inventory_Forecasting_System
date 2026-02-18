"""
src/models/__init__.py
======================
Package initialiser for the models sub-package.

This sub-package exposes two model wrappers used by the forecasting engine:

    - XGBoostForecaster  : Trains a single global gradient-boosted tree model
                           across all bar-brand combinations and evaluates its
                           per-item Mean Absolute Error (MAE).

    - ProphetForecaster  : Trains one Facebook Prophet model per bar-brand
                           combination (only when sufficient history exists)
                           and evaluates per-item MAE.

The forecasting engine (src/forecasting.py) consults both wrappers and
selects the model with the lower MAE for each item at inference time.
"""

from src.models.xgboost_model import XGBoostForecaster
from src.models.prophet_model import ProphetForecaster

__all__ = ["XGBoostForecaster", "ProphetForecaster"]
