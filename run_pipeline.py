"""
run_pipeline.py
===============
Modified pipeline runner that gracefully handles Prophet/CmdStan
unavailability on Windows (when mingw32-make is not installed).

When Prophet cannot be initialised (CmdStan not compiled), all Prophet
MAEs are set to np.inf so the forecasting engine automatically falls
back to XGBoost or the mean-based Fallback for every item.

All other pipeline stages (Data Loading, EDA, Feature Engineering,
XGBoost, Inventory Report, Export) run exactly as in main.py.

Usage
-----
    python run_pipeline.py
"""

import warnings
import yaml
import pandas as pd
import numpy as np
import sys
import io
from contextlib import redirect_stdout, redirect_stderr

warnings.filterwarnings("ignore")

from src.data_loader import DataLoader
from src.feature_engineering import create_features
from src.eda import run_eda
from src.models.xgboost_model import XGBoostForecaster
from src.inventory import compute_inventory_report


# ---------------------------------------------------------------------------
# Minimal ProphetForecaster stub used when Prophet/CmdStan is unavailable
# ---------------------------------------------------------------------------
class ProphetForecasterStub:
    """
    Drop-in replacement for ProphetForecaster when CmdStan is not available.
    All items get mae_per_item = np.inf so XGBoost / Fallback is always chosen.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.models = {}
        self.mae_per_item = {}

    def train_all(self, daily):
        print("[Prophet] CmdStan not available — skipping Prophet training.")
        print("[Prophet] All items will use XGBoost or Fallback instead.")
        for key in daily["item_key"].unique():
            self.mae_per_item[key] = np.inf
        return self


def load_config(config_path="conf/config.yaml"):
    print(f"[Main] Loading configuration from: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    print(
        f"[Main] Config loaded. "
        f"Lead time: {cfg['business']['lead_time_days']} days | "
        f"Service level: {cfg['business']['service_level'] * 100:.0f}% | "
        f"Min model history: {cfg['model']['min_model_history']} days"
    )
    return cfg


def try_import_prophet():
    """Try to import and verify Prophet works with CmdStan."""
    try:
        from prophet import Prophet
        # Quick smoke-test: instantiate (does not require CmdStan)
        _ = Prophet()
        return True
    except Exception as e:
        print(f"[Prophet] Import/init failed: {e}")
        return False


def main():
    # ======================================================================
    # STAGE 1: Configuration
    # ======================================================================
    cfg = load_config()

    # ======================================================================
    # STAGE 2: Data Loading & Validation
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 2: Data Loading & Validation")
    print("=" * 60)

    loader = DataLoader(cfg)
    loader.load()
    loader.validate()
    daily = loader.aggregate_daily()
    current_stock = loader.current_stock

    # ======================================================================
    # STAGE 3: EDA
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 3: Exploratory Data Analysis")
    print("=" * 60)
    run_eda(loader.df, cfg)

    # ======================================================================
    # STAGE 4: Feature Engineering
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 4: Feature Engineering")
    print("=" * 60)
    daily_feat = create_features(daily, cfg)

    # ======================================================================
    # STAGE 5: XGBoost
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 5: XGBoost Model Training")
    print("=" * 60)
    xgb_forecaster = XGBoostForecaster(cfg)
    xgb_forecaster.train(daily_feat)

    # ======================================================================
    # STAGE 6: Prophet (with graceful fallback)
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 6: Prophet Model Training (per item)")
    print("=" * 60)

    prophet_available = try_import_prophet()

    if prophet_available:
        try:
            from src.models.prophet_model import ProphetForecaster
            prophet_forecaster = ProphetForecaster(cfg)
            prophet_forecaster.train_all(daily)
        except Exception as e:
            print(f"[Prophet] Training failed: {e}")
            print("[Prophet] Falling back to stub (XGBoost/Fallback will be used).")
            prophet_forecaster = ProphetForecasterStub(cfg)
            prophet_forecaster.train_all(daily)
    else:
        prophet_forecaster = ProphetForecasterStub(cfg)
        prophet_forecaster.train_all(daily)

    # ======================================================================
    # STAGE 7: Inventory Report
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 7: Generating Inventory Recommendations")
    print("=" * 60)
    report = compute_inventory_report(
        daily=daily,
        daily_feat=daily_feat,
        current_stock=current_stock,
        xgb_forecaster=xgb_forecaster,
        prophet_forecaster=prophet_forecaster,
        cfg=cfg,
    )

    # ======================================================================
    # STAGE 8: Export
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 8: Exporting Results")
    print("=" * 60)

    csv_path = cfg["paths"]["output_csv"]
    report.to_csv(csv_path, index=False)
    print(f"[Main] CSV report saved to: {csv_path}")

    excel_path = cfg["paths"]["output_excel"]
    report.to_excel(excel_path, sheet_name="Inventory_Report", index=False)
    print(f"[Main] Excel report saved to: {excel_path}")

    # ======================================================================
    # STAGE 9: Print Summary
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] TOP 10 URGENT ORDERS")
    print("=" * 60)

    top10_cols = [
        "bar", "brand", "model_used", "current_stock_ml",
        "ddlt_forecast_ml", "order_quantity_bottles", "recommendation",
    ]
    print(report.head(10)[top10_cols].to_string(index=False))

    # ======================================================================
    # STAGE 10: Print full model performance summary
    # ======================================================================
    print("\n" + "=" * 60)
    print("[Main] MODEL USAGE SUMMARY")
    print("=" * 60)
    model_counts = report["model_used"].value_counts()
    for model_name, count in model_counts.items():
        print(f"  {model_name}: {count} items")

    print("\n" + "=" * 60)
    print("[Main] RECOMMENDATION SUMMARY")
    print("=" * 60)
    rec_counts = report["recommendation"].value_counts()
    for rec, count in rec_counts.items():
        print(f"  {rec}: {count} items")

    print("\n" + "=" * 60)
    print("[Main] XGBoost MAE SUMMARY (per item)")
    print("=" * 60)
    xgb_maes = {k: v for k, v in xgb_forecaster.mae_per_item.items() if v != np.inf}
    if xgb_maes:
        mae_series = pd.Series(xgb_maes)
        print(f"  Items evaluated : {len(mae_series)}")
        print(f"  Mean MAE        : {mae_series.mean():.2f} ml")
        print(f"  Median MAE      : {mae_series.median():.2f} ml")
        print(f"  Min MAE         : {mae_series.min():.2f} ml  ({mae_series.idxmin()})")
        print(f"  Max MAE         : {mae_series.max():.2f} ml  ({mae_series.idxmax()})")

    print("\n" + "=" * 60)
    print("[Main] FULL INVENTORY REPORT STATISTICS")
    print("=" * 60)
    print(f"  Total bar-brand combinations : {len(report)}")
    print(f"  Items needing ORDER NOW      : {(report['recommendation'] == 'ORDER NOW').sum()}")
    print(f"  Items OVERSTOCK / TRANSFER   : {(report['recommendation'] == 'OVERSTOCK / TRANSFER').sum()}")
    print(f"  Items to MAINTAIN            : {(report['recommendation'] == 'MAINTAIN').sum()}")
    print(f"  Total bottles to order       : {report['order_quantity_bottles'].sum():.0f}")
    print(f"  Avg DDLT forecast (ml)       : {report['ddlt_forecast_ml'].mean():.1f}")
    print(f"  Avg safety stock (ml)        : {report['safety_stock_ml'].mean():.1f}")
    print(f"  Avg EOQ (ml)                 : {report['eoq_ml'].mean():.1f}")

    print("\n[Main] Pipeline complete.")
    return report


if __name__ == "__main__":
    report = main()
