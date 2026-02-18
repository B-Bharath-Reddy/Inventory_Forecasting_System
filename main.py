"""
main.py
=======
Entry point for the Bar Inventory Forecasting System.

This script orchestrates the complete end-to-end pipeline:

    1. Load configuration from conf/config.yaml
    2. Load, validate, and aggregate the raw consumption dataset
    3. Run Exploratory Data Analysis (EDA) and save visualisation
    4. Engineer time-series features for ML model training
    5. Train the global XGBoost model
    6. Train per-item Prophet models
    7. Generate the inventory recommendation report
    8. Save the report to CSV and Excel

Usage
-----
Run from the project root directory:

    python main.py

The script reads all parameters from conf/config.yaml -- no command-line
arguments are required. To change any business parameter, model setting, or
file path, edit conf/config.yaml and re-run.

Output files
------------
- FINAL_INVENTORY_REPORT.csv  : Full recommendation report (CSV)
- final_report.xlsx           : Full recommendation report (Excel)
- consumption_analysis.png    : 4-panel EDA visualisation

Pipeline architecture
---------------------

    conf/config.yaml
         |
         v
    DataLoader (src/data_loader.py)
         |  load() -> validate() -> aggregate_daily()
         v
    EDA (src/eda.py)
         |  run_eda()
         v
    FeatureEngineering (src/feature_engineering.py)
         |  create_features()
         v
    XGBoostForecaster (src/models/xgboost_model.py)
         |  train()
         v
    ProphetForecaster (src/models/prophet_model.py)
         |  train_all()
         v
    compute_inventory_report (src/inventory.py)
         |  -> get_ddl_forecast() per item (src/forecasting.py)
         v
    CSV + Excel output

Dependencies
------------
- PyYAML   : YAML configuration parsing
- pandas   : DataFrame operations and Excel/CSV export
- warnings : Suppress verbose library warnings during training
"""

import warnings
import yaml
import pandas as pd

# Suppress verbose warnings from Prophet (Stan backend) and XGBoost
warnings.filterwarnings("ignore")

# ---- Pipeline stage imports ----
from src.data_loader import DataLoader
from src.feature_engineering import create_features
from src.eda import run_eda
from src.models.xgboost_model import XGBoostForecaster
from src.models.prophet_model import ProphetForecaster
from src.inventory import compute_inventory_report


def load_config(config_path: str = "conf/config.yaml") -> dict:
    """
    Load and parse the YAML configuration file.

    Parameters
    ----------
    config_path : str, optional
        Path to the YAML configuration file, relative to the project root.
        Defaults to conf/config.yaml.

    Returns
    -------
    dict
        Parsed configuration dictionary. Top-level keys are:
        business, fallback, model, and paths.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist at config_path.
    yaml.YAMLError
        If the YAML file is malformed.

    Example
    -------
    >>> cfg = load_config()
    >>> print(cfg["business"]["lead_time_days"])
    3
    """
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


def main() -> None:
    """
    Execute the full Bar Inventory Forecasting pipeline end-to-end.

    This function is the single entry point for the system. It calls each
    pipeline stage in sequence, passing data and configuration between stages.
    Progress messages are printed to stdout at each stage so the operator
    can monitor execution.

    Pipeline stages
    ---------------
    1. Config   : Load conf/config.yaml
    2. Data     : Load Excel -> validate -> extract current stock -> aggregate daily
    3. EDA      : Compute summary stats and save 4-panel chart
    4. Features : Add calendar, lag, and rolling-mean features
    5. XGBoost  : Train global model and compute per-item MAE
    6. Prophet  : Train per-item models and compute per-item MAE
    7. Report   : Compute DDLT forecast, safety stock, EOQ, par level, order qty
    8. Export   : Save report to CSV and Excel

    Returns
    -------
    None

    Side effects
    ------------
    - Writes FINAL_INVENTORY_REPORT.csv to the project root.
    - Writes final_report.xlsx to the project root.
    - Writes consumption_analysis.png to the project root.
    - Prints progress messages to stdout throughout execution.
    """
    # ==========================================================================
    # STAGE 1: Load Configuration
    # ==========================================================================
    cfg = load_config()

    # ==========================================================================
    # STAGE 2: Data Loading, Validation, and Aggregation
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 2: Data Loading & Validation")
    print("=" * 60)

    loader = DataLoader(cfg)
    loader.load()       # Read Excel, standardise column names
    loader.validate()   # Check accounting identity, extract current stock

    # daily is the daily-grain DataFrame used by all downstream stages
    daily = loader.aggregate_daily()

    # current_stock holds the most recent closing balance per bar-brand
    current_stock = loader.current_stock

    # ==========================================================================
    # STAGE 3: Exploratory Data Analysis
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 3: Exploratory Data Analysis")
    print("=" * 60)

    # run_eda operates on the cleaned transaction-level DataFrame (loader.df),
    # not the daily-aggregated one, to preserve intra-day granularity for EDA.
    run_eda(loader.df, cfg)

    # ==========================================================================
    # STAGE 4: Feature Engineering
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 4: Feature Engineering")
    print("=" * 60)

    # daily_feat adds calendar, lag, and rolling-mean features to daily
    daily_feat = create_features(daily, cfg)

    # ==========================================================================
    # STAGE 5: XGBoost Model Training
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 5: XGBoost Model Training")
    print("=" * 60)

    xgb_forecaster = XGBoostForecaster(cfg)
    xgb_forecaster.train(daily_feat)

    # ==========================================================================
    # STAGE 6: Prophet Model Training (per item)
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 6: Prophet Model Training (per item)")
    print("=" * 60)

    prophet_forecaster = ProphetForecaster(cfg)
    prophet_forecaster.train_all(daily)

    # ==========================================================================
    # STAGE 7: Inventory Recommendation Report
    # ==========================================================================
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

    # ==========================================================================
    # STAGE 8: Export Results
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] STAGE 8: Exporting Results")
    print("=" * 60)

    # Save to CSV
    csv_path = cfg["paths"]["output_csv"]
    report.to_csv(csv_path, index=False)
    print(f"[Main] CSV report saved to: {csv_path}")

    # Save to Excel
    excel_path = cfg["paths"]["output_excel"]
    report.to_excel(excel_path, sheet_name="Inventory_Report", index=False)
    print(f"[Main] Excel report saved to: {excel_path}")

    # ==========================================================================
    # STAGE 9: Print Top 10 Urgent Orders to Console
    # ==========================================================================
    print("\n" + "=" * 60)
    print("[Main] TOP 10 URGENT ORDERS")
    print("=" * 60)

    top10_cols = [
        "bar", "brand", "model_used", "current_stock_ml",
        "ddlt_forecast_ml", "order_quantity_bottles", "recommendation",
    ]
    print(report.head(10)[top10_cols].to_string(index=False))

    print("\n[Main] Pipeline complete.")


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
