"""
src/inventory.py
================
Inventory recommendation engine for the Bar Inventory Forecasting pipeline.

This module is the final computation stage of the pipeline. It takes
the DDLT forecasts produced by src/forecasting.py and combines them with
historical demand statistics to compute:

1. Safety Stock (SS) -- buffer stock to absorb demand variability during
   the lead-time period, calculated using the service-level Z-score.

2. Economic Order Quantity (EOQ) -- the mathematically optimal order size
   that minimises the combined cost of ordering and holding inventory.

3. Par Level -- the minimum stock level a bar should maintain at all times:
       Par Level = DDLT Forecast + Safety Stock

4. Order Quantity -- how many bottles to order right now:
       Order Quantity = max(0, Par Level - Current Stock)

5. Recommendation -- a human-readable action label:
       - ORDER NOW           : Current stock is below par level
       - OVERSTOCK / TRANSFER: Current stock exceeds par level by more than threshold
       - MAINTAIN            : Stock is within the acceptable range

Formulas
--------
Safety Stock (ML model items):
    SS = Z_service * std_dev_demand * sqrt(lead_time_days)

Safety Stock (Fallback items -- conservative):
    SS = Z_fallback * std_dev_demand * sqrt(safety_buffer_days)

EOQ (Economic Order Quantity):
    EOQ = sqrt(2 * D_annual * S / H)
    where:
        D_annual = (DDLT / lead_time_days) * 365   [annualised demand in ml]
        S        = order_cost                       [fixed cost per order]
        H        = holding_cost_per_ml              [annual holding cost per ml]
        holding_cost_per_ml = holding_cost_annual_rate * value_per_liter / 365 / 1000

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> Models -> Forecasting -> Inventory

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    business.lead_time_days          : Lead-time window in days
    business.service_z               : Z-score for main safety stock
    business.order_cost              : Fixed cost per order placement
    business.holding_cost_annual_rate: Annual holding cost rate (fraction)
    business.value_per_liter         : Monetary value per litre of beverage
    business.overstock_threshold_ml  : Excess stock threshold for TRANSFER flag
    fallback.service_z               : Z-score for fallback safety stock
    fallback.safety_buffer_days      : Buffer days for fallback safety stock

Dependencies
------------
- pandas : DataFrame operations
- numpy  : sqrt, ceil, and mathematical utilities
"""

import numpy as np
import pandas as pd

from src.forecasting import get_ddl_forecast
from src.models.xgboost_model import XGBoostForecaster
from src.models.prophet_model import ProphetForecaster


def compute_inventory_report(
    daily: pd.DataFrame,
    daily_feat: pd.DataFrame,
    current_stock: pd.DataFrame,
    xgb_forecaster: XGBoostForecaster,
    prophet_forecaster: ProphetForecaster,
    cfg: dict,
) -> pd.DataFrame:
    """
    Generate the full inventory recommendation report for all bar-brand items.

    Iterates over every unique item_key in daily, computes the DDLT
    forecast, safety stock, EOQ, par level, order quantity, and recommendation,
    and assembles the results into a single DataFrame sorted by urgency
    (highest order quantity first).

    Parameters
    ----------
    daily : pd.DataFrame
        Daily aggregated consumption DataFrame (output of
        DataLoader.aggregate_daily()). Used for historical statistics
        and as input to the forecasting engine.
    daily_feat : pd.DataFrame
        Feature-engineered daily DataFrame (output of create_features()).
        Passed through to the XGBoost iterative forecasting loop.
    current_stock : pd.DataFrame
        Most-recent closing balance per bar-brand pair (output of
        DataLoader.validate()). Must contain columns:
        bar, brand, current_stock_ml.
    xgb_forecaster : XGBoostForecaster
        Trained XGBoost forecaster instance.
    prophet_forecaster : ProphetForecaster
        Trained Prophet forecaster instance.
    cfg : dict
        Full configuration dictionary parsed from conf/config.yaml.

    Returns
    -------
    pd.DataFrame
        Inventory recommendation report with one row per bar-brand item and
        the following columns:

        bar                       : Bar name
        brand                     : Brand name
        model_used                : Forecasting model selected (Prophet/XGBoost/Fallback)
        current_stock_ml          : Current stock on hand (ml)
        ddlt_forecast_ml          : Forecasted demand over lead-time window (ml)
        safety_stock_ml           : Computed safety stock buffer (ml)
        recommended_par_level_ml  : Par level = DDLT + Safety Stock (ml)
        eoq_ml                    : Economic Order Quantity (ml)
        order_quantity_bottles    : Number of 750 ml bottles to order (integer)
        recommendation            : Action label: ORDER NOW / OVERSTOCK / MAINTAIN

    Notes
    -----
    - Order quantity is converted from ml to 750 ml bottles using ceiling
      division (np.ceil) to ensure we never under-order.
    - Negative order quantities are clipped to zero -- a bar should never
      return stock through this system.
    - The OVERSTOCK / TRANSFER recommendation is triggered when current
      stock exceeds the par level by more than overstock_threshold_ml.

    Example
    -------
    >>> report = compute_inventory_report(
    ...     daily, daily_feat, current_stock,
    ...     xgb_forecaster, prophet_forecaster, cfg
    ... )
    >>> report.head(10)
    """
    # Read business parameters from config
    lead_time_days = cfg["business"]["lead_time_days"]
    service_z = cfg["business"]["service_z"]
    order_cost = cfg["business"]["order_cost"]
    holding_cost_annual_rate = cfg["business"]["holding_cost_annual_rate"]
    value_per_liter = cfg["business"]["value_per_liter"]
    overstock_threshold_ml = cfg["business"]["overstock_threshold_ml"]

    fallback_service_z = cfg["fallback"]["service_z"]
    fallback_buffer_days = cfg["fallback"]["safety_buffer_days"]

    # Derive the per-ml annual holding cost.
    # Convert: annual_rate * value_per_litre -> per-litre annual cost
    #          / 365 -> per-litre daily cost
    #          / 1000 -> per-ml daily cost
    holding_cost_per_ml = holding_cost_annual_rate * value_per_liter / 365 / 1000

    # Pre-compute historical statistics per item.
    # These are used for safety stock and EOQ calculations.
    historical_stats = (
        daily.groupby("item_key")["y"]
        .agg(
            mean_daily_demand="mean",
            std_dev_historical="std",
            days_with_sales="count",
        )
        .reset_index()
    )

    results = []

    print(f"[Inventory] Computing recommendations for {daily['item_key'].nunique()} items...")

    for key in daily["item_key"].unique():
        # Split the composite key back into bar and brand names
        bar, brand = key.split("_", 1)

        # Retrieve pre-computed historical statistics for this item
        stats_row = historical_stats[historical_stats["item_key"] == key].iloc[0]
        std_dev = stats_row["std_dev_historical"]

        # Step 1: DDLT Forecast
        # Get the total forecasted consumption over the lead-time window
        # and the name of the model that was selected.
        ddlt_ml, model_used = get_ddl_forecast(
            key=key,
            daily=daily,
            daily_feat=daily_feat,
            xgb_forecaster=xgb_forecaster,
            prophet_forecaster=prophet_forecaster,
            cfg=cfg,
        )

        # Step 2: Safety Stock
        # For ML-forecasted items: use the full service-level Z and lead-time.
        # For fallback items: use a reduced Z and a shorter buffer to avoid
        # overstocking items with sparse data.
        if model_used == "Fallback":
            # Conservative safety stock for low-data items
            safety_stock = (
                fallback_service_z
                * std_dev
                * np.sqrt(fallback_buffer_days)
            )
        else:
            # Standard safety stock formula: SS = Z * std_dev * sqrt(lead_time)
            safety_stock = service_z * std_dev * np.sqrt(lead_time_days)

        # Clip safety stock to zero -- std_dev can be NaN for single-record items
        safety_stock = max(0.0, safety_stock) if not np.isnan(safety_stock) else 0.0

        # Step 3: Economic Order Quantity (EOQ)
        # Annualise the DDLT forecast to get annual demand in ml.
        annual_demand_ml = (ddlt_ml / lead_time_days) * 365

        if annual_demand_ml > 0:
            # EOQ formula: sqrt(2DS/H)
            # D = annual demand (ml), S = order cost, H = holding cost per ml
            eoq_ml = np.sqrt(
                2 * annual_demand_ml * order_cost / holding_cost_per_ml
            )
        else:
            # Zero demand -- no order needed
            eoq_ml = 0.0

        # Step 4: Par Level
        # Par level is the minimum stock a bar should hold at all times.
        # It covers the forecasted demand during lead time plus a safety buffer.
        par_ml = ddlt_ml + safety_stock

        # Step 5: Current Stock Lookup
        # Find the most recent closing balance for this bar-brand pair.
        stock_row = current_stock[
            (current_stock["bar"] == bar) & (current_stock["brand"] == brand)
        ]
        current_ml = float(stock_row["current_stock_ml"].iloc[0]) if len(stock_row) > 0 else 0.0

        # Step 6: Order Quantity
        # How many ml need to be ordered to bring stock up to par level.
        order_ml = max(0.0, par_ml - current_ml)

        # Convert ml to 750 ml bottles (standard bottle size), rounding up
        # to ensure we never under-order.
        order_bottles = int(np.ceil(order_ml / 750))

        # Step 7: Recommendation Label
        if order_bottles > 0:
            # Stock is below par level -- immediate replenishment needed
            recommendation = "ORDER NOW"
        elif (current_ml - par_ml) > overstock_threshold_ml:
            # Stock significantly exceeds par level -- consider transferring
            # excess to another bar or reducing next order
            recommendation = "OVERSTOCK / TRANSFER"
        else:
            # Stock is within the acceptable range -- no action required
            recommendation = "MAINTAIN"

        results.append(
            {
                "bar": bar,
                "brand": brand,
                "model_used": model_used,
                "current_stock_ml": round(current_ml, 1),
                "ddlt_forecast_ml": round(ddlt_ml, 1),
                "safety_stock_ml": round(safety_stock, 1),
                "recommended_par_level_ml": round(par_ml, 1),
                "eoq_ml": round(eoq_ml, 1),
                "order_quantity_bottles": order_bottles,
                "recommendation": recommendation,
            }
        )

    # Assemble into a DataFrame and sort by urgency (most bottles needed first)
    report = pd.DataFrame(results)
    report = report.sort_values("order_quantity_bottles", ascending=False).reset_index(drop=True)

    # Summary statistics for quick review
    order_now_count = (report["recommendation"] == "ORDER NOW").sum()
    overstock_count = (report["recommendation"] == "OVERSTOCK / TRANSFER").sum()
    maintain_count = (report["recommendation"] == "MAINTAIN").sum()

    print(
        f"[Inventory] Report complete: "
        f"ORDER NOW={order_now_count} | "
        f"OVERSTOCK/TRANSFER={overstock_count} | "
        f"MAINTAIN={maintain_count}"
    )

    return report
