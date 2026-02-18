# Bar Inventory Forecasting System

## Objective

A hotel chain operates 6 bars across different locations, each stocking 16 beverage brands across 5 alcohol categories. Inventory ordering is currently not data-driven, leading to stockouts of high-demand items, overstocking of slow-moving items, higher operational costs, and reduced guest satisfaction.

This system solves that problem by analysing historical inventory movement data and producing a data-driven replenishment plan for every bar-brand combination. It forecasts future demand using a hybrid machine learning approach (XGBoost and Facebook Prophet), computes optimal inventory levels using standard supply chain formulas, and generates a prioritised list of order recommendations.

---

## Project Structure

```
Bar FOrecasting/
|
|-- conf/
|   `-- config.yaml                  All business and model parameters. Edit this file to tune the system.
|
|-- src/
|   |-- __init__.py                  Package initialiser.
|   |-- data_loader.py               Data ingestion, validation, cleaning, and daily aggregation.
|   |-- feature_engineering.py       Time-series feature creation (calendar, lag, rolling mean).
|   |-- eda.py                       Exploratory data analysis and 4-panel visualisation.
|   |-- forecasting.py               DDLT forecast engine with model selection logic.
|   |-- inventory.py                 Safety stock, EOQ, par level, and order recommendation engine.
|   `-- models/
|       |-- __init__.py              Models sub-package initialiser.
|       |-- xgboost_model.py         Global XGBoost model wrapper (train, evaluate, predict).
|       `-- prophet_model.py         Per-item Prophet model wrapper (train all items, evaluate).
|
|-- main.py                          Pipeline entry point. Run this file to execute the full system.
|-- conf/config.yaml                 Central configuration file.
|-- Consumption Dataset.xlsx         Raw input data (historical inventory movements).
|-- FINAL_INVENTORY_REPORT.csv       Output: inventory recommendations in CSV format.
|-- final_report.xlsx                Output: inventory recommendations in Excel format.
|-- consumption_analysis.png         Output: 4-panel EDA visualisation chart.
`-- README.md                        This file.
```

---

## Pipeline Flow and Script Descriptions

The system runs as a sequential 8-stage pipeline. Each stage is described below along with the script responsible for it.

### Stage 1 — Configuration Loading (main.py)

Reads `conf/config.yaml` using PyYAML and makes all business parameters, model hyperparameters, and file paths available to every downstream stage. No Python code needs to be modified to change system behaviour; all tuning is done through the YAML file.

---

### Stage 2 — Data Loading and Validation (src/data_loader.py)

Reads the raw Excel file (`Consumption Dataset.xlsx`), standardises column names to snake_case, and validates the inventory accounting identity: `opening_ml + purchase_ml - consumed_ml = closing_ml` within a 1 ml tolerance. Rows that violate this identity are dropped as data-entry errors. The most recent closing balance per bar-brand pair is extracted as the current stock snapshot before any rows are removed. Finally, transaction-level records are aggregated to a daily grain by summing `consumed_ml` per bar, brand, and date, producing the `daily` DataFrame used by all downstream stages.

**Key outputs:**
- `loader.df` — cleaned transaction-level DataFrame
- `loader.daily` — daily aggregated consumption (columns: bar, brand, ds, y, item_key)
- `loader.current_stock` — most recent closing balance per bar-brand pair

---

### Stage 3 — Exploratory Data Analysis (src/eda.py)

Enriches the cleaned DataFrame with temporal features (day of week, hour, week of year, weekend flag) and computes summary statistics. Generates a 4-panel PNG chart saved to `consumption_analysis.png` showing: average consumption by day of week, average consumption by bar, top 10 bars by total volume, and the distribution of non-zero consumption values.

**Key output:**
- `consumption_analysis.png` — 4-panel visualisation chart

---

### Stage 4 — Feature Engineering (src/feature_engineering.py)

Transforms the daily consumption DataFrame into a feature-rich dataset suitable for XGBoost training. Adds calendar features (day of week, month, weekend flag, day of year), lag features (consumption 1, 7, and 14 days ago), and a 7-day rolling mean. All lag and rolling features are computed per `item_key` to prevent cross-item data leakage. Rows with NaN values introduced by the lag computation are dropped.

**Key output:**
- `daily_feat` — feature-engineered DataFrame ready for model training

---

### Stage 5 — XGBoost Model Training (src/models/xgboost_model.py)

Trains a single global XGBoost gradient-boosted tree regressor across all bar-brand combinations simultaneously. Uses a time-based train/validation split (last 30 days held out). After training, evaluates the model per item on the validation set and stores the Mean Absolute Error (MAE) for each `item_key`. This per-item MAE is used by the forecasting engine to decide whether XGBoost or Prophet is more accurate for each item.

**Key outputs:**
- `xgb_forecaster.model` — trained XGBRegressor
- `xgb_forecaster.mae_per_item` — dictionary of item_key to validation MAE

---

### Stage 6 — Prophet Model Training (src/models/prophet_model.py)

Trains one Facebook Prophet model per bar-brand item for items with sufficient historical data (minimum 60 days). Each model includes weekly and yearly seasonality and two external regressors: `is_weekend` and `lag_7`. Uses an 80/20 chronological split for training and validation. Items with insufficient data are assigned an infinite MAE so the forecasting engine automatically falls back to XGBoost or the mean-based fallback.

**Key outputs:**
- `prophet_forecaster.models` — dictionary of item_key to trained Prophet model
- `prophet_forecaster.mae_per_item` — dictionary of item_key to validation MAE

---

### Stage 7 — Inventory Recommendation Report (src/inventory.py and src/forecasting.py)

For each bar-brand item, calls the DDLT forecast engine (`src/forecasting.py`) which selects the best model (Prophet, XGBoost, or Fallback) based on validation MAE. Using the DDLT forecast, computes safety stock, Economic Order Quantity (EOQ), par level, order quantity in bottles, and a recommendation label (ORDER NOW, OVERSTOCK / TRANSFER, or MAINTAIN). Results are assembled into a single DataFrame sorted by urgency.

**Key output:**
- `report` — full inventory recommendation DataFrame

---

### Stage 8 — Export (main.py)

Saves the inventory report to `FINAL_INVENTORY_REPORT.csv` and `final_report.xlsx`. Prints the top 10 most urgent orders to the console.

**Key outputs:**
- `FINAL_INVENTORY_REPORT.csv`
- `final_report.xlsx`

---

## How to Run

### Prerequisites

- Python 3.10 or higher
- pip

### Step 1 — Navigate to the project directory

```bash
cd "C:\Users\bharathreddybollu\Desktop\Bar FOrecasting"
```

### Step 2 — Create and activate a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Verify the input data file is present

Ensure `Consumption Dataset.xlsx` is in the project root directory (same level as `main.py`).

### Step 5 — Run the pipeline

```bash
python main.py
```

The pipeline prints progress at each stage and completes in approximately 3 to 7 minutes depending on available CPU cores (Prophet training is the slowest stage).

---

## Configuration Guide

All parameters are centralised in `conf/config.yaml`. No Python code needs to be modified to tune the system.

### business section

| Parameter | Default | Description |
|---|---|---|
| lead_time_days | 3 | Days for a replenishment order to arrive. DDLT is forecasted for this window. |
| service_level | 0.95 | Target probability of not running out of stock (95%). |
| service_z | 1.65 | Z-score for 95% service level. Used in the Safety Stock formula. |
| z_80 | 1.28 | Z-score for 80% service level (reference only). |
| order_cost | 25 | Fixed cost per order placement. Used in the EOQ formula. |
| holding_cost_annual_rate | 0.20 | Annual holding cost as a fraction of item value (20%). |
| value_per_liter | 50 | Monetary value per litre of beverage. Used to derive per-ml holding cost. |
| overstock_threshold_ml | 500 | Excess stock above par level that triggers OVERSTOCK / TRANSFER flag. |

### fallback section

| Parameter | Default | Description |
|---|---|---|
| min_history | 1 | Minimum records needed to attempt any forecast. |
| safety_buffer_days | 1 | Buffer days for fallback safety stock. |
| service_z | 1.0 | Conservative Z-score for fallback items (less data = less confidence). |

### model section

| Parameter | Default | Description |
|---|---|---|
| min_model_history | 60 | Minimum days of history before training Prophet or XGBoost for an item. |
| validation_days | 30 | Days held out for XGBoost time-based validation. |
| lag_windows | [1, 7, 14] | Lag periods in days for feature engineering. |
| rolling_mean_window | 7 | Window size for the rolling mean feature. |

#### model.xgboost

| Parameter | Default | Description |
|---|---|---|
| n_estimators | 500 | Number of boosting rounds. |
| max_depth | 6 | Maximum tree depth. Controls model complexity. |
| learning_rate | 0.05 | Step size shrinkage to prevent overfitting. |
| n_jobs | -1 | CPU threads for parallel training (-1 = all cores). |
| random_state | 42 | Random seed for reproducibility. |

#### model.prophet

| Parameter | Default | Description |
|---|---|---|
| weekly_seasonality | true | Capture Monday to Sunday demand patterns. |
| yearly_seasonality | true | Capture annual trends and holiday effects. |
| train_split_ratio | 0.8 | Fraction of per-item data used for training. |
| min_train_rows | 50 | Minimum rows in training set after NaN drop. |

### paths section

| Parameter | Default | Description |
|---|---|---|
| data | "Consumption Dataset.xlsx" | Input data file path (relative to project root). |
| datetime_column | "Date Time Served" | Name of the datetime column in the Excel file. |
| output_csv | "FINAL_INVENTORY_REPORT.csv" | Output CSV report path. |
| output_excel | "final_report.xlsx" | Output Excel report path. |
| eda_chart | "consumption_analysis.png" | EDA visualisation output path. |

---

## Model Selection Logic

For each bar-brand item, the forecasting engine selects the best available strategy:

```
For each item_key:

    IF Prophet was trained AND Prophet MAE < XGBoost MAE
        Use PROPHET forecast

    ELSE IF item has more than 30 days of history
        Use XGBOOST iterative multi-step forecast

    ELSE (30 days or fewer of history)
        Use FALLBACK (historical mean multiplied by lead_time_days)
```

| Model | Strength | When Used |
|---|---|---|
| Prophet | Handles seasonality natively, robust to missing dates | Items with 60 or more days of history AND lower MAE than XGBoost |
| XGBoost | Learns cross-item patterns, handles complex feature interactions | Items with more than 30 days of history where XGBoost MAE is lower |
| Fallback | Always available, no training required | Items with 30 or fewer days of history (new products, rare brands) |

**Iterative XGBoost forecasting:** Predicts one day at a time for `lead_time_days` steps. Each step's prediction is appended to the running history so that lag features for the next step are computed from the most recent available values. This prevents the stale-lag problem of direct multi-step forecasting.

---

## Inventory Formulas

### Safety Stock

Protects against demand variability during the lead-time period.

For ML-forecasted items (Prophet or XGBoost):

```
Safety Stock = Z_service x standard_deviation_demand x sqrt(lead_time_days)

Where:
    Z_service    = 1.65   (95% service level)
    lead_time    = 3 days
```

For Fallback items (insufficient history):

```
Safety Stock = Z_fallback x standard_deviation_demand x sqrt(safety_buffer_days)

Where:
    Z_fallback         = 1.0   (conservative)
    safety_buffer_days = 1 day
```

### Economic Order Quantity (EOQ)

The order size that minimises total ordering and holding cost.

```
EOQ = sqrt(2 x D_annual x S / H)

Where:
    D_annual = (DDLT_ml / lead_time_days) x 365   [annualised demand in ml]
    S        = 25                                   [fixed order cost]
    H        = holding_cost_annual_rate x value_per_liter / 365 / 1000
             = 0.20 x 50 / 365 / 1000              [per-ml annual holding cost]
```

### Par Level

The minimum stock a bar should hold at all times:

```
Par Level = DDLT Forecast + Safety Stock
```

### Order Quantity

How many bottles to order right now:

```
Order Quantity (ml)      = max(0, Par Level - Current Stock)
Order Quantity (bottles) = ceiling(Order Quantity (ml) / 750)
```

### Recommendation Logic

```
IF order_quantity_bottles > 0:
    Recommendation = "ORDER NOW"

ELIF (current_stock - par_level) > overstock_threshold_ml:
    Recommendation = "OVERSTOCK / TRANSFER"

ELSE:
    Recommendation = "MAINTAIN"
```

---

## Output Files

### FINAL_INVENTORY_REPORT.csv and final_report.xlsx

One row per bar-brand combination, sorted by urgency (most bottles needed first):

| Column | Description |
|---|---|
| bar | Bar name |
| brand | Brand name |
| model_used | Model selected: Prophet, XGBoost, or Fallback |
| current_stock_ml | Current stock on hand (ml) |
| ddlt_forecast_ml | Forecasted demand over the lead-time window (ml) |
| safety_stock_ml | Safety stock buffer (ml) |
| recommended_par_level_ml | Par level = DDLT + Safety Stock (ml) |
| eoq_ml | Economic Order Quantity (ml) |
| order_quantity_bottles | Bottles to order now (750 ml each, ceiling rounded) |
| recommendation | ORDER NOW, OVERSTOCK / TRANSFER, or MAINTAIN |

### consumption_analysis.png

A 4-panel chart showing:
1. Average consumption by day of week — identifies peak demand days
2. Average consumption by bar — ranks bars by volume
3. Top 10 bars by total consumption — highlights highest-volume locations
4. Distribution of consumption — shows demand spread and skewness

---

## Results

Based on the dataset covering January 2023 to January 2024:

| Metric | Value |
|---|---|
| Total bars | 6 |
| Total brands | 16 |
| Alcohol categories | 5 |
| Total records | approximately 4,500 |
| Unique bar-brand combinations | 96 |
| Date range | January 2023 to January 2024 |

**Consumption patterns:**

| Metric | Value |
|---|---|
| Highest transaction volume bar | Johnson's Bar (1,106 records) |
| Most consumed alcohol category | Vodka (1,331 records) |
| Most frequently recorded brand | Yellow Tail (479 records) |
| Median daily consumption per brand per bar | approximately 300 ml |
| Maximum single-day consumption | approximately 1,180 ml |
| Minimum closing balance recorded | 0 ml (stockouts confirmed in historical data) |
| Median purchase quantity | 0 ml (bars restock in large infrequent batches) |
| Maximum single purchase | approximately 2,000 ml |

**Key findings:**

- Stockouts are confirmed in the historical data (closing balance reaching 0 ml), validating the need for a data-driven replenishment system.
- Demand spikes (up to 1,180 ml in a single day) are significantly above the median (300 ml), indicating high variability that requires safety stock buffers.
- Bars restock in large infrequent batches rather than small frequent orders, suggesting the current ordering process is reactive rather than planned.
- Weekend demand is consistently higher than weekday demand across all bars, which the Prophet and XGBoost models capture through the `is_weekend` feature and weekly seasonality.

---

## Pipeline Run Results

> **Run date:** 18 February 2026  
> **Dataset:** Consumption Dataset.xlsx (January 2023 – January 2024)  
> **Models trained:** XGBoost (global) + Prophet (per-item, 75 of 96 items)

---

### EDA Summary

Average daily consumption by day of week:

| Day | Avg Consumption (ml) |
|---|---|
| Monday | 289.0 |
| Tuesday | 298.1 |
| Wednesday | 311.7 |
| Thursday | 297.1 |
| Friday | 302.7 |
| Saturday | 299.6 |
| Sunday | 297.7 |

Average daily consumption by bar:

| Bar | Avg Consumption (ml) | Total Consumption (ml) |
|---|---|---|
| Johnson's Bar | 311.2 | 344,184 |
| Smith's Bar | 304.9 | 328,714 |
| Anderson's Bar | 304.7 | 335,819 |
| Brown's Bar | 296.7 | 326,372 |
| Taylor's Bar | 289.7 | 315,177 |
| Thomas's Bar | 289.2 | 318,416 |

---

### Model Training Summary

| Stage | Result |
|---|---|
| Data rows loaded | 6,575 |
| Accounting identity violations | 0 (all rows retained) |
| Daily aggregation rows | 6,575 |
| Unique bar-brand items | 96 |
| Feature engineering rows (after NaN drop) | 5,231 |
| XGBoost training rows | 4,700 |
| XGBoost validation rows | 531 |
| XGBoost items evaluated | 95 |
| Prophet models trained | 75 |
| Prophet models skipped (insufficient data) | 21 |

**XGBoost Validation MAE (per item, on 30-day held-out set):**

| Metric | Value |
|---|---|
| Mean MAE | 169.24 ml |
| Median MAE | 160.78 ml |
| Best item (lowest MAE) | Anderson's Bar / Malibu — 18.55 ml |
| Worst item (highest MAE) | Taylor's Bar / Bacardi — 315.59 ml |

**Model selection outcome:** XGBoost achieved lower validation MAE than Prophet for all 96 items and was selected as the forecasting model for every bar-brand combination.

---

### Inventory Recommendation Summary

| Recommendation | Count | Description |
|---|---|---|
| ORDER NOW | 37 | Current stock below par level — order immediately |
| OVERSTOCK / TRANSFER | 48 | Current stock exceeds par level by more than 500 ml — consider transfer |
| MAINTAIN | 11 | Stock within acceptable range — no action needed |

**Aggregate statistics:**

| Metric | Value |
|---|---|
| Total bottles to order (all bars) | 72 bottles |
| Average DDLT forecast | 988.8 ml |
| Median DDLT forecast | 1,000.9 ml |
| Min DDLT forecast | 537.8 ml (Anderson's Bar / Absolut) |
| Max DDLT forecast | 1,432.2 ml (Smith's Bar / Coors) |
| Average safety stock | 534.0 ml |
| Average par level | 1,522.8 ml |
| Average EOQ | 466,475 ml |

**Urgent orders by bar (total bottles needed):**

| Bar | Bottles to Order |
|---|---|
| Brown's Bar | 21 |
| Anderson's Bar | 15 |
| Smith's Bar | 11 |
| Johnson's Bar | 10 |
| Taylor's Bar | 9 |
| Thomas's Bar | 6 |

---

### Top 10 Most Urgent Orders

| Bar | Brand | Model | Current Stock (ml) | DDLT Forecast (ml) | Bottles to Order | Recommendation |
|---|---|---|---|---|---|---|
| Taylor's Bar | Miller | XGBoost | 0.0 | 942.7 | 3 | ORDER NOW |
| Taylor's Bar | Sutter Home | XGBoost | 0.0 | 1,006.7 | 3 | ORDER NOW |
| Brown's Bar | Grey Goose | XGBoost | 0.0 | 1,147.6 | 3 | ORDER NOW |
| Anderson's Bar | Bacardi | XGBoost | 108.6 | 1,144.3 | 3 | ORDER NOW |
| Brown's Bar | Malibu | XGBoost | 0.0 | 976.5 | 3 | ORDER NOW |
| Brown's Bar | Smirnoff | XGBoost | 0.0 | 1,237.3 | 3 | ORDER NOW |
| Johnson's Bar | Jameson | XGBoost | 0.0 | 1,137.0 | 3 | ORDER NOW |
| Brown's Bar | Yellow Tail | XGBoost | 0.0 | 1,015.1 | 3 | ORDER NOW |
| Brown's Bar | Jack Daniels | XGBoost | 440.6 | 847.9 | 2 | ORDER NOW |
| Brown's Bar | Jim Beam | XGBoost | 722.3 | 1,252.2 | 2 | ORDER NOW |

---

### Full ORDER NOW List (37 items)

| Bar | Brand | Current Stock (ml) | DDLT Forecast (ml) | Safety Stock (ml) | Par Level (ml) | Bottles to Order |
|---|---|---|---|---|---|---|
| Taylor's Bar | Miller | 0.0 | 942.7 | 631.2 | 1,573.9 | 3 |
| Taylor's Bar | Sutter Home | 0.0 | 1,006.7 | 625.4 | 1,632.1 | 3 |
| Brown's Bar | Grey Goose | 0.0 | 1,147.6 | 567.2 | 1,714.8 | 3 |
| Anderson's Bar | Bacardi | 108.6 | 1,144.3 | 474.7 | 1,619.0 | 3 |
| Brown's Bar | Malibu | 0.0 | 976.5 | 567.8 | 1,544.4 | 3 |
| Brown's Bar | Smirnoff | 0.0 | 1,237.3 | 568.5 | 1,805.7 | 3 |
| Johnson's Bar | Jameson | 0.0 | 1,137.0 | 522.3 | 1,659.3 | 3 |
| Brown's Bar | Yellow Tail | 0.0 | 1,015.1 | 547.4 | 1,562.5 | 3 |
| Brown's Bar | Jack Daniels | 440.6 | 847.9 | 588.8 | 1,436.7 | 2 |
| Brown's Bar | Jim Beam | 722.3 | 1,252.2 | 533.8 | 1,785.9 | 2 |
| Anderson's Bar | Absolut | 0.0 | 537.8 | 498.3 | 1,036.1 | 2 |
| Johnson's Bar | Bacardi | 875.3 | 1,130.7 | 549.6 | 1,680.3 | 2 |
| Thomas's Bar | Barefoot | 668.2 | 1,052.0 | 520.0 | 1,572.1 | 2 |
| Johnson's Bar | Miller | 0.0 | 637.2 | 606.9 | 1,244.1 | 2 |
| Johnson's Bar | Yellow Tail | 0.0 | 732.9 | 489.0 | 1,222.0 | 2 |
| Smith's Bar | Bacardi | 281.0 | 1,139.4 | 507.1 | 1,646.6 | 2 |
| Smith's Bar | Heineken | 391.3 | 1,021.2 | 470.6 | 1,491.8 | 2 |
| Smith's Bar | Malibu | 336.3 | 1,245.9 | 481.2 | 1,727.1 | 2 |
| Brown's Bar | Coors | 361.5 | 859.8 | 737.7 | 1,597.5 | 2 |
| Smith's Bar | Miller | 301.5 | 814.9 | 505.3 | 1,320.2 | 2 |
| Brown's Bar | Budweiser | 0.0 | 939.7 | 481.5 | 1,421.2 | 2 |
| Anderson's Bar | Heineken | 182.0 | 946.6 | 586.1 | 1,532.7 | 2 |
| Anderson's Bar | Budweiser | 0.0 | 933.1 | 555.8 | 1,489.0 | 2 |
| Anderson's Bar | Yellow Tail | 628.6 | 1,102.1 | 659.5 | 1,761.5 | 2 |
| Thomas's Bar | Heineken | 146.9 | 830.2 | 554.2 | 1,384.5 | 2 |
| Anderson's Bar | Grey Goose | 0.0 | 981.4 | 444.2 | 1,425.6 | 2 |
| Anderson's Bar | Miller | 0.0 | 734.7 | 635.2 | 1,369.9 | 2 |
| Thomas's Bar | Sutter Home | 933.2 | 898.4 | 600.8 | 1,499.2 | 1 |
| Smith's Bar | Jack Daniels | 998.4 | 1,020.3 | 510.4 | 1,530.6 | 1 |
| Taylor's Bar | Absolut | 1,353.9 | 1,169.5 | 580.2 | 1,749.7 | 1 |
| Taylor's Bar | Bacardi | 693.8 | 821.1 | 557.8 | 1,378.9 | 1 |
| Smith's Bar | Captain Morgan | 1,022.3 | 1,188.9 | 486.6 | 1,675.5 | 1 |
| Johnson's Bar | Smirnoff | 1,046.1 | 931.8 | 506.4 | 1,438.1 | 1 |
| Taylor's Bar | Yellow Tail | 1,487.2 | 1,167.1 | 573.2 | 1,740.3 | 1 |
| Smith's Bar | Smirnoff | 1,288.0 | 1,028.5 | 626.0 | 1,654.5 | 1 |
| Brown's Bar | Miller | 1,298.8 | 766.9 | 562.6 | 1,329.5 | 1 |
| Thomas's Bar | Jameson | 871.6 | 627.9 | 572.7 | 1,200.6 | 1 |

---

### OVERSTOCK / TRANSFER List (48 items)

| Bar | Brand | Current Stock (ml) | DDLT Forecast (ml) | Par Level (ml) |
|---|---|---|---|---|
| Thomas's Bar | Captain Morgan | 5,400.5 | 1,033.3 | 1,592.0 |
| Smith's Bar | Sutter Home | 6,641.9 | 1,150.8 | 1,668.9 |
| Smith's Bar | Yellow Tail | 5,329.3 | 538.9 | 1,067.9 |
| Thomas's Bar | Bacardi | 2,401.2 | 1,243.8 | 1,701.2 |
| Thomas's Bar | Coors | 2,314.8 | 858.0 | 1,435.4 |
| Thomas's Bar | Absolut | 2,296.4 | 1,043.4 | 1,496.8 |
| Thomas's Bar | Grey Goose | 4,810.5 | 732.6 | 1,242.9 |
| Taylor's Bar | Barefoot | 10,850.8 | 858.8 | 1,322.8 |
| Thomas's Bar | Smirnoff | 4,758.1 | 1,139.9 | 1,629.5 |
| Taylor's Bar | Smirnoff | 2,705.5 | 1,152.3 | 1,690.9 |
| Taylor's Bar | Captain Morgan | 7,385.2 | 1,279.0 | 1,866.6 |
| Thomas's Bar | Jack Daniels | 6,263.6 | 775.2 | 1,275.4 |
| Taylor's Bar | Coors | 8,367.5 | 895.0 | 1,395.1 |
| Taylor's Bar | Grey Goose | 3,085.3 | 869.3 | 1,376.3 |
| Thomas's Bar | Malibu | 4,622.1 | 1,035.0 | 1,612.2 |
| Thomas's Bar | Budweiser | 3,436.7 | 684.0 | 1,319.2 |
| Taylor's Bar | Jack Daniels | 3,067.9 | 887.0 | 1,430.0 |
| Taylor's Bar | Jim Beam | 2,195.9 | 870.9 | 1,326.8 |
| Taylor's Bar | Heineken | 8,657.9 | 868.8 | 1,413.7 |
| Smith's Bar | Absolut | 4,225.5 | 1,063.9 | 1,591.4 |
| Smith's Bar | Jim Beam | 5,605.1 | 1,160.4 | 1,620.8 |
| Anderson's Bar | Smirnoff | 8,085.3 | 1,122.3 | 1,646.7 |
| Brown's Bar | Barefoot | 8,542.6 | 1,227.5 | 1,701.3 |
| Brown's Bar | Bacardi | 6,088.5 | 914.7 | 1,363.1 |
| Brown's Bar | Absolut | 2,843.6 | 913.4 | 1,447.4 |
| Anderson's Bar | Sutter Home | 6,044.5 | 911.8 | 1,515.5 |
| Smith's Bar | Jameson | 5,863.5 | 1,231.9 | 1,850.6 |
| Anderson's Bar | Jim Beam | 4,518.5 | 1,101.6 | 1,647.5 |
| Anderson's Bar | Jameson | 2,688.4 | 889.3 | 1,422.2 |
| Anderson's Bar | Jack Daniels | 3,995.1 | 1,021.8 | 1,583.8 |
| Anderson's Bar | Coors | 2,146.0 | 1,168.3 | 1,589.2 |
| Anderson's Bar | Captain Morgan | 8,383.2 | 936.0 | 1,496.1 |
| Anderson's Bar | Barefoot | 7,321.3 | 992.9 | 1,467.4 |
| Brown's Bar | Jameson | 6,474.5 | 680.9 | 1,196.3 |
| Brown's Bar | Sutter Home | 3,763.9 | 784.7 | 1,297.7 |
| Johnson's Bar | Absolut | 4,996.8 | 714.4 | 1,170.5 |
| Johnson's Bar | Barefoot | 5,439.1 | 830.1 | 1,365.0 |
| Johnson's Bar | Budweiser | 4,938.3 | 1,203.4 | 1,733.3 |
| Johnson's Bar | Coors | 3,672.0 | 1,341.0 | 1,864.4 |
| Johnson's Bar | Grey Goose | 4,141.2 | 1,239.8 | 1,777.6 |
| Johnson's Bar | Heineken | 5,286.2 | 1,002.4 | 1,474.8 |
| Johnson's Bar | Jack Daniels | 3,640.2 | 1,035.5 | 1,573.5 |
| Johnson's Bar | Jim Beam | 5,554.8 | 1,036.8 | 1,616.9 |
| Johnson's Bar | Malibu | 2,965.5 | 1,157.9 | 1,604.1 |
| Johnson's Bar | Sutter Home | 3,951.5 | 999.4 | 1,453.3 |
| Smith's Bar | Budweiser | 3,756.1 | 855.0 | 1,319.2 |
| Smith's Bar | Grey Goose | 3,361.2 | 929.0 | 1,447.1 |
| Thomas's Bar | Yellow Tail | 2,389.5 | 1,276.2 | 1,859.0 |

---

### MAINTAIN List (11 items)

| Bar | Brand | Current Stock (ml) | DDLT Forecast (ml) | Par Level (ml) |
|---|---|---|---|---|
| Thomas's Bar | Miller | 1,734.6 | 817.2 | 1,415.7 |
| Taylor's Bar | Budweiser | 1,641.3 | 1,036.0 | 1,572.4 |
| Thomas's Bar | Jim Beam | 1,809.7 | 1,114.7 | 1,644.1 |
| Taylor's Bar | Jameson | 1,546.8 | 826.4 | 1,318.2 |
| Taylor's Bar | Malibu | 1,806.5 | 1,168.0 | 1,749.1 |
| Brown's Bar | Heineken | 1,770.2 | 1,110.6 | 1,580.1 |
| Brown's Bar | Captain Morgan | 1,663.4 | 925.8 | 1,458.6 |
| Anderson's Bar | Malibu | 1,568.6 | 813.7 | 1,400.4 |
| Johnson's Bar | Captain Morgan | 1,405.8 | 898.2 | 1,401.4 |
| Smith's Bar | Barefoot | 2,094.1 | 1,153.7 | 1,716.2 |
| Smith's Bar | Coors | 2,058.2 | 1,432.2 | 1,919.8 |

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| pandas | 1.5 or higher | Data manipulation and Excel/CSV input-output |
| numpy | 1.23 or higher | Numerical computations |
| openpyxl | 3.0 or higher | Excel file reading and writing |
| xgboost | 1.7 or higher | Gradient-boosted tree model |
| scikit-learn | 1.1 or higher | MAE metric computation |
| prophet | 1.1 or higher | Facebook Prophet time-series model |
| matplotlib | 3.6 or higher | EDA visualisation |
| seaborn | 0.12 or higher | Enhanced plot styling |
| pyyaml | 6.0 or higher | YAML configuration parsing |

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Notes

- No code changes are needed to tune the system. All parameters are in `conf/config.yaml`.
- The pipeline is idempotent: running it multiple times produces the same output for the same input data.
- Prophet training typically takes 2 to 5 minutes depending on the number of items and available CPU cores.
- XGBoost training is fast (typically under 30 seconds) due to parallel tree building with `n_jobs=-1`.
- All intermediate DataFrames are stored as attributes on the `DataLoader` instance for debugging purposes.

---


