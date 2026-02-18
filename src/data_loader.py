"""
src/data_loader.py
==================
Data ingestion, validation, cleaning, and aggregation module.

This module is the first stage of the Bar Inventory Forecasting pipeline.
It is responsible for:

1. Loading the raw Excel consumption dataset into a pandas DataFrame.
2. Standardising column names to snake_case for consistent downstream use.
3. Validating the inventory accounting identity:
       opening_ml + purchase_ml - consumed_ml == closing_ml  (within 1 ml tolerance)
   Rows that violate this identity are dropped as they indicate data-entry errors.
4. Extracting current stock -- the most recent closing balance per bar-brand
   pair, which represents the stock on hand at the time of report generation.
5. Aggregating transaction-level records to a daily grain per bar-brand,
   summing consumed_ml to produce the target variable y used by all models.

Pipeline position
-----------------
    DataLoader -> FeatureEngineering -> EDA -> Models -> Forecasting -> Inventory

Dependencies
------------
- pandas  : DataFrame operations and Excel parsing
- numpy   : Absolute-value error computation

Configuration keys consumed (from conf/config.yaml)
----------------------------------------------------
    paths.data             : Relative path to the Excel file
    paths.datetime_column  : Name of the datetime column in the raw file
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column name mapping: raw Excel headers -> internal snake_case names
# ---------------------------------------------------------------------------
_COLUMN_MAP = {
    # The mapping is applied after loading so the rest of the codebase
    # never needs to reference the original verbose column names.
    0: "datetime",
    1: "bar",
    2: "alcohol_type",
    3: "brand",
    4: "opening_ml",
    5: "purchase_ml",
    6: "consumed_ml",
    7: "closing_ml",
}


class DataLoader:
    """
    Handles all data ingestion and preparation steps for the forecasting pipeline.

    The class follows a sequential workflow:
        load() -> validate() -> get_current_stock() -> aggregate_daily()

    Each method returns self to allow optional method chaining, but the
    intermediate DataFrames are also stored as instance attributes for
    inspection and debugging.

    Attributes
    ----------
    cfg : dict
        Full configuration dictionary loaded from conf/config.yaml.
    raw : pd.DataFrame or None
        Raw DataFrame as loaded from Excel (before any cleaning).
    df : pd.DataFrame or None
        Cleaned DataFrame after validation (invalid rows removed).
    current_stock : pd.DataFrame or None
        Most-recent closing balance per (bar, brand) pair.
    daily : pd.DataFrame or None
        Daily aggregated consumption with columns:
        [bar, brand, ds (date), y (consumed_ml), item_key].

    Example
    -------
    >>> loader = DataLoader(cfg)
    >>> loader.load().validate()
    >>> daily = loader.aggregate_daily()
    >>> current_stock = loader.current_stock
    """

    def __init__(self, cfg: dict) -> None:
        """
        Initialise the DataLoader with the application configuration.

        Parameters
        ----------
        cfg : dict
            Full configuration dictionary parsed from conf/config.yaml.
            The loader reads cfg["paths"]["data"] and
            cfg["paths"]["datetime_column"].
        """
        self.cfg = cfg

        # Intermediate state -- populated by the workflow methods below
        self.raw: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.current_stock: pd.DataFrame | None = None
        self.daily: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public workflow methods
    # ------------------------------------------------------------------

    def load(self) -> "DataLoader":
        """
        Load the raw Excel dataset and standardise column names.

        Reads the file specified by cfg["paths"]["data"], parses the
        datetime column, and renames all columns to the internal snake_case
        convention defined in _COLUMN_MAP.

        Returns
        -------
        DataLoader
            Returns self to allow method chaining.

        Raises
        ------
        FileNotFoundError
            If the Excel file does not exist at the configured path.
        ValueError
            If the Excel file does not contain exactly 8 expected columns.
        """
        data_path = self.cfg["paths"]["data"]
        datetime_col = self.cfg["paths"]["datetime_column"]

        print(f"[DataLoader] Loading data from: {data_path}")

        # Parse the datetime column directly during read to avoid a
        # separate pd.to_datetime() call later.
        self.raw = pd.read_excel(data_path, parse_dates=[datetime_col])

        # Validate that the file has the expected number of columns before
        # renaming -- catches schema drift early.
        if self.raw.shape[1] != len(_COLUMN_MAP):
            raise ValueError(
                f"Expected {len(_COLUMN_MAP)} columns, "
                f"got {self.raw.shape[1]}. Check the Excel schema."
            )

        # Rename columns positionally so the mapping is independent of the
        # exact header strings in the source file.
        self.raw.columns = list(_COLUMN_MAP.values())

        print(
            f"[DataLoader] Loaded {len(self.raw):,} rows | "
            f"{self.raw['bar'].nunique()} bars | "
            f"Date range: {self.raw['datetime'].min().date()} to "
            f"{self.raw['datetime'].max().date()}"
        )
        return self

    def validate(self) -> "DataLoader":
        """
        Validate the inventory accounting identity and remove erroneous rows.

        For each row the expected closing balance is:
            calculated_closing = opening_ml + purchase_ml - consumed_ml

        Rows where |closing_ml - calculated_closing| > 1 ml are treated
        as data-entry errors and dropped. A tolerance of 1 ml is used to
        accommodate minor floating-point rounding in the source system.

        Also extracts the current stock snapshot (most recent closing
        balance per bar-brand pair) before any rows are dropped, so that
        the snapshot reflects the latest recorded state.

        Returns
        -------
        DataLoader
            Returns self to allow method chaining.

        Raises
        ------
        RuntimeError
            If load() has not been called before validate().
        """
        if self.raw is None:
            raise RuntimeError("Call load() before validate().")

        df = self.raw.copy()

        # Extract current stock BEFORE dropping rows.
        # Sort descending by datetime so the first occurrence after
        # drop_duplicates is the most recent record for each bar-brand pair.
        self.current_stock = (
            df.sort_values("datetime", ascending=False)
            .drop_duplicates(subset=["bar", "brand"])[["bar", "brand", "closing_ml"]]
            .rename(columns={"closing_ml": "current_stock_ml"})
            .reset_index(drop=True)
        )

        # Validate accounting identity
        df["_calculated_closing"] = (
            df["opening_ml"] + df["purchase_ml"] - df["consumed_ml"]
        )
        df["_error"] = np.abs(df["closing_ml"] - df["_calculated_closing"])

        max_error = df["_error"].max()
        bad_rows = (df["_error"] > 1).sum()
        print(
            f"[DataLoader] Max accounting error: {max_error:.2f} ml | "
            f"Rows with error > 1 ml: {bad_rows:,} (will be dropped)"
        )

        # Keep only rows that satisfy the accounting identity within tolerance
        df = df[df["_error"] <= 1].copy()

        # Drop the temporary helper columns -- not needed downstream
        df = df.drop(columns=["_error", "_calculated_closing"])

        print(f"[DataLoader] Clean data: {len(df):,} rows retained")
        self.df = df
        return self

    def aggregate_daily(self) -> pd.DataFrame:
        """
        Aggregate transaction-level records to a daily grain per bar-brand.

        Groups the cleaned DataFrame by (bar, brand, date) and sums
        consumed_ml to produce the daily demand target variable y.
        Also creates a composite item_key column ("<bar>_<brand>")
        used throughout the pipeline to uniquely identify each bar-brand pair.

        Returns
        -------
        pd.DataFrame
            Daily aggregated DataFrame with columns:
            - bar      : Bar name
            - brand    : Brand name
            - ds       : Date (datetime64, daily frequency)
            - y        : Total consumption in ml for that day
            - item_key : Composite key "<bar>_<brand>"

        Raises
        ------
        RuntimeError
            If validate() has not been called before aggregate_daily().
        """
        if self.df is None:
            raise RuntimeError("Call validate() before aggregate_daily().")

        df = self.df.copy()

        # Extract the date part (drop time component) for daily grouping
        df["date"] = df["datetime"].dt.date

        # Group by bar, brand, and date; sum consumption for the day.
        # pd.to_datetime() on the date column ensures ds is datetime64
        # (required by Prophet and consistent with pandas date arithmetic).
        daily = (
            df.groupby(["bar", "brand", pd.to_datetime(df["date"])])
            .agg(consumed_ml=("consumed_ml", "sum"))
            .reset_index()
            .rename(columns={"consumed_ml": "y", "date": "ds"})
        )

        # Create a composite key used as the primary identifier throughout
        # the pipeline (avoids passing two separate columns everywhere).
        daily["item_key"] = daily["bar"] + "_" + daily["brand"]

        # Sort chronologically within each item for correct lag computation
        daily = daily.sort_values(["item_key", "ds"]).reset_index(drop=True)

        print(
            f"[DataLoader] Daily aggregation: {len(daily):,} rows | "
            f"{daily['item_key'].nunique()} unique bar-brand items"
        )

        self.daily = daily
        return daily
