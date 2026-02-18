"""
src/__init__.py
===============
Package initialiser for the Bar Inventory Forecasting source package.

This package contains all the core modules that make up the forecasting
pipeline:

    - data_loader        : Raw data ingestion, validation, and aggregation
    - feature_engineering: Time-series feature creation for ML models
    - eda                : Exploratory data analysis and visualisation
    - models             : XGBoost and Prophet model wrappers
    - forecasting        : Demand-During-Lead-Time (DDLT) forecast engine
    - inventory          : Safety stock, EOQ, par level, and order logic

Typical usage
-------------
Import individual modules directly::

    from src.data_loader import DataLoader
    from src.forecasting import get_ddl_forecast
"""
