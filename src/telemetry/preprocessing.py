"""
src/telemetry/preprocessing.py
Normalize and clean raw FastF1 lap/telemetry DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def drop_outlier_laps(
    laps: pd.DataFrame,
    sigma: float = 2.5,
    col: str = "LapTimeSeconds",
) -> pd.DataFrame:
    """Remove laps whose lap time deviates more than `sigma` std from the mean."""
    mean, std = laps[col].mean(), laps[col].std()
    mask = (laps[col] - mean).abs() <= sigma * std
    return laps[mask].reset_index(drop=True)


def add_delta_to_leader(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative race time per driver and gap to the race leader
    at each lap number.
    """
    laps = laps.copy()
    laps["CumTime"] = laps.groupby("Driver")["LapTimeSeconds"].cumsum()
    leader_time = laps.groupby("LapNumber")["CumTime"].min().rename("LeaderCumTime")
    laps = laps.merge(leader_time, on="LapNumber")
    laps["GapToLeader"] = laps["CumTime"] - laps["LeaderCumTime"]
    return laps


def normalize_sector_times(laps: pd.DataFrame) -> pd.DataFrame:
    """Convert timedelta sector columns to float seconds."""
    for col in ("Sector1Time", "Sector2Time", "Sector3Time"):
        if col in laps.columns:
            laps[f"{col}Seconds"] = laps[col].dt.total_seconds()
    return laps


def encode_compound(laps: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encode tyre compound for use in ML models."""
    order = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
    laps["CompoundCode"] = laps["Compound"].map(order).fillna(-1).astype(int)
    return laps
