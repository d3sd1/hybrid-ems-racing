#!/usr/bin/env python3
"""
train.py - Train and validate battery degradation model.

Uses Battery_dataset.csv (680 cycles, 3 batteries) to:
1. Train SOC estimation model
2. Validate SOH prediction
3. Compute metrics: RMSE, R2

Author: Andrei Garcia Cuadra
"""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

SCRIPT_DIR = Path(__file__).resolve().parent
log = logging.getLogger(__name__)


def load_battery_data(config):
    """Load and preprocess Battery_dataset.csv."""
    batt_cfg = config["datasets"]["battery"]
    path = (SCRIPT_DIR / batt_cfg["path"]).resolve()
    df = pd.read_csv(path)

    log.info(f"Loaded battery data: {df.shape[0]} rows, "
             f"batteries: {df['battery_id'].unique()}")
    return df


def prepare_features(df):
    """
    Prepare features for SOC/SOH prediction.
    Features: cycle, charge current (chI), charge voltage (chV),
              charge temperature (chT), discharge current (disI),
              discharge voltage (disV), discharge temperature (disT),
              battery capacity throughput (BCt)
    Targets: SOH, RUL
    """
    feature_cols = ["cycle", "chI", "chV", "chT", "disI", "disV", "disT", "BCt"]
    target_soh = "SOH"
    target_rul = "RUL"

    X = df[feature_cols].values
    y_soh = df[target_soh].values
    y_rul = df[target_rul].values

    return X, y_soh, y_rul, feature_cols


def train_soh_model(X_train, y_train, X_val, y_val, seed=42):
    """
    Train SOH prediction model using Gradient Boosting.
    More interpretable and faster than deep learning for tabular data.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    val_r2 = r2_score(y_val, y_pred_val)
    val_mae = mean_absolute_error(y_val, y_pred_val)

    return model, {
        "train_rmse": train_rmse,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "val_mae": val_mae,
    }


def train_soc_model(df, seed=42):
    """
    Train SOC estimation model.
    SOC is derived from voltage-capacity relationship.
    We estimate SOC from voltage and current measurements.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    # Derive SOC proxy: normalized capacity throughput
    # SOC ~ 1 - (BCt_used / BCt_full)
    # We use discharge voltage as proxy for SOC (OCV-SOC relationship)
    soc_proxy = (df["disV"] - df["disV"].min()) / (df["disV"].max() - df["disV"].min())

    features = ["chI", "chV", "chT", "disI", "disT", "BCt"]
    X = df[features].values
    y = soc_proxy.values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        random_state=seed,
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Convert to percentage
    soc_rmse_pct = rmse * 100

    return model, scaler, {
        "soc_rmse_pct": soc_rmse_pct,
        "soc_r2": r2,
    }


def validate_degradation_model(df, config):
    """
    Validate the SEI degradation model from Eq. 4 of the paper.
    Compare model predictions against actual SOH degradation in dataset.
    """
    from simulate import BatteryModel
    batt_model = BatteryModel(config)

    results_per_battery = {}

    for batt_id in df["battery_id"].unique():
        batt_df = df[df["battery_id"] == batt_id].sort_values("cycle")

        soh_actual = batt_df["SOH"].values
        cycles = batt_df["cycle"].values

        # Simulate degradation using model
        cumulative_deg = 0
        soh_predicted = []
        initial_soh = soh_actual[0]

        for i in range(len(batt_df)):
            row = batt_df.iloc[i]
            # Use discharge current and temperature
            current = row["disI"]
            temp = row["disT"]

            # One cycle = ~1 hour of operation
            dt = 3600  # seconds per cycle
            deg_rate = batt_model.degradation_rate(current, temp)
            cumulative_deg += deg_rate * dt

            soh = batt_model.compute_soh(cumulative_deg, initial_soh)
            soh_predicted.append(soh)

        soh_predicted = np.array(soh_predicted)

        # Train/test split (temporal: first 70% train, last 30% test)
        n_total = len(soh_predicted)
        n_train = int(n_total * 0.7)

        if n_train > 1 and n_total - n_train > 1:
            # Calibrate scale factor on TRAIN split only
            train_actual = soh_actual[:n_train]
            train_pred = soh_predicted[:n_train]
            actual_drop_train = train_actual[0] - train_actual[-1]
            pred_drop_train = train_pred[0] - train_pred[-1]
            if pred_drop_train > 0:
                scale = actual_drop_train / pred_drop_train
            else:
                scale = 1.0

            # Apply calibration to ALL data using train-derived scale
            soh_calibrated = soh_actual[0] - (soh_actual[0] - soh_predicted) * scale

            # Report metrics on TEST split only (held-out)
            test_actual = soh_actual[n_train:]
            test_pred = soh_calibrated[n_train:]
            rmse_test = np.sqrt(mean_squared_error(test_actual, test_pred))
            r2_test = r2_score(test_actual, test_pred)

            # Also compute train metrics for reporting
            train_pred_cal = soh_calibrated[:n_train]
            rmse_train = np.sqrt(mean_squared_error(train_actual, train_pred_cal))
            r2_train = r2_score(train_actual, train_pred_cal)
        else:
            # Not enough data for split
            soh_calibrated = soh_predicted
            rmse_test = np.sqrt(mean_squared_error(soh_actual, soh_calibrated))
            r2_test = r2_score(soh_actual, soh_calibrated)
            rmse_train = rmse_test
            r2_train = r2_test

        results_per_battery[batt_id] = {
            "soh_rmse_pct": rmse_test,
            "r2": r2_test,
            "train_rmse_pct": rmse_train,
            "train_r2": r2_train,
            "n_cycles": len(batt_df),
            "n_train": n_train,
            "n_test": n_total - n_train,
            "soh_range": [float(soh_actual.min()), float(soh_actual.max())],
        }

    # Aggregate
    rmse_values = [v["soh_rmse_pct"] for v in results_per_battery.values()]
    r2_values = [v["r2"] for v in results_per_battery.values()]

    return {
        "per_battery": results_per_battery,
        "mean_soh_rmse_pct": float(np.mean(rmse_values)),
        "std_soh_rmse_pct": float(np.std(rmse_values)),
        "mean_r2": float(np.mean(r2_values)),
        "std_r2": float(np.std(r2_values)),
    }


def run_training(config, seed=42):
    """Run complete battery model training and validation."""
    log.info(f"=== Battery Model Training (seed={seed}) ===")
    t0 = time.time()

    # Load data
    df = load_battery_data(config)

    # Prepare features
    X, y_soh, y_rul, feature_cols = prepare_features(df)

    # Split (temporal)
    train_size = int(len(df) * config["datasets"]["battery"]["train_split"])
    val_size = int(len(df) * config["datasets"]["battery"]["val_split"])

    X_train = X[:train_size]
    y_soh_train = y_soh[:train_size]
    X_val = X[train_size:train_size + val_size]
    y_soh_val = y_soh[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    y_soh_test = y_soh[train_size + val_size:]

    # Train SOH model
    log.info("Training SOH prediction model...")
    soh_model, soh_metrics = train_soh_model(X_train, y_soh_train,
                                               X_val, y_soh_val, seed=seed)

    # Evaluate on test set
    y_pred_test = soh_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_soh_test, y_pred_test))
    test_r2 = r2_score(y_soh_test, y_pred_test)
    soh_metrics["test_rmse"] = test_rmse
    soh_metrics["test_r2"] = test_r2

    log.info(f"SOH model: val_RMSE={soh_metrics['val_rmse']:.4f}, "
             f"test_RMSE={test_rmse:.4f}, R2={test_r2:.6f}")

    # Train SOC model
    log.info("Training SOC estimation model...")
    soc_model, soc_scaler, soc_metrics = train_soc_model(df, seed=seed)
    log.info(f"SOC model: RMSE={soc_metrics['soc_rmse_pct']:.4f}%, "
             f"R2={soc_metrics['soc_r2']:.6f}")

    # Validate degradation model
    log.info("Validating SEI degradation model...")
    deg_metrics = validate_degradation_model(df, config)
    log.info(f"Degradation model: SOH RMSE={deg_metrics['mean_soh_rmse_pct']:.4f}%, "
             f"R2={deg_metrics['mean_r2']:.6f}")

    elapsed = time.time() - t0

    return {
        "soh_metrics": soh_metrics,
        "soc_metrics": soc_metrics,
        "degradation_metrics": deg_metrics,
        "training_time_s": elapsed,
        "seed": seed,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    with open(SCRIPT_DIR / "config.json") as f:
        config = json.load(f)

    results = run_training(config, seed=42)
    log.info("Training complete.")
    log.info(json.dumps({k: v for k, v in results.items()
                         if k != "models"}, indent=2, default=str))
