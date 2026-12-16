import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from model import PAPF


PAST_LEN = 60
PRED_LEN = 30
NUM_PHYSICS = 2

NUM_LAYERS = 3
HIDDEN_NODES = 160

DATA_DIR = Path("data")
ARTIFACT_DIR = Path("artifacts") / "papf_f12_fair"

TEST_FILE = DATA_DIR / "f12_fair_test.npy"
SCALER_FILE = DATA_DIR / "f12_fair_scaler.joblib"

MODEL_FILE = ARTIFACT_DIR / "papf_f12_fair_best.pth"
METRICS_FILE = ARTIFACT_DIR / "locked_test_metrics.json"
PREDICTIONS_FILE = ARTIFACT_DIR / "locked_test_predictions.csv"


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 80)
    print("PAPF F-12 LOCKED TEST")
    print("=" * 80)

    print(f"Device             : {device}")

    if torch.cuda.is_available():
        print(
            f"GPU                : {torch.cuda.get_device_name(0)}"
        )

    test_data = np.load(TEST_FILE)
    scaler = joblib.load(SCALER_FILE)

    print(f"Test shape         : {test_data.shape}")
    print(f"Forecast origins   : {len(test_data)}")
    print(
        f"Forecast points    : "
        f"{len(test_data) * PRED_LEN}"
    )

    physics = torch.tensor(
        test_data[:, PAST_LEN:, 1:],
        dtype=torch.float32,
        device=device,
    )

    past_oil = torch.tensor(
        test_data[:, :PAST_LEN, 0],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)

    target = torch.tensor(
        test_data[:, PAST_LEN:, 0],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)

    model = PAPF(
        1,
        NUM_PHYSICS,
        1,
        HIDDEN_NODES,
        PRED_LEN,
        NUM_LAYERS,
        device,
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_FILE,
            map_location=device,
        )
    )

    model.eval()

    with torch.no_grad():
        prediction, _ = model(
            past_oil,
            physics,
            target,
            0.0,
        )

    y_true_norm = (
        target.squeeze(-1)
        .cpu()
        .numpy()
    )

    y_pred_norm = (
        prediction.squeeze(-1)
        .cpu()
        .numpy()
    )

    true_flat_norm = y_true_norm.reshape(-1)
    pred_flat_norm = y_pred_norm.reshape(-1)

    mse_norm = mean_squared_error(
        true_flat_norm,
        pred_flat_norm,
    )

    rmse_norm = np.sqrt(mse_norm)

    mae_norm = mean_absolute_error(
        true_flat_norm,
        pred_flat_norm,
    )

    r2 = r2_score(
        true_flat_norm,
        pred_flat_norm,
    )

    oil_mean = scaler.mean_[0]
    oil_scale = scaler.scale_[0]

    y_true_raw = (
        y_true_norm * oil_scale
        + oil_mean
    )

    y_pred_raw = (
        y_pred_norm * oil_scale
        + oil_mean
    )

    true_flat_raw = y_true_raw.reshape(-1)
    pred_flat_raw = y_pred_raw.reshape(-1)

    rmse_raw = np.sqrt(
        mean_squared_error(
            true_flat_raw,
            pred_flat_raw,
        )
    )

    mae_raw = mean_absolute_error(
        true_flat_raw,
        pred_flat_raw,
    )

    bias_raw = float(
        np.mean(
            pred_flat_raw
            - true_flat_raw
        )
    )

    metrics = {
        "well": "NO 15/9-F-12 H",
        "history_days": PAST_LEN,
        "forecast_horizon_days": PRED_LEN,
        "forecast_origins": int(len(test_data)),
        "forecast_points": int(len(true_flat_raw)),
        "normalized_mse": float(mse_norm),
        "normalized_rmse": float(rmse_norm),
        "normalized_mae": float(mae_norm),
        "r2": float(r2),
        "rmse_m3_day": float(rmse_raw),
        "mae_m3_day": float(mae_raw),
        "bias_m3_day": float(bias_raw),
        "future_leakage": False,
        "test_opened": True,
    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    records = []

    for origin in range(len(test_data)):
        for horizon_day in range(PRED_LEN):
            records.append(
                {
                    "forecast_origin": origin + 1,
                    "horizon_day": horizon_day + 1,
                    "actual_oil_m3_day": float(
                        y_true_raw[
                            origin,
                            horizon_day,
                        ]
                    ),
                    "predicted_oil_m3_day": float(
                        y_pred_raw[
                            origin,
                            horizon_day,
                        ]
                    ),
                    "error_m3_day": float(
                        y_pred_raw[
                            origin,
                            horizon_day,
                        ]
                        - y_true_raw[
                            origin,
                            horizon_day,
                        ]
                    ),
                }
            )

    pd.DataFrame(records).to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    print()
    print("=" * 80)
    print("OFFICIAL LOCKED TEST RESULT")
    print("=" * 80)

    print(f"R2                 : {r2:.5f}")
    print(f"RMSE               : {rmse_raw:.2f} m3/day")
    print(f"MAE                : {mae_raw:.2f} m3/day")
    print(f"Bias               : {bias_raw:.2f} m3/day")

    print()
    print(f"Normalized MSE     : {mse_norm:.5f}")
    print(f"Normalized RMSE    : {rmse_norm:.5f}")
    print(f"Normalized MAE     : {mae_norm:.5f}")

    print()
    print("LOCKED TEST STATUS : OPENED")
    print("NO FURTHER TUNING ON TEST DATA")

    print()
    print(f"Metrics saved      : {METRICS_FILE}")
    print(f"Predictions saved  : {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()