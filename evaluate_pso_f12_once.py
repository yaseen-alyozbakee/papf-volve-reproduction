from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from model import PAPF
from utils import zscore


FOLD = 2
WELL_NAME = "NO 15/9-F-12 H"

PAST_LEN = 60
PRED_LEN = 30
NUM_PHYSICS = 2

NUM_LAYERS = 3
HIDDEN_NODES = 160

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = Path("outputs") / "hybrid3_pso_final"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    bias = np.mean(y_pred - y_true)

    return {
        "R2": r2,
        "RMSE_m3_day": rmse,
        "MAE_m3_day": mae,
        "Bias_m3_day": bias,
    }


def main():
    print("=" * 80)
    print("HYBRID #3 PAPF - FINAL RESULTS PACKAGE")
    print("=" * 80)

    test_data = np.load(
        "./data/volve_test_fd2.npy"
    )

    physics = torch.tensor(
        test_data[:, PAST_LEN:, 1:],
        dtype=torch.float32,
        device=DEVICE,
    )

    past_oil = torch.tensor(
        test_data[:, :PAST_LEN, 0],
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(-1)

    target = torch.tensor(
        test_data[:, PAST_LEN:, 0],
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(-1)

    model = PAPF(
        1,
        NUM_PHYSICS,
        1,
        HIDDEN_NODES,
        PRED_LEN,
        NUM_LAYERS,
        DEVICE,
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "./artifacts/papf_pso_final/volve_fd2_pso_final.pth",
            map_location=DEVICE,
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

    true_norm = (
        target.squeeze(-1)
        .cpu()
        .numpy()
    )

    pred_norm = (
        prediction.squeeze(-1)
        .cpu()
        .numpy()
    )

    scaler = zscore(WELL_NAME)

    true_raw = scaler.inverse_transform(
        true_norm.reshape(-1, 1)
    ).reshape(true_norm.shape)

    pred_raw = scaler.inverse_transform(
        pred_norm.reshape(-1, 1)
    ).reshape(pred_norm.shape)

    # Physically motivated post-processing.
    pred_clipped = np.maximum(
        pred_raw,
        0.0,
    )

    true_flat = true_raw.reshape(-1)
    pred_raw_flat = pred_raw.reshape(-1)
    pred_clip_flat = pred_clipped.reshape(-1)

    raw_metrics = calculate_metrics(
        true_flat,
        pred_raw_flat,
    )

    clipped_metrics = calculate_metrics(
        true_flat,
        pred_clip_flat,
    )

    negative_count = int(
        np.sum(pred_raw_flat < 0)
    )

    negative_percentage = (
        negative_count
        / len(pred_raw_flat)
        * 100
    )

    # ========================================================
    # TABLE 1 - Final metrics summary
    # ========================================================

    metrics_table = pd.DataFrame(
        [
            {
                "Model": "Raw PAPF",
                **raw_metrics,
                "Negative_predictions": negative_count,
                "Negative_percentage": negative_percentage,
            },
            {
                "Model": "Non-negative PAPF",
                **clipped_metrics,
                "Negative_predictions": 0,
                "Negative_percentage": 0.0,
            },
        ]
    )

    metrics_table.to_csv(
        TABLE_DIR / "01_final_metrics_summary.csv",
        index=False,
    )

    # ========================================================
    # TABLE 2 - All predictions
    # ========================================================

    prediction_records = []

    for origin in range(len(test_data)):
        for day in range(PRED_LEN):
            prediction_records.append(
                {
                    "forecast_origin": origin + 1,
                    "horizon_day": day + 1,
                    "actual_oil_m3_day": true_raw[
                        origin,
                        day,
                    ],
                    "raw_papf_m3_day": pred_raw[
                        origin,
                        day,
                    ],
                    "nonnegative_papf_m3_day": pred_clipped[
                        origin,
                        day,
                    ],
                    "raw_error_m3_day": (
                        pred_raw[origin, day]
                        - true_raw[origin, day]
                    ),
                    "nonnegative_error_m3_day": (
                        pred_clipped[origin, day]
                        - true_raw[origin, day]
                    ),
                }
            )

    predictions_df = pd.DataFrame(
        prediction_records
    )

    predictions_df.to_csv(
        TABLE_DIR / "02_all_predictions.csv",
        index=False,
    )

    # ========================================================
    # TABLE 3 - Metrics by forecast horizon day
    # ========================================================

    horizon_records = []

    for day in range(PRED_LEN):
        y_true = true_raw[:, day]
        y_raw = pred_raw[:, day]
        y_clip = pred_clipped[:, day]

        raw_day = calculate_metrics(
            y_true,
            y_raw,
        )

        clip_day = calculate_metrics(
            y_true,
            y_clip,
        )

        horizon_records.append(
            {
                "horizon_day": day + 1,

                "raw_R2": raw_day["R2"],
                "raw_RMSE": raw_day["RMSE_m3_day"],
                "raw_MAE": raw_day["MAE_m3_day"],

                "nonnegative_R2": clip_day["R2"],
                "nonnegative_RMSE": clip_day["RMSE_m3_day"],
                "nonnegative_MAE": clip_day["MAE_m3_day"],
            }
        )

    horizon_df = pd.DataFrame(
        horizon_records
    )

    horizon_df.to_csv(
        TABLE_DIR / "03_metrics_by_horizon_day.csv",
        index=False,
    )

    # ========================================================
    # TABLE 4 - Metrics by forecast origin
    # ========================================================

    origin_records = []

    for origin in range(len(test_data)):
        origin_metrics = calculate_metrics(
            true_raw[origin],
            pred_clipped[origin],
        )

        origin_records.append(
            {
                "forecast_origin": origin + 1,
                **origin_metrics,
            }
        )

    pd.DataFrame(
        origin_records
    ).to_csv(
        TABLE_DIR / "04_metrics_by_forecast_origin.csv",
        index=False,
    )

    # ========================================================
    # FIGURE 1 - Full Actual vs Forecast
    # ========================================================

    x = np.arange(
        1,
        len(true_flat) + 1,
    )

    plt.figure(figsize=(16, 6))

    plt.plot(
        x,
        true_flat,
        label="Actual Oil Production",
        linewidth=1.4,
    )

    plt.plot(
        x,
        pred_clip_flat,
        label="PAPF Forecast (Non-negative)",
        linewidth=1.4,
    )

    plt.xlabel("Forecast Point")
    plt.ylabel("Oil Production (mÂ³/day)")

    plt.title(
        "Hybrid #3 PAPF - Actual vs Forecast\n"
        "NO 15/9-F-12 H | 30-Day Forecast"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "01_actual_vs_forecast.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # FIGURE 2 - Actual vs Predicted Scatter
    # ========================================================

    plt.figure(figsize=(7, 7))

    plt.scatter(
        true_flat,
        pred_clip_flat,
        alpha=0.35,
        s=14,
    )

    min_value = min(
        true_flat.min(),
        pred_clip_flat.min(),
    )

    max_value = max(
        true_flat.max(),
        pred_clip_flat.max(),
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="1:1 line",
    )

    plt.xlabel("Actual Oil Production (mÂ³/day)")
    plt.ylabel("Predicted Oil Production (mÂ³/day)")

    plt.title(
        "Actual vs Predicted Oil Production\n"
        f"RÂ² = {clipped_metrics['R2']:.4f}"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "02_actual_vs_predicted_scatter.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # FIGURE 3 - Residuals
    # ========================================================

    residuals = (
        pred_clip_flat
        - true_flat
    )

    plt.figure(figsize=(16, 5))

    plt.plot(
        x,
        residuals,
        linewidth=1.0,
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.xlabel("Forecast Point")
    plt.ylabel("Prediction Error (mÂ³/day)")

    plt.title(
        "PAPF Forecast Residuals"
    )

    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "03_residuals.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # FIGURE 4 - MAE by horizon day
    # ========================================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        horizon_df["horizon_day"],
        horizon_df["nonnegative_MAE"],
        marker="o",
    )

    plt.xlabel("Forecast Horizon Day")
    plt.ylabel("MAE (mÂ³/day)")

    plt.title(
        "MAE Across the 30-Day Forecast Horizon"
    )

    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "04_mae_by_horizon_day.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # FIGURE 5 - RMSE by horizon day
    # ========================================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        horizon_df["horizon_day"],
        horizon_df["nonnegative_RMSE"],
        marker="o",
    )

    plt.xlabel("Forecast Horizon Day")
    plt.ylabel("RMSE (mÂ³/day)")

    plt.title(
        "RMSE Across the 30-Day Forecast Horizon"
    )

    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "05_rmse_by_horizon_day.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # FIGURE 6 - Three fixed 30-day forecast examples
    # ========================================================

    example_origins = [
        0,
        len(test_data) // 2,
        len(test_data) - 1,
    ]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 12),
    )

    days = np.arange(
        1,
        PRED_LEN + 1,
    )

    for ax, origin in zip(
        axes,
        example_origins,
    ):
        ax.plot(
            days,
            true_raw[origin],
            label="Actual",
            marker="o",
        )

        ax.plot(
            days,
            pred_clipped[origin],
            label="PAPF Forecast",
            marker="o",
        )

        ax.set_title(
            f"Forecast Origin {origin + 1}"
        )

        ax.set_xlabel(
            "Forecast Day"
        )

        ax.set_ylabel(
            "Oil Production (mÂ³/day)"
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend()

    fig.suptitle(
        "Examples of 30-Day PAPF Forecasts",
        fontsize=14,
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "06_three_30day_forecasts.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # FINAL TEXT SUMMARY
    # ========================================================

    summary = f"""
HYBRID #3 - PAPF FINAL RESULTS

Well:
{WELL_NAME}

Architecture:
BiGRU Encoder + Attention + Physics-Constrained GRU Decoder

Historical Window:
60 days

Forecast Horizon:
30 days

Forecast Origins:
{len(test_data)}

Forecast Points:
{len(true_flat)}

RAW PAPF
R2   = {raw_metrics['R2']:.5f}
RMSE = {raw_metrics['RMSE_m3_day']:.2f} m3/day
MAE  = {raw_metrics['MAE_m3_day']:.2f} m3/day

NON-NEGATIVE PAPF
R2   = {clipped_metrics['R2']:.5f}
RMSE = {clipped_metrics['RMSE_m3_day']:.2f} m3/day
MAE  = {clipped_metrics['MAE_m3_day']:.2f} m3/day

Negative raw predictions:
{negative_count} / {len(true_flat)}
({negative_percentage:.2f}%)

Important methodological note:
Raw PAPF is the primary reproduction result.
Non-negative PAPF is a physically motivated
post-processing analysis.
"""

    with open(
        OUTPUT_DIR / "FINAL_RESULTS_SUMMARY.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(summary)

    print()
    print("=" * 80)
    print("FINAL PACKAGE CREATED")
    print("=" * 80)

    print(f"Output directory : {OUTPUT_DIR}")

    print()
    print("RAW PAPF")
    print(
        f"R2   : {raw_metrics['R2']:.5f}"
    )
    print(
        f"RMSE : {raw_metrics['RMSE_m3_day']:.2f} m3/day"
    )
    print(
        f"MAE  : {raw_metrics['MAE_m3_day']:.2f} m3/day"
    )

    print()
    print("NON-NEGATIVE PAPF")
    print(
        f"R2   : {clipped_metrics['R2']:.5f}"
    )
    print(
        f"RMSE : {clipped_metrics['RMSE_m3_day']:.2f} m3/day"
    )
    print(
        f"MAE  : {clipped_metrics['MAE_m3_day']:.2f} m3/day"
    )

    print()
    print("Figures created : 6")
    print("Tables created  : 4")


if __name__ == "__main__":
    main()
