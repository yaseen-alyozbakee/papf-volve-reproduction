import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from model import PAPF


# ============================================================
# Configuration
# ============================================================

SEED = 2023

PAST_LEN = 60
PRED_LEN = 30
NUM_PHYSICS = 2

# Same architecture used for the original F-12 PAPF fold.
NUM_LAYERS = 3
HIDDEN_NODES = 160

BATCH_SIZE = 512
LEARNING_RATE = 0.001

MAX_EPOCHS = 500
MIN_EPOCHS = 80
EARLY_STOPPING_PATIENCE = 40

# The prepared file has stride=1.
# Taking every 10th sample reproduces the original PAPF
# training-window stride of 10.
TRAIN_SUBSAMPLE_STRIDE = 10

TEACHER_FORCING = 0.5

DATA_DIR = Path("data")
ARTIFACT_DIR = Path("artifacts") / "papf_f12_fair"

TRAIN_FILE = DATA_DIR / "f12_fair_train.npy"
VAL_FILE = DATA_DIR / "f12_fair_val.npy"
SCALER_FILE = DATA_DIR / "f12_fair_scaler.joblib"

BEST_MODEL_FILE = ARTIFACT_DIR / "papf_f12_fair_best.pth"
HISTORY_FILE = ARTIFACT_DIR / "training_history.json"
SUMMARY_FILE = ARTIFACT_DIR / "training_summary.json"


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Data preparation
# ============================================================

def make_loader(data, batch_size, shuffle):
    physics = torch.tensor(
        data[:, PAST_LEN:, 1:],
        dtype=torch.float32,
    )

    past_oil = torch.tensor(
        data[:, :PAST_LEN, 0],
        dtype=torch.float32,
    ).unsqueeze(-1)

    future_oil = torch.tensor(
        data[:, PAST_LEN:, 0],
        dtype=torch.float32,
    ).unsqueeze(-1)

    dataset = TensorDataset(
        physics,
        past_oil,
        future_oil,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# Evaluation
# ============================================================

def evaluate(model, loader, device, scaler):
    model.eval()

    all_true = []
    all_pred = []

    with torch.no_grad():
        for physics, past_oil, target in loader:
            physics = physics.to(
                device,
                non_blocking=True,
            )

            past_oil = past_oil.to(
                device,
                non_blocking=True,
            )

            target = target.to(
                device,
                non_blocking=True,
            )

            prediction, _ = model(
                past_oil,
                physics,
                target,
                0.0,
            )

            all_true.append(
                target.detach().cpu().numpy()
            )

            all_pred.append(
                prediction.detach().cpu().numpy()
            )

    y_true = np.concatenate(
        all_true,
        axis=0,
    ).reshape(-1)

    y_pred = np.concatenate(
        all_pred,
        axis=0,
    ).reshape(-1)

    mse_norm = mean_squared_error(
        y_true,
        y_pred,
    )

    rmse_norm = np.sqrt(mse_norm)

    mae_norm = mean_absolute_error(
        y_true,
        y_pred,
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    # Convert only the oil-production dimension
    # back to the original engineering units.
    oil_mean = scaler.mean_[0]
    oil_scale = scaler.scale_[0]

    y_true_raw = (
        y_true * oil_scale
        + oil_mean
    )

    y_pred_raw = (
        y_pred * oil_scale
        + oil_mean
    )

    rmse_raw = np.sqrt(
        mean_squared_error(
            y_true_raw,
            y_pred_raw,
        )
    )

    mae_raw = mean_absolute_error(
        y_true_raw,
        y_pred_raw,
    )

    return {
        "mse_norm": float(mse_norm),
        "rmse_norm": float(rmse_norm),
        "mae_norm": float(mae_norm),
        "r2": float(r2),
        "rmse_raw": float(rmse_raw),
        "mae_raw": float(mae_raw),
    }


# ============================================================
# Main training
# ============================================================

def main():
    set_seed(SEED)

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 80)
    print("PAPF F-12 FAIR TRAINING")
    print("=" * 80)

    print(f"Device             : {device}")

    if torch.cuda.is_available():
        print(
            "GPU                : "
            f"{torch.cuda.get_device_name(0)}"
        )

    train_data_full = np.load(
        TRAIN_FILE
    )

    val_data = np.load(
        VAL_FILE
    )

    # Recover the original PAPF training stride of 10.
    train_data = train_data_full[
        ::TRAIN_SUBSAMPLE_STRIDE
    ]

    scaler = joblib.load(
        SCALER_FILE
    )

    print(
        f"Prepared train     : "
        f"{train_data_full.shape}"
    )

    print(
        f"Training used      : "
        f"{train_data.shape}"
    )

    print(
        f"Validation         : "
        f"{val_data.shape}"
    )

    print(
        f"Architecture       : "
        f"BiGRU + Attention + "
        f"Physics GRU Decoder"
    )

    print(
        f"GRU layers         : "
        f"{NUM_LAYERS}"
    )

    print(
        f"Hidden nodes       : "
        f"{HIDDEN_NODES}"
    )

    print(
        f"History            : "
        f"{PAST_LEN} days"
    )

    print(
        f"Forecast horizon   : "
        f"{PRED_LEN} days"
    )

    print(
        f"Batch size         : "
        f"{BATCH_SIZE}"
    )

    print(
        f"Learning rate      : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Max epochs         : "
        f"{MAX_EPOCHS}"
    )

    print(
        f"Early stop patience: "
        f"{EARLY_STOPPING_PATIENCE}"
    )

    print()

    train_loader = make_loader(
        train_data,
        BATCH_SIZE,
        True,
    )

    val_loader = make_loader(
        val_data,
        BATCH_SIZE,
        False,
    )

    model = PAPF(
        1,
        NUM_PHYSICS,
        1,
        HIDDEN_NODES,
        PRED_LEN,
        NUM_LAYERS,
        device,
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_mse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for physics, past_oil, target in train_loader:
            physics = physics.to(
                device,
                non_blocking=True,
            )

            past_oil = past_oil.to(
                device,
                non_blocking=True,
            )

            target = target.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            prediction, _ = model(
                past_oil,
                physics,
                target,
                TEACHER_FORCING,
            )

            loss = criterion(
                prediction,
                target,
            )

            loss.backward()

            optimizer.step()

            batch_size = target.size(0)

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += batch_size

        train_mse = (
            total_loss
            / total_samples
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            scaler,
        )

        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                **val_metrics,
            }
        )

        improved = (
            val_metrics["mse_norm"]
            < best_val_mse - 1e-7
        )

        if improved:
            best_val_mse = (
                val_metrics["mse_norm"]
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                BEST_MODEL_FILE,
            )

        else:
            epochs_without_improvement += 1

        if (
            epoch == 1
            or epoch % 10 == 0
            or improved
        ):
            marker = "  <-- BEST" if improved else ""

            print(
                f"Epoch {epoch:4d} | "
                f"Train MSE: {train_mse:.6f} | "
                f"Val MSE: {val_metrics['mse_norm']:.6f} | "
                f"Val R2: {val_metrics['r2']:.5f}"
                f"{marker}"
            )

        if (
            epoch >= MIN_EPOCHS
            and epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print()
            print(
                "Early stopping triggered."
            )
            break

    # Reload the best validation checkpoint.
    model.load_state_dict(
        torch.load(
            BEST_MODEL_FILE,
            map_location=device,
        )
    )

    best_metrics = evaluate(
        model,
        val_loader,
        device,
        scaler,
    )

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history,
            file,
            indent=4,
        )

    summary = {
        "well": "NO 15/9-F-12 H",
        "device": str(device),
        "past_len": PAST_LEN,
        "pred_len": PRED_LEN,
        "num_layers": NUM_LAYERS,
        "hidden_nodes": HIDDEN_NODES,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "teacher_forcing": TEACHER_FORCING,
        "train_stride": TRAIN_SUBSAMPLE_STRIDE,
        "training_samples": len(train_data),
        "validation_samples": len(val_data),
        "best_epoch": best_epoch,
        "validation_metrics": best_metrics,
        "test_opened": False,
    }

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print()
    print("=" * 80)
    print("BEST VALIDATION RESULT")
    print("=" * 80)

    print(
        f"Best epoch         : "
        f"{best_epoch}"
    )

    print(
        f"Normalized MSE     : "
        f"{best_metrics['mse_norm']:.5f}"
    )

    print(
        f"Normalized RMSE    : "
        f"{best_metrics['rmse_norm']:.5f}"
    )

    print(
        f"Normalized MAE     : "
        f"{best_metrics['mae_norm']:.5f}"
    )

    print(
        f"R2                 : "
        f"{best_metrics['r2']:.5f}"
    )

    print(
        f"RMSE raw           : "
        f"{best_metrics['rmse_raw']:.2f} m3/day"
    )

    print(
        f"MAE raw            : "
        f"{best_metrics['mae_raw']:.2f} m3/day"
    )

    print()
    print(
        "Locked test opened : NO"
    )

    print(
        f"Best model saved   : "
        f"{BEST_MODEL_FILE}"
    )


if __name__ == "__main__":
    main()