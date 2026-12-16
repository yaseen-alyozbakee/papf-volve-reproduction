import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from model import PAPF
from utils import zscore


PAST_LEN = 60
PRED_LEN = 30
NUM_P = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WELLS = [
    "NO 15/9-F-1 C",
    "NO 15/9-F-11 H",
    "NO 15/9-F-12 H",
    "NO 15/9-F-14 H",
    "NO 15/9-F-15 D",
]

FOLD_CONFIGS = {
    0: {"layers": 3, "nodes": 160},
    1: {"layers": 1, "nodes": 80},
    2: {"layers": 3, "nodes": 160},
    3: {"layers": 2, "nodes": 80},
    4: {"layers": 3, "nodes": 120},
}


def evaluate_fold(fold, layers, nodes):
    test_data = np.load(f"./data/volve_test_fd{fold}.npy")

    x_feat = torch.tensor(
        test_data[:, PAST_LEN:, 1:],
        dtype=torch.float32
    ).to(DEVICE)

    x_past = torch.tensor(
        test_data[:, :PAST_LEN, 0],
        dtype=torch.float32
    ).unsqueeze(2).to(DEVICE)

    y_true_tensor = torch.tensor(
        test_data[:, PAST_LEN:, 0],
        dtype=torch.float32
    ).unsqueeze(2).to(DEVICE)

    model = PAPF(
        1,
        NUM_P,
        1,
        nodes,
        PRED_LEN,
        layers,
        DEVICE
    ).to(DEVICE)

    checkpoint = torch.load(
        f"./ckpt/volve_fd{fold}.pth",
        map_location="cpu"
    )

    model.load_state_dict(checkpoint)
    model.eval()

    with torch.no_grad():
        y_pred_tensor, _ = model(
            x_past,
            x_feat,
            y_true_tensor,
            0
        )

    y_true_norm = y_true_tensor.squeeze(-1).cpu().numpy()
    y_pred_norm = y_pred_tensor.squeeze(-1).cpu().numpy()

    true_flat_norm = y_true_norm.reshape(-1)
    pred_flat_norm = y_pred_norm.reshape(-1)

    mse_norm = mean_squared_error(true_flat_norm, pred_flat_norm)
    rmse_norm = np.sqrt(mse_norm)
    mae_norm = mean_absolute_error(true_flat_norm, pred_flat_norm)
    r2 = r2_score(true_flat_norm, pred_flat_norm)

    scaler = zscore(WELLS[fold])

    true_raw = scaler.inverse_transform(
        true_flat_norm.reshape(-1, 1)
    ).reshape(-1)

    pred_raw = scaler.inverse_transform(
        pred_flat_norm.reshape(-1, 1)
    ).reshape(-1)

    rmse_raw = np.sqrt(mean_squared_error(true_raw, pred_raw))
    mae_raw = mean_absolute_error(true_raw, pred_raw)

    return {
        "fold": fold,
        "well": WELLS[fold],
        "samples": len(true_flat_norm),
        "mse_norm": mse_norm,
        "rmse_norm": rmse_norm,
        "mae_norm": mae_norm,
        "r2": r2,
        "rmse_raw": rmse_raw,
        "mae_raw": mae_raw,
    }


def main():
    print("=" * 90)
    print("PAPF EXTRA EVALUATION")
    print(f"Device: {DEVICE}")
    print("=" * 90)

    results = []

    for fold, config in FOLD_CONFIGS.items():
        result = evaluate_fold(
            fold,
            config["layers"],
            config["nodes"]
        )
        results.append(result)

        print(f"\nFold {fold} - {result['well']}")
        print(f"Forecast points : {result['samples']}")
        print(f"Normalized MSE  : {result['mse_norm']:.5f}")
        print(f"Normalized RMSE : {result['rmse_norm']:.5f}")
        print(f"Normalized MAE  : {result['mae_norm']:.5f}")
        print(f"R2              : {result['r2']:.5f}")
        print(f"RMSE raw        : {result['rmse_raw']:.2f} m3/day")
        print(f"MAE raw         : {result['mae_raw']:.2f} m3/day")

    print("\n" + "=" * 90)
    print("MEAN ACROSS 5 FOLDS")
    print("=" * 90)

    print(
        f"Mean Normalized MSE  : "
        f"{np.mean([r['mse_norm'] for r in results]):.5f}"
    )
    print(
        f"Mean Normalized RMSE : "
        f"{np.mean([r['rmse_norm'] for r in results]):.5f}"
    )
    print(
        f"Mean Normalized MAE  : "
        f"{np.mean([r['mae_norm'] for r in results]):.5f}"
    )
    print(
        f"Mean R2              : "
        f"{np.mean([r['r2'] for r in results]):.5f}"
    )
    print(
        f"Mean Raw RMSE        : "
        f"{np.mean([r['rmse_raw'] for r in results]):.2f} m3/day"
    )
    print(
        f"Mean Raw MAE         : "
        f"{np.mean([r['mae_raw'] for r in results]):.2f} m3/day"
    )


if __name__ == "__main__":
    main()