import numpy as np
import torch
import matplotlib.pyplot as plt

from model import PAPF
from utils import zscore


FOLD = 2
PAST_LEN = 60
PRED_LEN = 30
NUM_PHYSICS = 2

NUM_LAYERS = 3
HIDDEN_NODES = 160

WELL_NAME = "NO 15/9-F-12 H"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():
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
            "./ckpt/volve_fd2.pth",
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

    y_true_norm = (
        target.squeeze(-1)
        .cpu()
        .numpy()
        .reshape(-1)
    )

    y_pred_norm = (
        prediction.squeeze(-1)
        .cpu()
        .numpy()
        .reshape(-1)
    )

    scaler = zscore(WELL_NAME)

    y_true = scaler.inverse_transform(
        y_true_norm.reshape(-1, 1)
    ).reshape(-1)

    y_pred = scaler.inverse_transform(
        y_pred_norm.reshape(-1, 1)
    ).reshape(-1)

    x = np.arange(1, len(y_true) + 1)

    plt.figure(figsize=(16, 6))

    plt.plot(
        x,
        y_true,
        label="Actual Oil Production",
        linewidth=1.5,
    )

    plt.plot(
        x,
        y_pred,
        label="PAPF Forecast",
        linewidth=1.5,
    )

    plt.xlabel("Forecast Point")
    plt.ylabel("Oil Production (m³/day)")

    plt.title(
        "Hybrid #3 PAPF - Actual vs Forecast\n"
        "NO 15/9-F-12 H | 30-Day Forecast"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        "hybrid3_papf_actual_vs_forecast.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print()
    print("Plot saved:")
    print(
        "hybrid3_papf_actual_vs_forecast.png"
    )


if __name__ == "__main__":
    main()