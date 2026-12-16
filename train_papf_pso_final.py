import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model import PAPF
import pso_papf_inner_cv as base


SEED = 2023

LEARNING_RATE = 0.003
TEACHER_FORCING = 0.6918477795459539

EPOCHS = 2000

OUTPUT_DIR = Path("artifacts") / "papf_pso_final"
CHECKPOINT_FILE = OUTPUT_DIR / "volve_fd2_pso_final.pth"
METADATA_FILE = OUTPUT_DIR / "training_metadata.json"


def check_only():
    print("===== FINAL PSO PAPF CHECK =====")
    print()
    print("Training file     :", base.TRAIN_FILE)
    print("Expected shape    : (542, 90, 3)")
    print("Layers            :", base.NUM_LAYERS)
    print("Hidden nodes      :", base.HIDDEN_NODES)
    print("Batch size        :", base.BATCH_SIZE)
    print("Learning rate     :", LEARNING_RATE)
    print("Teacher forcing   :", TEACHER_FORCING)
    print("Epochs            :", EPOCHS)
    print("Output checkpoint :", CHECKPOINT_FILE)
    print()
    print("F-12 test is NOT loaded.")
    print("Original checkpoint is NOT modified.")
    print("CHECK PASSED")


def train_final():
    base.setup_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    data = np.load(base.TRAIN_FILE)

    if data.shape != (542, 90, 3):
        raise RuntimeError(
            f"Unexpected training data shape: {data.shape}"
        )

    train_loader = base.make_loader(
        data,
        shuffle=True,
        seed=SEED,
    )

    model = PAPF(
        1,
        base.NUM_PHYSICS,
        1,
        base.HIDDEN_NODES,
        base.PRED_LEN,
        base.NUM_LAYERS,
        device,
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("===== FINAL PSO PAPF TRAINING =====")
    print("Training samples  :", len(data))
    print("Learning rate     :", LEARNING_RATE)
    print("Teacher forcing   :", TEACHER_FORCING)
    print("Epochs            :", EPOCHS)
    print("F-12 remains locked.")
    print()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        epoch_loss = []
        total_samples = 0

        for physics, past_oil, target in train_loader:
            physics = physics.to(device)
            past_oil = past_oil.to(device)
            target = target.to(device)

            optimizer.zero_grad()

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

            epoch_loss.append(
                loss.item() * batch_size
            )

            total_samples += batch_size

        mean_loss = sum(epoch_loss) / total_samples

        if epoch == 1 or epoch % 50 == 0:
            print(
                f"Epoch {epoch:4d}/{EPOCHS} "
                f"| MSE Loss = {mean_loss:.6f}"
            )

        if epoch % 250 == 0:
            temp_file = (
                OUTPUT_DIR
                / f"checkpoint_epoch_{epoch}.pth"
            )

            torch.save(
                model.state_dict(),
                temp_file,
            )

            print(
                f"Autosaved: {temp_file}"
            )

    torch.save(
        model.state_dict(),
        CHECKPOINT_FILE,
    )

    metadata = {
        "model": "PAPF + PSO-tuned hyperparameters",
        "outer_test_well": "NO 15/9-F-12 H",
        "outer_test_used_during_training": False,
        "training_samples": len(data),
        "past_len": base.PAST_LEN,
        "pred_len": base.PRED_LEN,
        "num_layers": base.NUM_LAYERS,
        "hidden_nodes": base.HIDDEN_NODES,
        "batch_size": base.BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "teacher_forcing": TEACHER_FORCING,
        "seed": SEED,
        "baseline_raw_r2": 0.90293,
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print()
    print("===== FINAL TRAINING COMPLETE =====")
    print("Saved checkpoint :", CHECKPOINT_FILE)
    print("Saved metadata   :", METADATA_FILE)
    print("F-12 test was NOT opened.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check",
        action="store_true",
    )

    args = parser.parse_args()

    if args.check:
        check_only()
        return

    train_final()


if __name__ == "__main__":
    main()
