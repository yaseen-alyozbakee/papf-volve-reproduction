import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import PAPF


SEED = 2023

PAST_LEN = 60
PRED_LEN = 30
NUM_PHYSICS = 2

NUM_LAYERS = 3
HIDDEN_NODES = 160
BATCH_SIZE = 512

TRAIN_FILE = Path("data") / "volve_train_fd2.npy"
OUTPUT_DIR = Path("outputs") / "pso_papf_inner_cv"

WELLS = [
    ("NO 15/9-F-1 C", 0, 65),
    ("NO 15/9-F-11 H", 65, 171),
    ("NO 15/9-F-14 H", 171, 453),
    ("NO 15/9-F-15 D", 453, 542),
]

LR_LOG10_MIN = math.log10(0.0015)
LR_LOG10_MAX = math.log10(0.006)

TF_MIN = 0.55
TF_MAX = 0.80


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_wells(data):
    result = []

    for name, start, end in WELLS:
        result.append(
            {
                "name": name,
                "data": data[start:end],
                "start": start,
                "end": end,
            }
        )

    return result


def make_loader(data, shuffle, seed):
    physics = torch.tensor(
        data[:, PAST_LEN:, 1:],
        dtype=torch.float32,
    )

    past_oil = torch.tensor(
        data[:, :PAST_LEN, 0],
        dtype=torch.float32,
    ).unsqueeze(2)

    target = torch.tensor(
        data[:, PAST_LEN:, 0],
        dtype=torch.float32,
    ).unsqueeze(2)

    dataset = TensorDataset(
        physics,
        past_oil,
        target,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )


def calculate_r2(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    ss_res = np.sum(
        (y_true - y_pred) ** 2
    )

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    if ss_tot == 0:
        return float("-inf")

    return 1.0 - (ss_res / ss_tot)


def evaluate_model(model, loader, device):
    model.eval()

    all_true = []
    all_pred = []

    with torch.no_grad():
        for physics, past_oil, target in loader:
            physics = physics.to(device)
            past_oil = past_oil.to(device)
            target = target.to(device)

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
    )

    y_pred = np.concatenate(
        all_pred,
        axis=0,
    )

    return calculate_r2(
        y_true,
        y_pred,
    )


def train_one_fold(
    train_data,
    val_data,
    learning_rate,
    teacher_forcing,
    epochs,
    fold_seed,
    device,
):
    setup_seed(fold_seed)

    train_loader = make_loader(
        train_data,
        True,
        fold_seed,
    )

    val_loader = make_loader(
        val_data,
        False,
        fold_seed,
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
        lr=learning_rate,
    )

    for _ in range(epochs):
        model.train()

        for physics, past_oil, target in train_loader:
            physics = physics.to(device)
            past_oil = past_oil.to(device)
            target = target.to(device)

            optimizer.zero_grad()

            prediction, _ = model(
                past_oil,
                physics,
                target,
                teacher_forcing,
            )

            loss = criterion(
                prediction,
                target,
            )

            loss.backward()
            optimizer.step()

    val_r2 = evaluate_model(
        model,
        val_loader,
        device,
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return val_r2


def candidate_fitness(
    log10_lr,
    teacher_forcing,
    epochs,
    data_by_well,
    device,
):
    learning_rate = 10.0 ** log10_lr

    fold_scores = []

    for held_out_index in range(
        len(data_by_well)
    ):
        train_parts = []

        for i, item in enumerate(
            data_by_well
        ):
            if i != held_out_index:
                train_parts.append(
                    item["data"]
                )

        train_data = np.concatenate(
            train_parts,
            axis=0,
        )

        held_out = data_by_well[
            held_out_index
        ]["data"]

        # Original training windows have stride 10.
        # Taking every third sample gives stride 30
        # for inner validation.
        val_data = held_out[::3]

        fold_seed = (
            SEED
            + held_out_index
        )

        score = train_one_fold(
            train_data,
            val_data,
            learning_rate,
            teacher_forcing,
            epochs,
            fold_seed,
            device,
        )

        fold_scores.append(
            float(score)
        )

    mean_r2 = float(
        np.mean(fold_scores)
    )

    return (
        -mean_r2,
        mean_r2,
        fold_scores,
    )


def run_pso(
    particles,
    iterations,
    epochs,
    data_by_well,
    device,
):
    rng = np.random.default_rng(
        SEED
    )

    lower = np.array(
        [
            LR_LOG10_MIN,
            TF_MIN,
        ],
        dtype=float,
    )

    upper = np.array(
        [
            LR_LOG10_MAX,
            TF_MAX,
        ],
        dtype=float,
    )

    position = rng.uniform(
        lower,
        upper,
        size=(particles, 2),
    )

    velocity = rng.uniform(
        -0.05,
        0.05,
        size=(particles, 2),
    )

    pbest_position = position.copy()

    pbest_fitness = np.full(
        particles,
        np.inf,
    )

    gbest_position = None
    gbest_fitness = np.inf

    history = []

    inertia = 0.7298
    cognitive = 1.49618
    social = 1.49618

    for iteration in range(
        1,
        iterations + 1,
    ):
        print()
        print(
            f"===== PSO ITERATION "
            f"{iteration}/{iterations} ====="
        )

        for p in range(particles):
            log10_lr = float(
                position[p, 0]
            )

            teacher_forcing = float(
                position[p, 1]
            )

            learning_rate = (
                10.0 ** log10_lr
            )

            print()
            print(
                f"Particle "
                f"{p + 1}/{particles}"
            )

            print(
                f"Learning rate   : "
                f"{learning_rate:.8f}"
            )

            print(
                f"Teacher forcing : "
                f"{teacher_forcing:.4f}"
            )

            (
                fitness,
                mean_r2,
                fold_scores,
            ) = candidate_fitness(
                log10_lr,
                teacher_forcing,
                epochs,
                data_by_well,
                device,
            )

            print(
                "Fold R2          : "
                + ", ".join(
                    f"{x:.5f}"
                    for x in fold_scores
                )
            )

            print(
                f"Mean inner R2   : "
                f"{mean_r2:.5f}"
            )

            record = {
                "iteration": iteration,
                "particle": p + 1,
                "learning_rate": (
                    learning_rate
                ),
                "teacher_forcing": (
                    teacher_forcing
                ),
                "mean_inner_r2": (
                    mean_r2
                ),
                "fold_r2": (
                    fold_scores
                ),
            }

            history.append(record)

            if (
                fitness
                < pbest_fitness[p]
            ):
                pbest_fitness[p] = (
                    fitness
                )

                pbest_position[p] = (
                    position[p].copy()
                )

            if fitness < gbest_fitness:
                gbest_fitness = fitness

                gbest_position = (
                    position[p].copy()
                )

                print(
                    "*** New global best ***"
                )

        for p in range(particles):
            r1 = rng.random(2)
            r2 = rng.random(2)

            velocity[p] = (
                inertia * velocity[p]
                + cognitive
                * r1
                * (
                    pbest_position[p]
                    - position[p]
                )
                + social
                * r2
                * (
                    gbest_position
                    - position[p]
                )
            )

            position[p] += velocity[p]

            position[p] = np.clip(
                position[p],
                lower,
                upper,
            )

    best_lr = float(
        10.0 ** gbest_position[0]
    )

    best_tf = float(
        gbest_position[1]
    )

    best_mean_r2 = float(
        -gbest_fitness
    )

    return {
        "best_learning_rate": best_lr,
        "best_teacher_forcing": best_tf,
        "best_mean_inner_r2": (
            best_mean_r2
        ),
        "history": history,
    }


def smoke_test(data, data_by_well):
    print()
    print("===== PSO PAPF SMOKE TEST =====")
    print()

    print(
        "Training array shape :",
        data.shape,
    )

    if data.shape != (
        542,
        90,
        3,
    ):
        raise RuntimeError(
            "Unexpected training array shape."
        )

    total = 0

    for item in data_by_well:
        samples = len(
            item["data"]
        )

        val_samples = len(
            item["data"][::3]
        )

        total += samples

        print(
            f"{item['name']}: "
            f"train-array samples={samples}, "
            f"inner-val samples={val_samples}, "
            f"indices="
            f"[{item['start']}:{item['end']}]"
        )

    print()
    print(
        "Total samples        :",
        total,
    )

    if total != 542:
        raise RuntimeError(
            "Well boundaries do not sum to 542."
        )

    print()
    print(
        "Outer F-12 test is NOT "
        "loaded by this script."
    )

    print(
        "SMOKE TEST PASSED"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--particles",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=250,
    )

    args = parser.parse_args()

    setup_seed(SEED)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            TRAIN_FILE
        )

    data = np.load(
        TRAIN_FILE
    )

    data_by_well = split_wells(
        data
    )

    if args.smoke:
        smoke_test(
            data,
            data_by_well,
        )

        return

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    print(
        "PSO uses training wells only."
    )

    print(
        "Outer F-12 test remains locked."
    )

    results = run_pso(
        args.particles,
        args.iterations,
        args.epochs,
        data_by_well,
        device,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / "pso_inner_cv_results.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print()
    print("===== PSO COMPLETE =====")

    print(
        "Best learning rate   :",
        results[
            "best_learning_rate"
        ],
    )

    print(
        "Best teacher forcing :",
        results[
            "best_teacher_forcing"
        ],
    )

    print(
        "Best mean inner R2   :",
        results[
            "best_mean_inner_r2"
        ],
    )

    print(
        "Saved results        :",
        output_file,
    )


if __name__ == "__main__":
    main()
