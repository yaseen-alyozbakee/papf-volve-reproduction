import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pso_papf_inner_cv as base


STATE_FILE = (
    Path("outputs")
    / "pso_papf_inner_cv"
    / "pso_round2_resume_state.json"
)

RESULT_FILE = (
    Path("outputs")
    / "pso_papf_inner_cv"
    / "pso_round2_results.json"
)


def save_state(
    iteration,
    next_particle,
    position,
    velocity,
    pbest_position,
    pbest_fitness,
    gbest_position,
    gbest_fitness,
    history,
    rng,
    particles,
    iterations,
    epochs,
    complete=False,
):
    STATE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    state = {
        "iteration": iteration,
        "next_particle": next_particle,
        "position": position.tolist(),
        "velocity": velocity.tolist(),
        "pbest_position": pbest_position.tolist(),
        "pbest_fitness": pbest_fitness.tolist(),
        "gbest_position": (
            None
            if gbest_position is None
            else gbest_position.tolist()
        ),
        "gbest_fitness": float(gbest_fitness),
        "history": history,
        "rng_state": rng.bit_generator.state,
        "particles": particles,
        "iterations": iterations,
        "epochs": epochs,
        "lr_min": float(
            10.0 ** base.LR_LOG10_MIN
        ),
        "lr_max": float(
            10.0 ** base.LR_LOG10_MAX
        ),
        "tf_min": float(base.TF_MIN),
        "tf_max": float(base.TF_MAX),
        "complete": complete,
    }

    with open(
        STATE_FILE,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            state,
            f,
            indent=2,
        )


def load_state(
    particles,
    iterations,
    epochs,
):
    if not STATE_FILE.exists():
        return None

    with open(
        STATE_FILE,
        "r",
        encoding="utf-8",
    ) as f:
        state = json.load(f)

    expected = {
        "particles": particles,
        "iterations": iterations,
        "epochs": epochs,
    }

    for key, value in expected.items():
        if state[key] != value:
            raise RuntimeError(
                f"Resume configuration mismatch: "
                f"{key} was {state[key]}, "
                f"requested {value}."
            )

    return state


def run_resume_pso(
    particles,
    iterations,
    epochs,
):
    if "test" in str(
        base.TRAIN_FILE
    ).lower():
        raise RuntimeError(
            "Refusing to use a test file."
        )

    if not base.TRAIN_FILE.exists():
        raise FileNotFoundError(
            base.TRAIN_FILE
        )

    base.setup_seed(base.SEED)

    data = np.load(
        base.TRAIN_FILE
    )

    data_by_well = base.split_wells(
        data
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print(
        "Training source:",
        base.TRAIN_FILE,
    )
    print(
        "Outer F-12 test remains locked."
    )
    print()

    lower = np.array(
        [
            base.LR_LOG10_MIN,
            base.TF_MIN,
        ],
        dtype=float,
    )

    upper = np.array(
        [
            base.LR_LOG10_MAX,
            base.TF_MAX,
        ],
        dtype=float,
    )

    state = load_state(
        particles,
        iterations,
        epochs,
    )

    if state is None:
        print(
            "Starting NEW resumable Round 2."
        )

        rng = np.random.default_rng(
            base.SEED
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

        pbest_position = (
            position.copy()
        )

        pbest_fitness = np.full(
            particles,
            np.inf,
        )

        gbest_position = None
        gbest_fitness = np.inf

        history = []

        iteration = 0
        next_particle = 0

        save_state(
            iteration,
            next_particle,
            position,
            velocity,
            pbest_position,
            pbest_fitness,
            gbest_position,
            gbest_fitness,
            history,
            rng,
            particles,
            iterations,
            epochs,
        )

    else:
        if state.get(
            "complete",
            False,
        ):
            print(
                "Round 2 is already complete."
            )
            print(
                "Result:",
                RESULT_FILE,
            )
            return

        print(
            "RESUME state found."
        )

        print(
            "Continuing from iteration",
            state["iteration"] + 1,
            "particle",
            state["next_particle"] + 1,
        )

        rng = np.random.default_rng()

        rng.bit_generator.state = (
            state["rng_state"]
        )

        position = np.array(
            state["position"],
            dtype=float,
        )

        velocity = np.array(
            state["velocity"],
            dtype=float,
        )

        pbest_position = np.array(
            state["pbest_position"],
            dtype=float,
        )

        pbest_fitness = np.array(
            state["pbest_fitness"],
            dtype=float,
        )

        gbest_position = (
            None
            if state["gbest_position"]
            is None
            else np.array(
                state[
                    "gbest_position"
                ],
                dtype=float,
            )
        )

        gbest_fitness = float(
            state["gbest_fitness"]
        )

        history = state["history"]

        iteration = int(
            state["iteration"]
        )

        next_particle = int(
            state["next_particle"]
        )

    inertia = 0.7298
    cognitive = 1.49618
    social = 1.49618

    while iteration < iterations:

        print()
        print(
            f"===== PSO ITERATION "
            f"{iteration + 1}/"
            f"{iterations} ====="
        )

        for p in range(
            next_particle,
            particles,
        ):
            log10_lr = float(
                position[p, 0]
            )

            teacher_forcing = float(
                position[p, 1]
            )

            learning_rate = float(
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
            ) = base.candidate_fitness(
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
                "iteration": (
                    iteration + 1
                ),
                "particle": p + 1,
                "learning_rate": (
                    learning_rate
                ),
                "teacher_forcing": (
                    teacher_forcing
                ),
                "mean_inner_r2": float(
                    mean_r2
                ),
                "fold_r2": [
                    float(x)
                    for x in fold_scores
                ],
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

            if (
                fitness
                < gbest_fitness
            ):
                gbest_fitness = fitness

                gbest_position = (
                    position[p].copy()
                )

                print(
                    "*** New global best ***"
                )

            save_state(
                iteration,
                p + 1,
                position,
                velocity,
                pbest_position,
                pbest_fitness,
                gbest_position,
                gbest_fitness,
                history,
                rng,
                particles,
                iterations,
                epochs,
            )

            print(
                "Autosaved after particle",
                p + 1,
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

        iteration += 1
        next_particle = 0

        save_state(
            iteration,
            next_particle,
            position,
            velocity,
            pbest_position,
            pbest_fitness,
            gbest_position,
            gbest_fitness,
            history,
            rng,
            particles,
            iterations,
            epochs,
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

    results = {
        "best_learning_rate": (
            best_lr
        ),
        "best_teacher_forcing": (
            best_tf
        ),
        "best_mean_inner_r2": (
            best_mean_r2
        ),
        "particles": particles,
        "iterations": iterations,
        "epochs": epochs,
        "history": history,
    }

    RESULT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    save_state(
        iteration,
        0,
        position,
        velocity,
        pbest_position,
        pbest_fitness,
        gbest_position,
        gbest_fitness,
        history,
        rng,
        particles,
        iterations,
        epochs,
        complete=True,
    )

    print()
    print(
        "===== PSO ROUND 2 COMPLETE ====="
    )

    print(
        "Best learning rate   :",
        best_lr,
    )

    print(
        "Best teacher forcing :",
        best_tf,
    )

    print(
        "Best mean inner R2   :",
        best_mean_r2,
    )

    print(
        "Saved results        :",
        RESULT_FILE,
    )


def check_only():
    print(
        "Resume script check:"
    )

    print(
        "Training file :",
        base.TRAIN_FILE,
    )

    print(
        "LR range      :",
        10.0 ** base.LR_LOG10_MIN,
        "to",
        10.0 ** base.LR_LOG10_MAX,
    )

    print(
        "TF range      :",
        base.TF_MIN,
        "to",
        base.TF_MAX,
    )

    print(
        "State file    :",
        STATE_FILE,
    )

    print(
        "F-12 test is not loaded."
    )

    print(
        "CHECK PASSED"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check",
        action="store_true",
    )

    parser.add_argument(
        "--particles",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=250,
    )

    args = parser.parse_args()

    if args.check:
        check_only()
        return

    run_resume_pso(
        args.particles,
        args.iterations,
        args.epochs,
    )


if __name__ == "__main__":
    main()
