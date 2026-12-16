import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


WELL_NAME = "NO 15/9-F-12 H"

PAST_LEN = 60
PRED_LEN = 30

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

TRAIN_STRIDE = 1
EVAL_STRIDE = 30

TARGET_COL = "BORE_OIL_VOL"
PHYSICS_COLS = [
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
]

DATA_FILE = Path("data") / "Volve production data.xlsx"
OUTPUT_DIR = Path("data")


def build_windows(
    data_scaled,
    target_start_min,
    target_start_max,
    stride,
):
    samples = []

    first_target_start = max(PAST_LEN, target_start_min)
    last_target_start = target_start_max - PRED_LEN

    for target_start in range(
        first_target_start,
        last_target_start + 1,
        stride,
    ):
        history_start = target_start - PAST_LEN
        target_end = target_start + PRED_LEN

        history = data_scaled[
            history_start:target_start
        ]

        future_target = data_scaled[
            target_start:target_end,
            0
        ]

        # Use only physics values available at forecast origin.
        last_known_physics = data_scaled[
            target_start - 1,
            1:
        ]

        future_physics = np.repeat(
            last_known_physics.reshape(1, -1),
            PRED_LEN,
            axis=0,
        )

        sample = np.zeros(
            (PAST_LEN + PRED_LEN, 3),
            dtype=np.float32,
        )

        sample[:PAST_LEN, :] = history

        sample[
            PAST_LEN:,
            0
        ] = future_target

        sample[
            PAST_LEN:,
            1:
        ] = future_physics

        samples.append(sample)

    if not samples:
        return np.empty(
            (0, PAST_LEN + PRED_LEN, 3),
            dtype=np.float32,
        )

    return np.stack(samples).astype(np.float32)


def main():
    print("=" * 80)
    print("F-12 FAIR PAPF DATA PREPARATION")
    print("=" * 80)

    df = pd.read_excel(
        DATA_FILE,
        sheet_name=0,
        header=0,
    )

    well = df[
        df["WELL_BORE_CODE"] == WELL_NAME
    ].copy()

    if "DATEPRD" in well.columns:
        well["DATEPRD"] = pd.to_datetime(
            well["DATEPRD"],
            errors="coerce",
        )
        well = well.sort_values("DATEPRD")

    required_cols = [
        TARGET_COL,
        *PHYSICS_COLS,
    ]

    well_data = well[
        required_cols
    ].copy()

    # Match the original PAPF missing-value treatment.
    well_data = well_data.fillna(0)

    raw_values = well_data.to_numpy(
        dtype=np.float64
    )

    nonzero_oil = np.flatnonzero(
        raw_values[:, 0] != 0
    )

    if len(nonzero_oil) == 0:
        raise RuntimeError(
            "No non-zero oil production was found."
        )

    first_production_index = int(
        nonzero_oil[0]
    )

    raw_values = raw_values[
        first_production_index:
    ]

    well = well.iloc[
        first_production_index:
    ].reset_index(drop=True)

    n_rows = len(raw_values)

    train_end = int(
        n_rows * TRAIN_RATIO
    )

    val_end = int(
        n_rows * (
            TRAIN_RATIO + VAL_RATIO
        )
    )

    if train_end <= PAST_LEN + PRED_LEN:
        raise RuntimeError(
            "Training region is too short."
        )

    # Fit scaling only on the training period.
    scaler = StandardScaler()

    scaler.fit(
        raw_values[:train_end]
    )

    data_scaled = scaler.transform(
        raw_values
    )

    train_samples = build_windows(
        data_scaled=data_scaled,
        target_start_min=PAST_LEN,
        target_start_max=train_end,
        stride=TRAIN_STRIDE,
    )

    val_samples = build_windows(
        data_scaled=data_scaled,
        target_start_min=train_end,
        target_start_max=val_end,
        stride=EVAL_STRIDE,
    )

    test_samples = build_windows(
        data_scaled=data_scaled,
        target_start_min=val_end,
        target_start_max=n_rows,
        stride=EVAL_STRIDE,
    )

    np.save(
        OUTPUT_DIR / "f12_fair_train.npy",
        train_samples,
    )

    np.save(
        OUTPUT_DIR / "f12_fair_val.npy",
        val_samples,
    )

    np.save(
        OUTPUT_DIR / "f12_fair_test.npy",
        test_samples,
    )

    joblib.dump(
        scaler,
        OUTPUT_DIR / "f12_fair_scaler.joblib",
    )

    metadata = {
        "well": WELL_NAME,
        "past_len": PAST_LEN,
        "pred_len": PRED_LEN,
        "variables": required_cols,
        "total_rows": n_rows,
        "train_end": train_end,
        "val_end": val_end,
        "test_rows": n_rows - val_end,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "train_stride": TRAIN_STRIDE,
        "evaluation_stride": EVAL_STRIDE,
        "scaler_fit": "training period only",
        "future_physics": (
            "Last observed AVG_CHOKE_SIZE_P "
            "and AVG_WHP_P repeated for "
            "the 30-day forecast horizon"
        ),
        "future_leakage": False,
    }

    if "DATEPRD" in well.columns:
        metadata["date_start"] = str(
            well["DATEPRD"].iloc[0]
        )
        metadata["date_end"] = str(
            well["DATEPRD"].iloc[-1]
        )

    with open(
        OUTPUT_DIR / "f12_fair_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    print(f"Well              : {WELL_NAME}")
    print(f"Rows used         : {n_rows}")
    print(
        f"Train rows        : {train_end}"
    )
    print(
        f"Validation rows   : "
        f"{val_end - train_end}"
    )
    print(
        f"Test rows         : "
        f"{n_rows - val_end}"
    )

    print()
    print(
        f"Train shape       : "
        f"{train_samples.shape}"
    )
    print(
        f"Validation shape  : "
        f"{val_samples.shape}"
    )
    print(
        f"Test shape        : "
        f"{test_samples.shape}"
    )

    print()
    print(
        "Input history     : 60 days"
    )
    print(
        "Forecast horizon  : 30 days"
    )
    print(
        "Physics inputs    : "
        "Choke + WHP"
    )
    print(
        "Future physics    : "
        "Last observed values only"
    )
    print(
        "Future leakage    : NO"
    )

    print()
    print("Files created:")
    print(
        "  data/f12_fair_train.npy"
    )
    print(
        "  data/f12_fair_val.npy"
    )
    print(
        "  data/f12_fair_test.npy"
    )
    print(
        "  data/f12_fair_scaler.joblib"
    )
    print(
        "  data/f12_fair_metadata.json"
    )


if __name__ == "__main__":
    main()