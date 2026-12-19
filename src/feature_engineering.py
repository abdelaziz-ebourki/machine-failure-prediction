"""Feature engineering, target construction and train/test splitting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.configuration import (
    ENGINEERED_FEATURE_COLUMNS,
    FAILURE_MODE_COLUMNS,
    MECHANICAL_POWER_COLUMN,
    OVERSTRAIN_COLUMN,
    PROCESSED_DATA_DIRECTORY,
    RANDOM_SEED,
    RAW_INPUT_COLUMNS,
    TARGET_COLUMN,
    TEMPERATURE_DIFFERENCE_COLUMN,
    TEST_SIZE_FRACTION,
)


def engineer_machine_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add the three features that encode the documented physical failure mechanisms.

    - temperature difference drives heat dissipation failures,
    - mechanical power drives power failures,
    - overstrain (tool wear times torque) drives overstrain failures.
    """
    engineered_dataframe = dataframe.copy()
    engineered_dataframe[TEMPERATURE_DIFFERENCE_COLUMN] = (
        engineered_dataframe["process_temperature_celsius"]
        - engineered_dataframe["air_temperature_celsius"]
    ).round(2)
    engineered_dataframe[MECHANICAL_POWER_COLUMN] = (
        engineered_dataframe["torque_newton_meter"]
        * 2
        * np.pi
        * engineered_dataframe["rotational_speed_revolutions_per_minute"]
        / 60
    ).round(2)
    engineered_dataframe[OVERSTRAIN_COLUMN] = (
        engineered_dataframe["tool_wear_minutes"] * engineered_dataframe["torque_newton_meter"]
    ).round(2)
    return engineered_dataframe


def build_feature_matrix(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return the model inputs: six raw signals plus the three engineered features.

    The dataframe must already contain the engineered columns, i.e.
    engineer_machine_features must have been called first.
    """
    return dataframe[RAW_INPUT_COLUMNS + ENGINEERED_FEATURE_COLUMNS].copy()


def build_binary_failure_target(dataframe: pd.DataFrame) -> pd.Series:
    """Return the primary target: whether the machine failed."""
    return dataframe[TARGET_COLUMN].astype(int)


def build_failure_mode_targets(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return the secondary multi-label targets: the five failure modes."""
    return dataframe[FAILURE_MODE_COLUMNS].astype(int)


def split_train_test_data(
    features: pd.DataFrame,
    binary_target: pd.Series,
    failure_mode_targets: pd.DataFrame,
) -> dict:
    """Split features and targets into stratified train/test sets.

    Stratification uses the binary failure target so the rare failure rate is
    preserved in both sets. Returns a dictionary with one entry per split.
    """
    (
        features_train,
        features_test,
        failure_target_train,
        failure_target_test,
        failure_mode_targets_train,
        failure_mode_targets_test,
    ) = train_test_split(
        features,
        binary_target,
        failure_mode_targets,
        test_size=TEST_SIZE_FRACTION,
        random_state=RANDOM_SEED,
        stratify=binary_target,
    )
    return {
        "features_train": features_train,
        "features_test": features_test,
        "failure_target_train": failure_target_train,
        "failure_target_test": failure_target_test,
        "failure_mode_targets_train": failure_mode_targets_train,
        "failure_mode_targets_test": failure_mode_targets_test,
    }


def save_processed_splits(
    split_dictionary: dict,
    output_directory=PROCESSED_DATA_DIRECTORY,
) -> None:
    """Write every split element to its own CSV file in the processed data directory."""
    output_directory.mkdir(parents=True, exist_ok=True)
    for split_name, split_dataframe in split_dictionary.items():
        split_dataframe.to_csv(output_directory / f"{split_name}.csv", index=False)
