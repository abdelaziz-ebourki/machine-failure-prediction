"""Loading and validation of the raw AI4I 2020 machine failure dataset."""

import pandas as pd

from src.configuration import (
    FAILURE_MODE_COLUMNS,
    IDENTIFIER_COLUMNS,
    KELVIN_TO_CELSIUS_OFFSET,
    RAW_COLUMN_NAMES_TO_VERBOSE_NAMES,
    RAW_DATA_FILE_PATH,
    TARGET_COLUMN,
    TEMPERATURE_COLUMNS,
)


def load_raw_machine_data(file_path=RAW_DATA_FILE_PATH) -> pd.DataFrame:
    """Load the raw CSV, rename its columns to the verbose project names and convert
    the temperatures from Kelvin (raw unit) to Celsius.

    The raw file is only read, never modified.
    """
    raw_dataframe = pd.read_csv(file_path)
    dataframe = raw_dataframe.rename(columns=RAW_COLUMN_NAMES_TO_VERBOSE_NAMES)
    for temperature_column in TEMPERATURE_COLUMNS:
        dataframe[temperature_column] = (
            dataframe[temperature_column] - KELVIN_TO_CELSIUS_OFFSET
        ).round(2)
    return dataframe


def validate_machine_data(dataframe: pd.DataFrame) -> None:
    """Check the basic integrity of the dataset and raise ValueError on any problem."""
    expected_columns = set(RAW_COLUMN_NAMES_TO_VERBOSE_NAMES.values())
    missing_columns = expected_columns - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

    if dataframe.isna().any().any():
        raise ValueError("The dataset contains missing values.")

    if dataframe.drop(columns=IDENTIFIER_COLUMNS).duplicated().any():
        raise ValueError("The dataset contains duplicated rows (ignoring identifiers).")

    unique_identifier_column = IDENTIFIER_COLUMNS[0]
    if not dataframe[unique_identifier_column].is_unique:
        raise ValueError(f"The {unique_identifier_column} column is not unique.")

    binary_columns = [TARGET_COLUMN] + FAILURE_MODE_COLUMNS
    for column_name in binary_columns:
        if not dataframe[column_name].isin([0, 1]).all():
            raise ValueError(f"The column {column_name} is not binary (0/1).")
