"""Project-wide constants, column names and paths for machine failure prediction."""

from pathlib import Path

PROJECT_ROOT_DIRECTORY = Path(__file__).resolve().parent.parent

RAW_DATA_FILE_PATH = PROJECT_ROOT_DIRECTORY / "raw-data" / "ai4i2020.csv"
PROCESSED_DATA_DIRECTORY = PROJECT_ROOT_DIRECTORY / "data" / "processed"
REPORTS_FIGURES_DIRECTORY = PROJECT_ROOT_DIRECTORY / "reports" / "figures"

RANDOM_SEED = 42
TEST_SIZE_FRACTION = 0.2  # 20% for Test

# Strata smaller than this are merged before the train/test stratification.
MINIMUM_STRATUM_SIZE = 5

# The raw file stores temperatures in Kelvin; the project works in Celsius.
KELVIN_TO_CELSIUS_OFFSET = 273.15

# The dataset documentation uses short column names; the project uses verbose ones.
RAW_COLUMN_NAMES_TO_VERBOSE_NAMES = {
    "UDI": "unique_identifier",
    "Product ID": "product_identifier",
    "Type": "machine_type",
    "Air temperature [K]": "air_temperature_celsius",
    "Process temperature [K]": "process_temperature_celsius",
    "Rotational speed [rpm]": "rotational_speed_revolutions_per_minute",
    "Torque [Nm]": "torque_newton_meter",
    "Tool wear [min]": "tool_wear_minutes",
    "Machine failure": "machine_failure",
    "TWF": "tool_wear_failure",
    "HDF": "heat_dissipation_failure",
    "PWF": "power_failure",
    "OSF": "overstrain_failure",
    "RNF": "random_failure",
}

IDENTIFIER_COLUMNS = ["unique_identifier", "product_identifier"]

TARGET_COLUMN = "machine_failure"

FAILURE_MODE_COLUMNS = [
    "tool_wear_failure",
    "heat_dissipation_failure",
    "power_failure",
    "overstrain_failure",
    "random_failure",
]

MACHINE_TYPE_COLUMN = "machine_type"

NUMERIC_SENSOR_COLUMNS = [
    "air_temperature_celsius",
    "process_temperature_celsius",
    "rotational_speed_revolutions_per_minute",
    "torque_newton_meter",
    "tool_wear_minutes",
]

TEMPERATURE_COLUMNS = ["air_temperature_celsius", "process_temperature_celsius"]

# The six raw model inputs: five numeric sensors plus the machine type.
RAW_INPUT_COLUMNS = NUMERIC_SENSOR_COLUMNS + [MACHINE_TYPE_COLUMN]

# Engineered features that encode the documented physical failure mechanisms.
TEMPERATURE_DIFFERENCE_COLUMN = "temperature_difference_celsius"
MECHANICAL_POWER_COLUMN = "mechanical_power_watts"
OVERSTRAIN_COLUMN = "overstrain_minute_newton_meter"

ENGINEERED_FEATURE_COLUMNS = [
    TEMPERATURE_DIFFERENCE_COLUMN,
    MECHANICAL_POWER_COLUMN,
    OVERSTRAIN_COLUMN,
]

# Column groups consumed by the preprocessing transformer.
NUMERIC_INPUT_COLUMNS = NUMERIC_SENSOR_COLUMNS + ENGINEERED_FEATURE_COLUMNS
CATEGORICAL_INPUT_COLUMNS = [MACHINE_TYPE_COLUMN]
