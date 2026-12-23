# Data dictionary - AI4I 2020 machine failure dataset

Source: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository, Matzka 2020), stored untouched in `raw-data/ai4i2020.csv` (10,000 rows, 14 columns, CC BY 4.0). The raw file keeps the original short column names and Kelvin temperatures; `src/data_loading.py` renames the columns and converts the temperatures to Celsius when loading.

## Raw columns

| Raw name | Project name | Unit | Type | Role | Notes |
|---|---|---|---|---|---|
| UDI | unique_identifier | - | integer | identifier | Row id, unique. Excluded from the model inputs. |
| Product ID | product_identifier | - | string | identifier | e.g. `M14860`. Excluded from the model inputs. |
| Type | machine_type | - | category (L, M, H) | input (categorical) | Product quality variant. |
| Air temperature [K] | air_temperature_celsius | °C | float | input | Converted at load: K - 273.15. |
| Process temperature [K] | process_temperature_celsius | °C | float | input | Converted at load: K - 273.15. |
| Rotational speed [rpm] | rotational_speed_revolutions_per_minute | rev/min | integer | input | |
| Torque [Nm] | torque_newton_meter | N·m | float | input | |
| Tool wear [min] | tool_wear_minutes | min | integer | input | |
| Machine failure | machine_failure | 0/1 | integer | target (binary) | Primary task. |
| TWF | tool_wear_failure | 0/1 | integer | failure mode target | Never an input (leakage). |
| HDF | heat_dissipation_failure | 0/1 | integer | failure mode target | Never an input (leakage). |
| PWF | power_failure | 0/1 | integer | failure mode target | Never an input (leakage). |
| OSF | overstrain_failure | 0/1 | integer | failure mode target | Never an input (leakage). |
| RNF | random_failure | 0/1 | integer | failure mode target | Never an input (leakage); random by design. |

## Derived features (`src/feature_engineering.py`)

| Project name | Formula | Unit | Mechanism |
|---|---|---|---|
| temperature_difference_celsius | process - air temperature | °C | Heat dissipation (HDF) |
| mechanical_power_watts | torque x 2 x pi x speed / 60 | W | Power (PWF) |
| overstrain_minute_newton_meter | tool wear x torque | min·N·m | Overstrain (OSF) |

## Targets

- Primary (binary classification): `machine_failure`.
- Secondary (multi-label classification): the five failure-mode flags (`tool_wear_failure`, `heat_dissipation_failure`, `power_failure`, `overstrain_failure`, `random_failure`).

## Dataset facts

- 10,000 rows, no missing values, no duplicated rows.
- 339 failures (3.39%): strongly imbalanced binary target.
- Mode flags: HDF 115, OSF 98, PWF 95, TWF 46, RNF 19 (373 flags for 339 failures).
- Synthetic data: results show that the method works, not the exact performance on a real factory floor.
