"""Scikit-learn preprocessing for the model inputs.

The transformer is only built here, never fitted on the full dataset: it must
be fitted inside the training folds during modelling to avoid data leakage.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.configuration import CATEGORICAL_INPUT_COLUMNS, NUMERIC_INPUT_COLUMNS


def build_preprocessing_transformer() -> ColumnTransformer:
    """Return the preprocessing transformer shared by every model.

    - numeric columns: median imputation, then standardisation,
    - categorical columns: most-frequent imputation, then one-hot encoding.
    """
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_INPUT_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_INPUT_COLUMNS),
        ]
    )
