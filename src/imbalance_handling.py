"""Data-level strategies for handling the imbalanced failure target.

Every strategy is applied to the training split only: the test split stays
untouched so that it keeps the real failure rate. Class weights are excluded on
purpose: they are a model parameter, not a data transformation.
"""

import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from src.configuration import MACHINE_TYPE_COLUMN, RANDOM_SEED


def encode_machine_type_as_codes(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Replace the categorical machine type by integer codes.

    Returns the encoded features and the mapping from code back to category.
    """
    encoded_features = features.copy()
    machine_type_categories = sorted(encoded_features[MACHINE_TYPE_COLUMN].unique())
    code_by_category = {
        category: code for code, category in enumerate(machine_type_categories)
    }
    category_by_code = {code: category for category, code in code_by_category.items()}
    encoded_features[MACHINE_TYPE_COLUMN] = encoded_features[MACHINE_TYPE_COLUMN].map(
        code_by_category
    )
    return encoded_features, category_by_code


def decode_machine_type(
    encoded_features: pd.DataFrame, category_by_code: dict
) -> pd.DataFrame:
    """Restore the machine type category from its integer code."""
    decoded_features = encoded_features.copy()
    decoded_features[MACHINE_TYPE_COLUMN] = (
        decoded_features[MACHINE_TYPE_COLUMN].round().astype(int).map(category_by_code)
    )
    return decoded_features


def apply_random_oversampling(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Duplicate random minority rows until both classes have the same size."""
    sampler = RandomOverSampler(random_state=RANDOM_SEED)
    return sampler.fit_resample(features, target)


def build_smotenc_sampler(encoded_features: pd.DataFrame) -> SMOTENC:
    """Return a SMOTENC sampler that keeps the machine type categorical."""
    categorical_feature_indices = [
        encoded_features.columns.get_loc(MACHINE_TYPE_COLUMN)
    ]
    return SMOTENC(
        categorical_features=categorical_feature_indices,
        random_state=RANDOM_SEED,
    )


def apply_smote(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Create synthetic minority rows with SMOTE.

    SMOTENC is used so that the machine type stays a real category instead of
    being interpolated like a numeric value.
    """
    encoded_features, category_by_code = encode_machine_type_as_codes(features)
    sampler = build_smotenc_sampler(encoded_features)
    resampled_features, resampled_target = sampler.fit_resample(encoded_features, target)
    return decode_machine_type(resampled_features, category_by_code), resampled_target


def apply_smotetomek(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Oversample with SMOTE, then remove overlapping points with Tomek links.

    The SMOTE step is a SMOTENC, for the same machine-type reason as above.
    """
    encoded_features, category_by_code = encode_machine_type_as_codes(features)
    sampler = SMOTETomek(
        smote=build_smotenc_sampler(encoded_features),
        random_state=RANDOM_SEED,
    )
    resampled_features, resampled_target = sampler.fit_resample(encoded_features, target)
    return decode_machine_type(resampled_features, category_by_code), resampled_target


def apply_random_undersampling(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Drop random majority rows until both classes have the same size."""
    sampler = RandomUnderSampler(random_state=RANDOM_SEED)
    return sampler.fit_resample(features, target)


IMBALANCE_STRATEGIES = {
    "random_oversampling": apply_random_oversampling,
    "smote": apply_smote,
    "smote_tomek": apply_smotetomek,
    "random_undersampling": apply_random_undersampling,
}


def apply_all_imbalance_strategies(
    features: pd.DataFrame, target: pd.Series
) -> dict:
    """Apply every strategy and return the variants as {name: (features, target)}."""
    return {
        strategy_name: strategy(features, target)
        for strategy_name, strategy in IMBALANCE_STRATEGIES.items()
    }
