"""Model architectures, training and evaluation. See docs/models.md.

A model learns to approximate a generic target column (the cuff reference by
default) from PPG features. See the Hilo workflow for how pairs are built.
"""

from ppgwb.models.baselines import ConstantRegressor, TopKRidge, feature_models
from ppgwb.models.dataset import FeatureDataset
from ppgwb.models.portable import FineTuneRidge, RidgeBaseModel
from ppgwb.models.validation import (
    blocked_cv_predict,
    blocked_time_splits,
    cv_predict,
    evaluate,
)

__all__ = [
    "ConstantRegressor",
    "FeatureDataset",
    "FineTuneRidge",
    "RidgeBaseModel",
    "TopKRidge",
    "blocked_cv_predict",
    "blocked_time_splits",
    "cv_predict",
    "evaluate",
    "feature_models",
]
