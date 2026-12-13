"""Train and cross-validate the default feature models on a dataset."""

from __future__ import annotations

from ppgwb.models.baselines import feature_models
from ppgwb.models.dataset import FeatureDataset
from ppgwb.models.validation import blocked_cv_predict, cv_predict, evaluate


def cross_validate(
    ds: FeatureDataset, n_blocks: int = 5, loo: bool = False, include_mlp: bool = False
) -> dict[str, dict]:
    """Evaluate the default feature models on ``ds`` with time-blocked CV (and optionally LOO).

    Returns ``{model_name: {"blocks": metrics, "loo": metrics?}}`` where metrics are from
    :func:`ppgwb.models.evaluate`. ``include_mlp`` adds the (slow) MLP experiment.
    """
    from sklearn.model_selection import LeaveOneOut

    hr_index = ds.feature_names.index("hr_mean") if "hr_mean" in ds.feature_names else None
    gate_index = ds.feature_names.index("quality") if "quality" in ds.feature_names else None
    results: dict[str, dict] = {}
    for name, model in feature_models(hr_index, gate_index, include_mlp=include_mlp).items():
        entry = {"blocks": evaluate(blocked_cv_predict(model, ds.X, ds.y, ds.t, n_blocks), ds.y)}
        if loo:
            entry["loo"] = evaluate(cv_predict(model, ds.X, ds.y, LeaveOneOut()), ds.y)
        results[name] = entry
    return results
