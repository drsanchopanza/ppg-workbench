"""Training dataset: a feature matrix and a target column.

Built from (PPG recording, reference value) pairs. The target is generic - any key of the
reference values (e.g. the cuff's ``sys`` or ``dia``). The cuff is the default reference for
the public workflow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ppgwb.features import FEATURE_KEYS, features_from_record
from ppgwb.labeling.pair import Pair
from ppgwb.models.shape import shape_vector
from ppgwb.standardize import to_record
from ppgwb.standardize.record import PPGRecord


@dataclass
class FeatureDataset:
    X: np.ndarray  # (n, d) features, may contain NaN (models impute)
    y: np.ndarray  # (n,) target
    t: np.ndarray  # (n,) recording time, Unix seconds (for time-aware CV)
    feature_names: list[str]
    target_name: str
    shapes: np.ndarray | None = None  # (n, 2*NPTS) shape vectors, if requested

    def __len__(self) -> int:
        return len(self.y)

    def drop_constant(self) -> FeatureDataset:
        """Drop features with zero variance (constant across the sample)."""
        keep = [j for j in range(self.X.shape[1]) if np.nanstd(self.X[:, j]) > 0]
        return FeatureDataset(
            self.X[:, keep],
            self.y,
            self.t,
            [self.feature_names[j] for j in keep],
            self.target_name,
            self.shapes,
        )

    @classmethod
    def from_pairs(
        cls, pairs: list[Pair], target: str = "sys", channel: int = 0, with_shape: bool = False
    ) -> FeatureDataset:
        names = list(FEATURE_KEYS)
        rows, ys, ts, shapes = [], [], [], []
        for p in pairs:
            if target not in p.reference.values:
                continue
            rec: PPGRecord = to_record(p.record)
            if with_shape:
                sv = shape_vector(rec.signal[channel], rec.fs)
                if sv is None:
                    continue
                shapes.append(sv)
            feats = features_from_record(rec, channel=channel)
            rows.append([feats.get(k, np.nan) for k in names])
            ys.append(p.reference.values[target])
            ts.append(rec.t0.timestamp())
        if not rows:
            raise ValueError("no usable pairs (target missing, or no valid shape)")
        return cls(
            np.array(rows, dtype=float),
            np.array(ys, dtype=float),
            np.array(ts, dtype=float),
            names,
            target,
            np.array(shapes) if with_shape else None,
        )
