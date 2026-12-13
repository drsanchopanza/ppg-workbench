import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ppgwb.devices.base import RawRecording
from ppgwb.report import SECTIONS, build_report


def _pulse_recording(t0=1_800_000_000, seconds=30, fs=100.0, hr=66):
    t = np.arange(int(seconds * fs)) / fs
    phase = (t * hr / 60) % 1.0
    wave = np.exp(-(((phase - 0.25) / 0.08) ** 2)) + 0.4 * np.exp(-(((phase - 0.55) / 0.1) ** 2))
    samples = (-(wave * 30000) - 100000).astype(np.int32)  # band polarity: pulse down
    return RawRecording(
        device="hilo_band",
        t0_unix=t0,
        fs=fs,
        samples=samples,
        record_id=f"hilo_band:stored:{t0}",
        meta={"complete": True},
    )


def test_report_has_cover_plus_one_page_per_recording(tmp_path):
    recs = [_pulse_recording(1_800_000_000 + 600 * k) for k in range(2)]
    out = build_report(tmp_path / "r.pdf", sections=["recordings"], recordings=recs)
    assert out.exists() and out.stat().st_size > 10_000
    data = out.read_bytes()
    assert data.count(b"/Type /Page") - data.count(b"/Type /Pages") == 3


def test_report_without_recordings_still_renders(tmp_path):
    out = build_report(tmp_path / "r.pdf", sections=["recordings"], recordings=[])
    assert out.exists()


def test_unknown_section_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown section"):
        build_report(tmp_path / "r.pdf", sections=["nope"])
    assert "recordings" in SECTIONS


class _FakeSource:
    """Synthetic model source: residual depends linearly on hr_mean."""

    label = "synthetic"

    def training_set(self, subject, target):
        from ppgwb.features import FEATURE_KEYS
        from ppgwb.report.sections.models import TrainingSet

        rng = np.random.default_rng(0)
        n, d = 30, len(FEATURE_KEYS)
        X = rng.normal(size=(n, d))
        y = 2.0 * X[:, list(FEATURE_KEYS).index("hr_mean")] + rng.normal(scale=0.5, size=n)
        return TrainingSet(
            X, y, np.arange(n) * 600.0, list(FEATURE_KEYS), 120.0, 121.0, "test reference"
        )


def test_models_section_with_pluggable_source(tmp_path):
    out = build_report(
        tmp_path / "m.pdf",
        sections=["models"],
        recordings=[_pulse_recording()],
        model_source=_FakeSource(),
        prior=False,
    )
    data = out.read_bytes()
    assert data.count(b"/Type /Page") - data.count(b"/Type /Pages") == 2


def test_model_rows_add_offset_and_carry_cv_error():
    from ppgwb.report.sections.models import _rows, _subject_features

    src = _FakeSource()
    ts = src.training_set(None, "sys")
    x = _subject_features(_pulse_recording(), ts.feature_names)
    rows = _rows(ts, x, "sys", n_blocks=5, use_prior=False)
    assert {r.name for r in rows} >= {"mean", "random-forest", "krr(rbf)"}
    mean_row = next(r for r in rows if r.name == "mean")
    assert abs(mean_row.prediction - (120.0 + ts.y_resid.mean())) < 1e-6  # offset added back
    assert all(r.cv_mae >= 0 for r in rows)


def test_too_few_pairs_shows_only_the_prior():
    from ppgwb.features import FEATURE_KEYS
    from ppgwb.models.portable import default_base_path
    from ppgwb.report.sections.models import MIN_TRAIN_PAIRS, TrainingSet, _rows

    if not default_base_path("sys").exists():
        pytest.skip("no base prior ships with this build")
    n, d = MIN_TRAIN_PAIRS - 4, len(FEATURE_KEYS)
    rng = np.random.default_rng(1)
    ts = TrainingSet(
        rng.normal(size=(n, d)),
        rng.normal(size=n),
        np.arange(n) * 600.0,
        list(FEATURE_KEYS),
        120.0,
        None,
    )
    rows = _rows(ts, rng.normal(size=(1, d)), "sys", n_blocks=5, use_prior=True)
    assert [r.name for r in rows] == ["prior (B)"] and rows[0].error_kind == "fixed"
    assert any("training pairs" in note for note in ts.notes)


def test_prior_and_finetuned_prior_rows_with_enough_pairs():
    from ppgwb.models.portable import default_base_path
    from ppgwb.report.sections.models import _rows, _subject_features

    if not default_base_path("sys").exists():
        pytest.skip("no base prior ships with this build")
    ts = _FakeSource().training_set(None, "sys")
    x = _subject_features(_pulse_recording(), ts.feature_names)
    rows = {r.name: r for r in _rows(ts, x, "sys", n_blocks=5, use_prior=True)}
    assert rows["prior (B)"].error_kind == "fixed"
    assert rows["prior+ft a=10"].error_kind == "cv" and rows["prior+ft a=10"].prior


def test_predictions_section_applies_a_saved_model_set(tmp_path):
    from ppgwb.models.fitted import FittedModelSet
    from ppgwb.report import DEFAULT_SECTIONS

    class Const:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)

    from ppgwb.features import FEATURE_KEYS

    ms = FittedModelSet(
        list(FEATURE_KEYS),
        {"sys": {"a": Const(5.0)}, "dia": {"a": Const(2.0)}},
        {"sys": {"a": 4.0}, "dia": {"a": 3.0}},
        [(0.0, {"sys": 120, "dia": 80})],
    )
    out = build_report(
        tmp_path / "p.pdf", sections=["predictions"], recordings=[_pulse_recording()], model_set=ms
    )
    data = out.read_bytes()
    assert data.count(b"/Type /Page") - data.count(b"/Type /Pages") == 2
    assert DEFAULT_SECTIONS == ["recordings", "predictions"]


def test_predictions_compare_with_paired_cuff_reading(tmp_path):
    from ppgwb.devices.base import ReferenceValue
    from ppgwb.io import RawStore
    from ppgwb.report.sections.predictions import _default_model_set, paired_reference

    raw = _pulse_recording()
    with RawStore(tmp_path / "s.sqlite") as store:
        store.add([raw])
        store.add_references(
            [
                ReferenceValue(
                    "hilo_cuff",
                    raw.t0_unix + 30,
                    {"sys": 150.0, "dia": 95.0},
                    {"ok": True, "tag": "check"},
                ),
                ReferenceValue(
                    "hilo_cuff", raw.t0_unix - 86400, {"sys": 120.0, "dia": 80.0}, {"ok": True}
                ),
                ReferenceValue(
                    "hilo_cuff", raw.t0_unix + 3600, {"sys": 124.0, "dia": 82.0}, {"ok": True}
                ),
            ]
        )
        ref = paired_reference(store, raw)
        assert ref is not None and ref["values"]["sys"] == 150.0  # within 2 min
        try:
            ms = _default_model_set(store, ("check",), ref["t_unix"])
        except ValueError:
            pytest.skip("no base prior ships with this build")
        assert ms.offset_at(raw.t0_unix, "sys") == 122.0  # compared reading not in offset
        out = build_report(
            tmp_path / "r.pdf", store=store, sections=["predictions"], recordings=[raw]
        )
    data = out.read_bytes()
    assert data.count(b"/Type /Page") - data.count(b"/Type /Pages") == 2
