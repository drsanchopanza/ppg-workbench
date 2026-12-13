import numpy as np
import pytest


@pytest.fixture
def synthetic_ppg():
    """30 s, 100 Hz, ~72 /min pulse-like signal with peaks pointing up."""
    fs, hr = 100.0, 72.0
    t = np.arange(int(30 * fs)) / fs
    phase = (t * hr / 60.0) % 1.0
    wave = np.exp(-((phase - 0.25) ** 2) / 0.008) + 0.4 * np.exp(-((phase - 0.55) ** 2) / 0.01)
    rng = np.random.default_rng(0)
    return wave + 0.01 * rng.standard_normal(len(t)) + 0.1 * t / t[-1], fs, hr
