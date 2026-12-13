import asyncio

import numpy as np

from ppgwb.recording.paired_session import one_pair
from tests.test_hilo_band import FakeBand, build_packets
from tests.test_hilo_cuff import FakeCuff


def test_one_pair_runs_band_and_cuff_concurrently():
    pkts = build_packets(
        1_800_000_000, np.arange(3000), extra_measurements=[(1_800_000_000, -np.arange(3000))]
    )
    band = FakeBand(trigger_result=pkts)
    res = asyncio.run(one_pair(band, FakeCuff(), part=2))
    assert len(res.recordings) == 1 and res.recordings[0].samples.shape == (2, 3000)
    assert res.recordings[0].meta["source"] == "paired"
    assert len(res.references) == 1 and res.references[0].values["sys"] == 120.0
