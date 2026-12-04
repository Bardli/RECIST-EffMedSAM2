"""Linux-only trace must not keep the dense labels alive or alter input data."""
import gc
import sys
import time

import numpy as np
import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc diagnostic")
def test_load_trace_does_not_retain_dense_label():
    from utils.load_trace import LoadTrace

    label = np.ones((2, 3, 4), dtype=np.uint16)
    trace = LoadTrace(time.monotonic())
    trace.mark("decoded", gt=label)
    del label
    gc.collect()
    trace.mark("released")
    first, last = trace.events
    assert first["dense_alive"] == {"gt": True}
    assert last["dense_alive"] == {"gt": False}
    assert first["arrays"]["gt"] == {"dtype": "uint16", "shape": [2, 3, 4], "nbytes": 48}
    assert last["seconds"] >= first["seconds"] >= 0 and last["rss_MiB"] > 0
