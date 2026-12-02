"""Scan-level resource use over the union of recorded model phases."""
from bisect import bisect_left, bisect_right
from math import isfinite
from typing import Any

FIELDS = ("model_run_time", "model_run_time_peak_RAM", "model_run_time_AUC_RAM")
REQUIRED = ("model_loading_time", "image_preprocessing_time", "model_inference_time")
KEEP = (*REQUIRED, "postprocessing_time")


def derive(record: dict[str, Any]) -> dict[str, float]:
    """Return seconds, observed process-tree RSS peak (MiB), and RSS area (MiB·s)."""
    spans = record["phase_spans"]
    if not all(spans.get(key) for key in REQUIRED):
        raise ValueError("missing required phase spans")
    expects_post = (
        record.get("postprocess") == "moving_centroid"
        or record.get("timings", {}).get("postprocessing_time_s", 0) > 0
    )
    if expects_post and not spans.get("postprocessing_time"):
        raise ValueError("missing postprocessing span")

    intervals: list[list[float]] = []
    for lo, hi in sorted(span for key in KEEP for span in spans.get(key, [])):
        if not isfinite(lo) or not isfinite(hi) or hi < lo:
            raise ValueError("invalid phase endpoints")
        if hi == lo:
            continue
        if intervals and lo <= intervals[-1][1]:
            intervals[-1][1] = max(hi, intervals[-1][1])
        else:
            intervals.append([lo, hi])
    if not intervals:
        raise ValueError("empty model-run interval")

    times = record["samples"]["seconds"]
    rss = record["samples"]["ram_mb"]
    if (len(times) != len(rss) or len(times) < 2
            or not all(isfinite(t) for t in times)
            or not all(isfinite(v) and v >= 0 for v in rss)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("bad RSS samples")
    if times[0] > intervals[0][0] or times[-1] < intervals[-1][1]:
        raise ValueError("RSS samples do not bracket model-run intervals")

    def interpolate(x: float) -> float:
        j = bisect_left(times, x)
        if times[j] == x:
            return rss[j]
        fraction = (x - times[j - 1]) / (times[j] - times[j - 1])
        return rss[j - 1] + fraction * (rss[j] - rss[j - 1])

    peak = None
    area = 0.0
    for lo, hi in intervals:
        start, stop = bisect_left(times, lo), bisect_right(times, hi)
        if start < stop:
            local_peak = max(rss[start:stop])
            peak = local_peak if peak is None else max(peak, local_peak)
        # Interpolate endpoints for area only; never integrate across a dropped gap.
        previous_t, previous_rss = lo, interpolate(lo)
        for i in range(start, stop):
            area += (times[i] - previous_t) * (rss[i] + previous_rss) * 0.5
            previous_t, previous_rss = times[i], rss[i]
        area += (hi - previous_t) * (interpolate(hi) + previous_rss) * 0.5
    if peak is None:
        raise ValueError("no measured RSS sample inside model-run intervals")

    return dict(zip(FIELDS, (
        round(sum(hi - lo for lo, hi in intervals), 6), round(peak, 3), round(area, 3)
    )))
