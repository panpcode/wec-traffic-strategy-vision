import numpy as np
from wectraffic.frame_reader import read_frames, DuplicateFilter, LatencyStats
from wectraffic.tracker import Tracker, Detection


def img(seed):
    return np.random.default_rng(seed).integers(0, 255, (360, 640, 3), dtype=np.uint8)


def test_duplicates_skipped_and_dt_spans_gap():
    a, b = img(1), img(2)
    src = [(0.0, a), (1 / 30, a.copy()), (2 / 30, b), (3 / 30, b.copy()), (4 / 30, b.copy()), (5 / 30, img(3))]
    fr = list(read_frames(src, DuplicateFilter()))
    assert [f.frame_idx for f in fr] == [0, 2, 5]
    assert [f.skipped_dupes for f in fr] == [0, 1, 2]
    assert abs(fr[1].delta_t_s - 2 / 30) < 1e-9
    assert abs(fr[2].delta_t_s - 3 / 30) < 1e-9
    assert fr[0].delta_t_s == 0.0


def test_non_monotonic_timestamp_dropped():
    fr = list(read_frames([(1.0, img(1)), (0.9, img(2)), (1.1, img(3))]))
    assert [f.frame_idx for f in fr] == [0, 2]
    assert all(f.delta_t_s >= 0 for f in fr)


def test_latency_stats():
    s = LatencyStats()
    for v in range(1, 101):
        s.add(v)
    assert abs(s.pct(50) - 50.5) < 1e-9 and 95 <= s.pct(95) <= 96


def test_tracker_keeps_id_and_estimates_closing_from_real_dt():
    tr = Tracker(focal_px=960.0)
    d, tid, est = 80.0, None, None
    for k in range(120):
        d -= 6.0 * (2 / 30)       # frames arrive every 2/30 s (duplicates skipped)
        w = 960 * 2 / d
        cx = 960
        t = tr.step([Detection((cx - w / 2, 500, cx + w / 2, 500 + w * .5), 0.9)], 2 / 30)
        assert len(t) == 1
        tid = tid or t[0].track_id
        assert t[0].track_id == tid
        est = t[0].est
    assert abs(est.closing_mps - 6.0) < 0.6


def test_class_cue_ignores_det_conf_and_saturated_cues():
    tr = Tracker(960.0)
    for _ in range(10):
        t = tr.step([Detection((900, 500, 1000, 550), 0.99, "hypercar", 0.8, "headlight", True)], 0.033)[0]
    assert t.votes.label == "unknown"        # saturated cue -> no vote, despite 0.99 detector conf
    for _ in range(10):
        t = tr.step([Detection((900, 500, 1000, 550), 0.30, "lmgt3", 0.8, "number_panel", False)], 0.033)[0]
    assert t.votes.label == "lmgt3"          # low det_conf doesn't matter for class


def test_track_dies_after_max_misses():
    tr = Tracker(960.0, max_misses=2)
    tr.step([Detection((900, 500, 1000, 550), 0.9)], 0.033)
    for _ in range(4):
        tr.step([], 0.033)
    assert tr.tracks == {}
