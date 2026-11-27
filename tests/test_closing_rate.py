import math, random
from wectraffic.closing_rate import (RangeKalman, distance_from_width, distance_sigma, focal_px_from_hfov)

F = focal_px_from_hfov(1920, 90.0)  # = 960 px


def test_focal_from_hfov():
    assert F == 960.0 or abs(F - 960.0) < 1e-9


def test_distance_from_width_pinhole():
    assert abs(distance_from_width(48.0, F, 2.0) - 40.0) < 1e-9


def test_sigma_grows_with_range():
    near = distance_sigma(distance_from_width(192, F), 192, 2)
    far = distance_sigma(distance_from_width(24, F), 24, 2)
    assert far > 10 * near   # sigma_d ~ d^2


def _run(true_gap0, closing, n=300, dt=1 / 30, sw_true=2.0, seed=0, jitter_dt=False):
    rnd = random.Random(seed)
    kf = RangeKalman(F, sigma_w_px=2.0)
    est, d, t = None, true_gap0, 0.0
    for _ in range(n):
        step = dt * (rnd.uniform(0.9, 1.1) if jitter_dt else 1.0)
        d -= closing * step
        w = F * 2.0 / d + rnd.gauss(0, sw_true)
        est = kf.update(max(w, 1.0), step)
        t += step
    return est, d


def test_noiseless_constant_closing_converges():
    est, d = _run(60.0, 5.0, sw_true=0.0)
    assert abs(est.closing_mps - 5.0) < 0.3
    assert abs(est.dist_m - d) < 0.5


def test_noisy_box_widths_closing_within_bounds_and_detected():
    hits = 0
    for seed in range(20):
        est, d = _run(80.0, 6.0, seed=seed, jitter_dt=True)
        lo, hi = est.closing_bounds(3.0)
        hits += lo <= 6.0 <= hi
        assert est.is_closing(2.0)
    assert hits >= 18  # 3-sigma bounds should cover truth nearly always


def test_steady_gap_is_not_reported_as_closing():
    for seed in range(10):
        est, _ = _run(50.0, 0.0, seed=seed)
        assert not est.is_closing(2.0)


def test_uncertainty_shrinks_then_grows_on_coast():
    est, _ = _run(50.0, 0.0)
    kf = RangeKalman(F)
    for _ in range(60):
        e1 = kf.update(F * 2 / 50.0, 1 / 30)
    e2 = kf.predict_only(1.0)
    assert e2.dist_sigma_m > e1.dist_sigma_m


def test_outlier_width_is_gated_and_does_not_move_estimate():
    kf = RangeKalman(F)
    for _ in range(90):
        e = kf.update(F * 2 / 50.0, 1 / 30)
    before = e.dist_m
    g = kf.update(F * 2 / 50.0 * 2.5, 1 / 30)  # box suddenly 2.5x wider
    assert g.gated and abs(g.dist_m - before) < 1.0


def test_persistent_disagreement_resets_filter():
    kf = RangeKalman(F, max_consecutive_gated=3)
    for _ in range(90):
        kf.update(F * 2 / 50.0, 1 / 30)
    for _ in range(6):
        e = kf.update(F * 2 / 20.0, 1 / 30)
    assert abs(e.dist_m - 20.0) < 3.0


def test_dt_must_be_positive():
    import pytest
    with pytest.raises(ValueError):
        RangeKalman(F).update(40, 0)


def test_variable_dt_matters():
    """Duplicate-frame skipping doubles dt; using 1/fps instead would halve the closing rate."""
    kf_true, kf_wrong = RangeKalman(F, sigma_w_px=0.5), RangeKalman(F, sigma_w_px=0.5)
    d = 80.0
    for _ in range(150):
        d -= 6.0 * (2 / 30)
        w = F * 2 / d
        e_true = kf_true.update(w, 2 / 30)
        e_wrong = kf_wrong.update(w, 1 / 30)
    assert abs(e_true.closing_mps - 6.0) < 0.5
    assert e_wrong.closing_mps > 10.0   # biased by 2x
