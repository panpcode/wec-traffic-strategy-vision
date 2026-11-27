"""Monocular range + closing-rate estimation.

Assumptions (explicit, all violated to some degree in real footage):
  * Pinhole camera, horizontal FOV known (or guessed) -> focal length in pixels.
  * Target's rear width is a fixed constant (~2.0 m for Hypercar and LMGT3; real cars differ by a few cm,
    and the visible box width also shrinks with yaw in corners). That error is NOT zero-mean, so the
    reported sigma is a lower bound on true error.
  * Detector box width has pixel noise `sigma_w_px` (default 2 px). Range sigma is propagated:
        d = f*W/w  =>  sigma_d = d * sigma_w / w
    so far-away cars are (correctly) reported as much less certain.

Filter: constant-velocity Kalman on [distance, range-rate] with variable dt and heteroscedastic R.
A chi-square innovation gate rejects box-width glitches (e.g. a box that suddenly merges two cars).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

CAR_WIDTH_M = 2.0


def focal_px_from_hfov(image_width_px: int, hfov_deg: float) -> float:
    return (image_width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def distance_from_width(width_px: float, focal_px: float, car_width_m: float = CAR_WIDTH_M) -> float:
    if width_px <= 0:
        raise ValueError("width_px must be > 0")
    return focal_px * car_width_m / width_px


def distance_sigma(dist_m: float, width_px: float, sigma_w_px: float) -> float:
    return dist_m * sigma_w_px / width_px


@dataclass(frozen=True)
class RangeEstimate:
    dist_m: float
    dist_sigma_m: float
    closing_mps: float          # >0 means the gap is shrinking
    closing_sigma_mps: float
    gated: bool = False         # True if the latest measurement was rejected as an outlier

    def closing_bounds(self, k: float = 2.0) -> tuple[float, float]:
        return (self.closing_mps - k * self.closing_sigma_mps, self.closing_mps + k * self.closing_sigma_mps)

    def is_closing(self, k: float = 2.0) -> bool:
        """Closing only if the whole k-sigma interval is positive. Otherwise: 'cannot tell'."""
        return self.closing_bounds(k)[0] > 0.0


class RangeKalman:
    """State x=[d, v] with v = d(distance)/dt (negative when closing). Process noise = white accel."""

    def __init__(self, focal_px: float, car_width_m: float = CAR_WIDTH_M, sigma_w_px: float = 2.0,
                 accel_sigma_mps2: float = 3.0, gate_chi2: float = 9.0, max_consecutive_gated: int = 5):
        self.f, self.W, self.sw = focal_px, car_width_m, sigma_w_px
        self.q = accel_sigma_mps2 ** 2
        self.gate = gate_chi2            # 1-dof; 9.0 ~ 3 sigma
        self.max_gated = max_consecutive_gated
        self._x: Optional[list[float]] = None
        self._P: list[list[float]] = [[0.0, 0.0], [0.0, 0.0]]
        self._n_gated = 0

    @property
    def initialised(self) -> bool:
        return self._x is not None

    def update(self, width_px: float, dt: float) -> RangeEstimate:
        """dt = real seconds since the previous *processed* frame (not 1/fps)."""
        if dt <= 0:
            raise ValueError("dt must be > 0")
        z = distance_from_width(width_px, self.f, self.W)
        r = distance_sigma(z, width_px, self.sw) ** 2

        if self._x is None:
            # Velocity prior: unknown, wide (30 m/s ~ 108 km/h relative speed).
            self._x = [z, 0.0]
            self._P = [[r, 0.0], [0.0, 30.0 ** 2]]
            return self._estimate(gated=False)

        d, v = self._x
        P = self._P
        # Predict (F=[[1,dt],[0,1]], Q = q*[[dt^4/4, dt^3/2],[dt^3/2, dt^2]])
        d_p, v_p = d + v * dt, v
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        p00 = P[0][0] + dt * (P[1][0] + P[0][1]) + dt2 * P[1][1] + self.q * dt4 / 4
        p01 = P[0][1] + dt * P[1][1] + self.q * dt3 / 2
        p10 = P[1][0] + dt * P[1][1] + self.q * dt3 / 2
        p11 = P[1][1] + self.q * dt2

        s = p00 + r
        innov = z - d_p
        gated = (innov * innov / s) > self.gate
        if gated:
            self._n_gated += 1
            if self._n_gated > self.max_gated:      # persistent disagreement => filter is wrong, reset
                self._x = None
                self._n_gated = 0
                return self.update(width_px, dt)
            self._x, self._P = [d_p, v_p], [[p00, p01], [p10, p11]]
            return self._estimate(gated=True)
        self._n_gated = 0

        k0, k1 = p00 / s, p10 / s
        self._x = [d_p + k0 * innov, v_p + k1 * innov]
        # Joseph-free simple form; fine for 2x2 with PSD inputs
        self._P = [[(1 - k0) * p00, (1 - k0) * p01],
                   [p10 - k1 * p00, p11 - k1 * p01]]
        return self._estimate(gated=False)

    def predict_only(self, dt: float) -> RangeEstimate:
        """Coast through a missed detection. Uncertainty grows; caller should drop stale tracks."""
        assert self._x is not None
        d, v = self._x
        P = self._P
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        p00 = P[0][0] + dt * (P[1][0] + P[0][1]) + dt2 * P[1][1] + self.q * dt4 / 4
        p01 = P[0][1] + dt * P[1][1] + self.q * dt3 / 2
        p11 = P[1][1] + self.q * dt2
        self._x, self._P = [d + v * dt, v], [[p00, p01], [p01, p11]]
        return self._estimate(gated=False)

    def _estimate(self, gated: bool) -> RangeEstimate:
        d, v = self._x
        return RangeEstimate(d, math.sqrt(max(self._P[0][0], 0.0)), -v,
                             math.sqrt(max(self._P[1][1], 0.0)), gated)
