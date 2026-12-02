"""Frame reader that skips duplicate frames and reports *real* delta-t.

YouTube onboards are frequently re-encoded (25/50 fps broadcast -> 30/60 fps) and contain repeated frames.
Using 1/fps as dt would bias closing-rate by the duplicate ratio, so we:
  * detect near-identical consecutive frames (mean abs diff on a small grayscale thumbnail),
  * skip them, counting how many were skipped,
  * compute dt from media timestamps between *unique* frames (CAP_PROP_POS_MSEC when trustworthy,
    otherwise frame_idx / nominal_fps), never from wall clock.
Decode latency per frame is measured separately (wall clock) for p50/p95 benchmarking.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Tuple

import numpy as np

THUMB = (64, 36)


@dataclass
class Frame:
    frame_idx: int            # index in decoded stream (duplicates included)
    media_t_s: float
    delta_t_s: float          # since previous unique frame; 0.0 for the very first
    skipped_dupes: int        # duplicates dropped since previous unique frame
    image: np.ndarray
    decode_ms: float


def thumbnail(img: np.ndarray) -> np.ndarray:
    """Cheap grayscale thumbnail via striding+block-mean (no cv2 dependency in the hot test path)."""
    g = img if img.ndim == 2 else img.mean(axis=2)
    h, w = g.shape
    th, tw = THUMB[1], THUMB[0]
    ys, xs = max(h // th, 1), max(w // tw, 1)
    g = g[: ys * th, : xs * tw]
    return g.reshape(th, ys, tw, xs).mean(axis=(1, 3)).astype(np.float32)


class DuplicateFilter:
    def __init__(self, mad_threshold: float = 0.5):
        """mad_threshold in 0-255 grey levels. Compression noise on a truly repeated frame is ~0;
        real motion at 30 fps on onboard video is >> 1. Tune on your clip (see README)."""
        self.thr = mad_threshold
        self._prev: Optional[np.ndarray] = None

    def is_duplicate(self, img: np.ndarray) -> bool:
        t = thumbnail(img)
        dup = self._prev is not None and float(np.abs(t - self._prev).mean()) < self.thr
        if not dup:
            self._prev = t
        return dup


def read_frames(source: Iterable[Tuple[float, np.ndarray]], dup: Optional[DuplicateFilter] = None,
                ) -> Iterator[Frame]:
    """`source` yields (media_t_s, image). Pure generator -> testable without a video file."""
    dup = dup or DuplicateFilter()
    last_t: Optional[float] = None
    skipped = 0
    idx = -1
    t0 = time.perf_counter()
    for t, img in source:
        idx += 1
        now = time.perf_counter()
        decode_ms = (now - t0) * 1000.0
        t0 = now
        if dup.is_duplicate(img):
            skipped += 1
            continue
        dt = 0.0 if last_t is None else t - last_t
        if last_t is not None and dt <= 0:      # non-monotonic timestamps: drop, don't feed dt<=0 downstream
            skipped += 1
            continue
        yield Frame(idx, t, dt, skipped, img, decode_ms)
        last_t, skipped = t, 0


def cv2_source(path: str, nominal_fps_fallback: float = 30.0) -> Iterator[Tuple[float, np.ndarray]]:
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or nominal_fps_fallback
    i = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                return
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            # Some containers report 0/garbage POS_MSEC; fall back to index/fps if not advancing.
            t = pos_ms / 1000.0 if (pos_ms > 0 or i == 0) else i / fps
            yield t, img
            i += 1
    finally:
        cap.release()


class LatencyStats:
    def __init__(self):
        self.samples: list[float] = []

    def add(self, ms: float):
        self.samples.append(ms)

    def pct(self, p: float) -> float:
        return float(np.percentile(self.samples, p)) if self.samples else float("nan")

    def summary(self) -> dict:
        return {"n": len(self.samples), "p50_ms": self.pct(50), "p95_ms": self.pct(95)}
