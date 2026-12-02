"""Tracker scaffold: greedy IoU association + per-track RangeKalman + class-vote accumulator.

Deliberately simple (Phase 1). Swap for ByteTrack/BoT-SORT once the detector exists; the Track interface
(track_id, bbox, RangeEstimate, class vote) is what downstream code depends on.

Class handling (hard constraint 2): detector confidence and class cues are separate fields. Votes are
weighted by cue score only, and ignored when the cue is flagged saturated (night headlights, wet-lens
bloom). det_conf never influences class.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .closing_rate import RangeEstimate, RangeKalman

CLASSES = ("hypercar", "lmgt3")


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]   # x1,y1,x2,y2 px
    det_conf: float
    class_hint: Optional[str] = None          # from a cue heuristic, NOT from the detector
    cue_score: float = 0.0
    cue_src: str = "none"
    cue_saturated: bool = False

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class ClassVotes:
    """Exponentially-decayed vote; reports 'unknown' until margin is clear."""

    def __init__(self, decay: float = 0.95, min_margin: float = 1.0):
        self.s = {c: 0.0 for c in CLASSES}
        self.decay, self.min_margin = decay, min_margin
        self.last_src, self.last_score, self.last_saturated = "none", None, False

    def add(self, det: Detection) -> None:
        for c in self.s:
            self.s[c] *= self.decay
        self.last_src, self.last_saturated = det.cue_src, det.cue_saturated
        self.last_score = det.cue_score if det.class_hint else None
        if det.class_hint in self.s and not det.cue_saturated:
            self.s[det.class_hint] += det.cue_score

    @property
    def label(self) -> str:
        (c1, v1), (c2, v2) = sorted(self.s.items(), key=lambda kv: -kv[1])[:2]
        return c1 if v1 - v2 >= self.min_margin else "unknown"


@dataclass
class Track:
    track_id: int
    bbox: tuple
    kf: RangeKalman
    votes: ClassVotes = field(default_factory=ClassVotes)
    misses: int = 0
    hits: int = 1
    det_conf: float = 0.0
    est: Optional[RangeEstimate] = None


class Tracker:
    def __init__(self, focal_px: float, iou_thr: float = 0.3, max_misses: int = 10, min_conf: float = 0.25,
                 sigma_w_px: float = 2.0):
        self.focal, self.iou_thr, self.max_misses = focal_px, iou_thr, max_misses
        self.min_conf, self.sigma_w = min_conf, sigma_w_px
        self.tracks: dict[int, Track] = {}
        self._next = 1

    def step(self, dets: list[Detection], dt: float) -> list[Track]:
        """dt: real delta-t from FrameReader. Returns tracks updated this frame."""
        dets = [d for d in dets if d.det_conf >= self.min_conf and d.width > 1]
        old_ids = list(self.tracks)
        pairs = sorted(((iou(t.bbox, d.bbox), tid, di) for tid, t in self.tracks.items()
                        for di, d in enumerate(dets)), reverse=True)
        used_t, used_d, updated = set(), set(), []
        for score, tid, di in pairs:
            if score < self.iou_thr:
                break
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid); used_d.add(di)
            updated.append(self._update(self.tracks[tid], dets[di], dt))
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(self._next, d.bbox, RangeKalman(self.focal, sigma_w_px=self.sigma_w))
            self._next += 1
            self.tracks[t.track_id] = t
            updated.append(self._update(t, d, dt, first=True))
        for tid in old_ids:
            if tid not in used_t:
                tr = self.tracks[tid]
                tr.misses += 1
                if tr.misses > self.max_misses:
                    del self.tracks[tid]
                elif tr.kf.initialised:
                    tr.est = tr.kf.predict_only(dt)
        return updated

    def _update(self, t: Track, d: Detection, dt: float, first: bool = False) -> Track:
        t.bbox, t.det_conf, t.misses = d.bbox, d.det_conf, 0
        if not first:
            t.hits += 1
        t.est = t.kf.update(d.width, dt if dt > 0 else 1e-3)
        t.votes.add(d)
        return t
