"""Manual lap/sector map for sources without live GPS (e.g. YouTube onboards).

The JSON lists absolute media-time sector starts per lap (see config/sectors.example.json), so lookup is a
pure function of media time: deterministic, testable, no GPS inference. Times outside any mapped lap
(pit lane, out-lap before the first marked line, after end_s) return None rather than a guess.
"""
from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class SectorContext:
    lap: int
    sector: int            # 1-based
    sector_name: str
    progress: float        # 0..1 within the sector


class SectorMap:
    def __init__(self, laps: list[dict], sector_names: list[str], end_s: float, source_id: str = ""):
        self.source_id, self.sector_names, self.end_s = source_id, sector_names, end_s
        n = len(sector_names)
        # Flatten to (start_s, lap, sector_idx, end_s_of_segment) sorted by start.
        segs: list[tuple[float, int, int, float]] = []
        prev_end: Optional[float] = None
        for i, lp in enumerate(laps):
            starts = lp["sector_starts_s"]
            if len(starts) != n:
                raise ValueError(f"lap {lp['lap']}: expected {n} sector starts, got {len(starts)}")
            if any(b <= a for a, b in zip(starts, starts[1:])):
                raise ValueError(f"lap {lp['lap']}: sector starts must be strictly increasing")
            if prev_end is not None and starts[0] < prev_end:
                raise ValueError(f"lap {lp['lap']} starts before previous lap ends")
            lap_end = laps[i + 1]["sector_starts_s"][0] if i + 1 < len(laps) else end_s
            if lap_end <= starts[-1]:
                raise ValueError(f"lap {lp['lap']}: lap end {lap_end} <= last sector start {starts[-1]}")
            bounds = list(starts) + [lap_end]
            for s in range(n):
                segs.append((bounds[s], lp["lap"], s, bounds[s + 1]))
            prev_end = lap_end
        self._segs = segs
        self._starts = [s[0] for s in segs]

    @classmethod
    def from_json(cls, path: str | Path) -> "SectorMap":
        d = json.loads(Path(path).read_text())
        if d.get("schema_version") != 1:
            raise ValueError("unsupported sectors schema_version")
        return cls(d["laps"], d["sector_names"], d["end_s"], d.get("source_id", ""))

    def lookup(self, t_s: float) -> Optional[SectorContext]:
        if not self._segs or t_s < self._starts[0] or t_s >= self.end_s:
            return None
        i = bisect.bisect_right(self._starts, t_s) - 1
        start, lap, s, end = self._segs[i]
        # Gap between laps can't occur: each lap ends where the next starts.
        return SectorContext(lap, s + 1, self.sector_names[s], (t_s - start) / (end - start))
