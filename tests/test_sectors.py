import json, pathlib, pytest
from wectraffic.sectors import SectorMap

EX = pathlib.Path(__file__).parent.parent / "config" / "sectors.example.json"


@pytest.fixture
def sm():
    return SectorMap.from_json(EX)


def test_inside_sector(sm):
    c = sm.lookup(41.25)
    assert (c.lap, c.sector, c.sector_name) == (1, 1, "S1")
    assert abs(c.progress - 0.5) < 1e-9


def test_boundaries_are_start_inclusive(sm):
    assert sm.lookup(72.5).sector == 2
    assert sm.lookup(10.0).sector == 1 and sm.lookup(10.0).progress == 0.0


def test_lap_rollover_s3_to_s1(sm):
    assert (sm.lookup(204.999).lap, sm.lookup(204.999).sector) == (1, 3)
    assert (sm.lookup(205.0).lap, sm.lookup(205.0).sector) == (2, 1)


def test_outside_mapped_range_is_none(sm):
    assert sm.lookup(9.99) is None and sm.lookup(400.0) is None and sm.lookup(-1) is None


def test_last_sector_progress_uses_end_s(sm):
    c = sm.lookup(367.4)  # S3 of lap 2: 334.8 -> 400
    assert c.lap == 2 and c.sector == 3 and abs(c.progress - 0.5) < 1e-6


def test_rejects_non_monotonic_sectors():
    with pytest.raises(ValueError):
        SectorMap([{"lap": 1, "sector_starts_s": [10, 5, 20]}], ["A", "B", "C"], 100)


def test_rejects_wrong_sector_count():
    with pytest.raises(ValueError):
        SectorMap([{"lap": 1, "sector_starts_s": [10, 20]}], ["A", "B", "C"], 100)


def test_rejects_overlapping_laps():
    laps = [{"lap": 1, "sector_starts_s": [10, 20, 30]}, {"lap": 2, "sector_starts_s": [5, 40, 50]}]
    with pytest.raises(ValueError):
        SectorMap(laps, ["A", "B", "C"], 100)
