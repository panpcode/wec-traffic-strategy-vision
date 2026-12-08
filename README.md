# wec-traffic-strategy-vision

Onboard-video traffic detection and strategy advisories for endurance racing. Python (CV, host/MPS), Go ingester, Redpanda, ClickHouse (Docker Compose); Grafana comes in Phase 3.

## Status: Phase 1 (scaffold)
- `src/wectraffic/frame_reader.py`: duplicate-frame skipping, real delta-t from media timestamps, decode p50/p95.
- `src/wectraffic/closing_rate.py`: width->range, Kalman (variable dt, heteroscedastic noise, outlier gate), sigma/bounds.
- `src/wectraffic/tracker.py`: greedy-IoU tracker; detector confidence kept separate from class cues.
- `src/wectraffic/sectors.py`: manual lap/sector JSON lookup (no GPS).
- `schemas/`: event JSON Schemas + ClickHouse DDL. `infra/docker-compose.yml`: Redpanda + ClickHouse.
- Not built yet: detector (Ultralytics/MPS), Kafka producer, Go ingester, advisories, Grafana.

## Run tests
    python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/pytest

## Assumptions / failure modes
- Range = f*W/w with W=2.0 m. Yaw in corners shrinks w, so range is overestimated; reported sigma ignores this bias.
- FOV is guessed unless calibrated; it scales every range linearly. Closing *sign* is robust, magnitude is not.
- Closing is only asserted when the 2-sigma interval excludes zero.
- Duplicate threshold (`DuplicateFilter.mad_threshold`) is clip-dependent; heavy compression noise may hide dupes.
- Telemetry ASOF alignment reuses the pattern from motorsport-vision-telemetry-pipeline (see `002_kafka_ingest.sql`); not re-implemented here.
