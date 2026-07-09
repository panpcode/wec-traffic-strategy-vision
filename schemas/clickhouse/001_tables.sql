CREATE DATABASE IF NOT EXISTS wec;

-- One row per (unique frame, track). media_t_s is the clip timeline (source of truth for sector lookup
-- and telemetry ASOF alignment); ingest_ts is wall clock and only for latency diagnostics.
CREATE TABLE IF NOT EXISTS wec.traffic_observations
(
    source_id        LowCardinality(String),
    run_id           String,                       -- one per processing run, makes reruns idempotent to filter
    frame_idx        UInt64,                       -- decoded-frame index (includes skipped duplicates)
    media_t_s        Float64,
    delta_t_s        Float32,                      -- real dt since previous *unique* frame
    skipped_dupes    UInt16,                       -- duplicates skipped since previous unique frame
    track_id         UInt32,
    bbox_x1 Float32, bbox_y1 Float32, bbox_x2 Float32, bbox_y2 Float32,
    det_conf         Float32,                      -- detector confidence ONLY
    class_label      LowCardinality(String),       -- 'hypercar' | 'lmgt3' | 'unknown'
    class_cue_score  Nullable(Float32),            -- heuristic cue strength; independent of det_conf
    class_cue_src    LowCardinality(String),       -- 'headlight' | 'number_panel' | 'shape' | 'none'
    cue_saturated    UInt8,                        -- 1 = cue unreliable (night/rain saturation) -> don't trust
    width_px         Float32,
    dist_m           Float32,                      -- filtered estimate
    dist_sigma_m     Float32,                      -- 1-sigma; consumers must use bounds, not point value
    closing_mps      Float32,                      -- >0 = gap shrinking
    closing_sigma_mps Float32,
    lap              Nullable(UInt16),
    sector           Nullable(UInt8),
    sector_progress  Nullable(Float32),            -- 0..1 within sector, NULL if outside mapped range
    ingest_ts        DateTime64(3) DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY (source_id)
ORDER BY (source_id, run_id, media_t_s, track_id);

CREATE TABLE IF NOT EXISTS wec.strategy_advisories
(
    source_id    LowCardinality(String),
    run_id       String,
    media_t_s    Float64,
    advisory_id  UUID DEFAULT generateUUIDv4(),
    kind         LowCardinality(String),   -- 'time_loss' | 'undercut_window' | 'traffic_clear'
    track_id     UInt32,
    target_class LowCardinality(String),
    lap          Nullable(UInt16),
    sector       Nullable(UInt8),
    est_loss_s   Nullable(Float32),
    est_loss_lo_s Nullable(Float32),       -- bounds, not a point claim
    est_loss_hi_s Nullable(Float32),
    confidence   Float32,                  -- 0..1, documented rule-based in Phase 2, NOT a calibrated probability
    rationale    String,
    ingest_ts    DateTime64(3) DEFAULT now64(3)
)
ENGINE = MergeTree
ORDER BY (source_id, run_id, media_t_s, kind);
