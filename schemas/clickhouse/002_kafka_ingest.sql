-- Redpanda -> ClickHouse via Kafka engine. UNVERIFIED against a live stack; validate in Phase 2.
CREATE TABLE IF NOT EXISTS wec.q_traffic_observations
(
    source_id String, run_id String, frame_idx UInt64, media_t_s Float64, delta_t_s Float32,
    skipped_dupes UInt16, track_id UInt32, bbox Array(Float32), det_conf Float32,
    class_label String, class_cue_score Nullable(Float32), class_cue_src String, cue_saturated UInt8,
    width_px Float32, dist_m Float32, dist_sigma_m Float32, closing_mps Float32, closing_sigma_mps Float32,
    lap Nullable(UInt16), sector Nullable(UInt8), sector_progress Nullable(Float32)
) ENGINE = Kafka
SETTINGS kafka_broker_list = 'redpanda:9092', kafka_topic_list = 'wec.traffic.observations',
         kafka_group_name = 'ch_obs', kafka_format = 'JSONEachRow';

CREATE MATERIALIZED VIEW IF NOT EXISTS wec.mv_traffic_observations TO wec.traffic_observations AS
SELECT source_id, run_id, frame_idx, media_t_s, delta_t_s, skipped_dupes, track_id,
       bbox[1] AS bbox_x1, bbox[2] AS bbox_y1, bbox[3] AS bbox_x2, bbox[4] AS bbox_y2,
       det_conf, class_label, class_cue_score, class_cue_src, cue_saturated, width_px,
       dist_m, dist_sigma_m, closing_mps, closing_sigma_mps, lap, sector, sector_progress
FROM wec.q_traffic_observations;

-- Telemetry alignment (pattern reused from motorsport-vision-telemetry-pipeline; adapt table/column names):
-- SELECT o.*, t.speed_kph FROM wec.traffic_observations o
-- ASOF LEFT JOIN <telemetry> t ON o.source_id = t.source_id AND o.media_t_s >= t.media_t_s;
