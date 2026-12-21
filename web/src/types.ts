export interface LatencyPercentiles {
  p50: number;
  p95: number;
  p99: number;
}

export interface Telemetry {
  filter_ms: LatencyPercentiles;
  epoch_ms: LatencyPercentiles;
  infer_ms: LatencyPercentiles;
  dropped_frames: number;
  emitted_epochs: number;
  artifacts_flagged: number;
  decoder: string;
  data_source: string;
}

export interface StreamEventMsg {
  sample_idx: number;
  event_code: string;
  label: number;
}

export interface HelloMsg {
  type: "hello";
  data_source: string;
  decoder: string;
  total_chunks: number;
  sample_rate_hz: number;
  chunk_duration_ms: number;
  channels: string[];
}

export interface ChunkMsg {
  type: "chunk";
  start_sample_idx: number;
  sample_rate_hz: number;
  channels: string[];
  samples: number[][];
  artifact_in_chunk: boolean;
  events: StreamEventMsg[];
  telemetry: Telemetry;
}

export interface ERPSnapshot {
  channels: string[];
  n_target: number;
  n_nontarget: number;
  target: Record<string, number[]>;
  nontarget: Record<string, number[]>;
}

export interface EpochMsg {
  type: "epoch";
  sample_idx: number;
  event_code: string;
  label: number;
  prob_rare_target: number;
  has_artifact: boolean;
  decoder: string;
  infer_ms: number;
  times_ms: number[];
  erp: ERPSnapshot;
}

export interface StreamEndMsg {
  type: "stream_end";
  total_epochs: number;
}

export interface ResetAckMsg {
  type: "reset_ack";
}

export type ServerMessage = HelloMsg | ChunkMsg | EpochMsg | StreamEndMsg | ResetAckMsg;
