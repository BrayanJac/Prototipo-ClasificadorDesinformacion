export type AnalysisMode = "As-Is" | "To-Be";
export type RequestedMode = "as-is" | "to-be" | "both";
export type Hybridization =
  | "organic"
  | "augmented"
  | "synthetic"
  | "inconclusive";

export interface MediaMetadata {
  filename: string;
  path?: string | null;
  sha256: string;
  size_bytes: number;
  duration_seconds?: number | null;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  resolution?: string | null;
  video_codec?: string | null;
  audio_codec?: string | null;
  container?: string | null;
  has_audio?: boolean | null;
  probe_backend?: string | null;
}

export interface AlertRegion {
  frame_index: number;
  timestamp: number;
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
  label: string;
}

export interface VisionEvidence {
  s_man?: number | null;
  s_gen?: number | null;
  face_coverage?: number | null;
  real_scene?: boolean | null;
  scene_is_static_generated?: boolean;
  alert_regions?: AlertRegion[];
  backend?: string;
  model_manip?: string | null;
  model_gen?: string | null;
  frames_analyzed?: number;
  notes?: string[];
}

export interface AnomalousSegment {
  start: number;
  end: number;
  reason: string;
  severity: number;
}

export interface AudioEvidence {
  s_aud?: number | null;
  lip_sync_score?: number | null;
  audio_quality?: number | null;
  speech_detected?: boolean | null;
  anomalies?: AnomalousSegment[];
  backend?: string;
  model_synth?: string | null;
  lip_sync_backend?: string | null;
  notes?: string[];
}

export interface TranscriptSegment {
  start: number;
  end: number;
  text: string;
}

export interface Claim {
  text: string;
  start?: number | null;
  end?: number | null;
  verifiable?: boolean;
  confidence?: number;
  entities?: string[];
  search_queries?: string[];
}

export interface TextEvidence {
  language?: string | null;
  transcript?: string;
  segments?: TranscriptSegment[];
  claims?: Claim[];
  framing?: string | null;
  coherence_score?: number | null;
  flags?: Record<string, boolean>;
  entities?: string[];
  asr_backend?: string | null;
  notes?: string[];
}

export interface FactCheckHit {
  claim_text: string;
  rating?: string | null;
  publisher?: string | null;
  url?: string | null;
  review_date?: string | null;
  claim_reviewed?: string | null;
}

export interface ExternalEvidence {
  status?: string;
  fact_check_hits?: FactCheckHit[];
  queries?: string[];
  checked_claims?: number;
  disabled?: boolean;
  errors?: string[];
  notes?: string[];
}

export interface EvidenceBundle {
  vision: VisionEvidence;
  audio: AudioEvidence;
  text: TextEvidence;
  external: ExternalEvidence;
  warnings?: string[];
}

export interface ConfigSnapshot {
  device?: string;
  resolved_device?: string;
  thresholds?: Record<string, number>;
  models?: Record<string, string | null>;
  paths?: Record<string, string>;
  external_factcheck?: boolean;
  sample_fps?: number;
  max_frames?: number;
  audio_sample_rate?: number;
  fingerprint?: string;
}

export interface AnalysisTimings {
  ingest_ms?: number;
  preprocess_ms?: number;
  vision_ms?: number;
  audio_ms?: number;
  text_ms?: number;
  external_ms?: number;
  rules_ms?: number;
  total_ms?: number;
}

export interface Dossier {
  schema_version?: string;
  id: string;
  generated_at: string;
  video: MediaMetadata;
  mode: AnalysisMode;
  hybridization?: Hybridization | null;
  rule_id: string;
  rule_explanation?: string;
  secondary_hybridization?: Hybridization | null;
  rule_evidence_tags?: string[];
  category: string;
  category_label: string;
  category_definition?: string;
  category_rationale?: string;
  compatibility_notes?: string[];
  confidence: number;
  confidence_level?: string;
  requires_human_review: boolean;
  evidence: EvidenceBundle;
  external_fact_status?: string;
  agent_status?: Record<string, string>;
  warnings?: string[];
  limitations?: string[];
  config?: ConfigSnapshot;
  timings?: AnalysisTimings;
  sha256?: string;
}

export interface DossierSummary {
  id: string;
  filename: string;
  sha256: string;
  mode: string;
  category: string;
  category_label: string;
  hybridization?: Hybridization | null;
  rule_id: string;
  confidence: number;
  confidence_level: string;
  requires_human_review: boolean;
  generated_at: string;
}

export interface AnalyzeResponse {
  dossiers: Dossier[];
  saved: string[];
}

export interface Health {
  status: string;
  version: string;
  device: string;
  resolved_device: string;
  models_dir: string;
  save_dir: string;
  thresholds: Record<string, number>;
  dossier_count: number;
  models_configured: boolean;
}

export interface VideoItem {
  name: string;
  path: string;
  size_bytes: number;
  modified_at?: string | null;
}
