export interface Word {
  text: string;
  start: number;
  end: number;
  conf: number;
}

export interface Phoneme {
  ipa: string;
  start: number;
  end: number;
}

export interface Prosody {
  f0_contour: number[];
  energy_contour: number[];
  mean_f0: number;
  rate_syll_per_sec: number;
  emotion_tag: string;
}

export interface SilenceContext {
  lead_gap_ms: number;
  trail_gap_ms: number;
  borrowable_ms: number;
}

export interface Utterance {
  utt_id: string;
  speaker_id: string;
  start_sec: number;
  end_sec: number;
  text_src: string;
  words: Word[];
  phonemes: Phoneme[];
  prosody: Prosody;
  gap: SilenceContext;
  /** 0..1 on-screen mouth visibility (LipLock). */
  lip_visibility: number;
  /** sarcasm/threat/plea/joke/exposition from the SceneDirector. */
  intent_tag: string;
}

export interface VoicePassport {
  passport_id: string;
  subject_id: string;
  consent_artifact_uri: string;
  consent_unix: string | number;
  expires_unix: string | number;
  allowed_langs: string[];
  allowed_uses: string[];
  watermark_payload: string;
  synthetic_disclosure: boolean;
  signature?: string;
}

export interface Speaker {
  speaker_id: string;
  display_name: string;
  avg_pitch_hz: number;
  speaking_rate: number;
  passport: VoicePassport;
}

export interface DubSegment {
  utt_id: string;
  text_tgt: string;
  start_sec: number;
  end_sec: number;
  synth_duration_sec: number;
  fit_strategy: string | number;
  fit_ratio: number;
  audio_path: string;
  confidence: number;
}

export interface MixPlan {
  duck_bg: boolean;
  bg_gain_db: number;
  dub_gain_db: number;
  keep_source_stem: boolean;
}

export interface QCReport {
  sync_drift_ms: number;
  speaker_similarity: number;
  wpm_deviation: number;
  review_flags: number;
  issues: string[];
  /** Measured cos(SE(dub), SE(ref)); null when no reference embedding exists. */
  identity_cosine: number | null;
  /** Emotion embedding agreement, null when not measured. */
  emotion_cosine: number | null;
  /** DNSMOS P.835 OVRL, null when the ONNX model is not installed. */
  dnsmos_ovrl: number | null;
  /** Re-ASR character error rate vs the intended target script. */
  roundtrip_cer: number | null;
  /** DTW-aligned F0 correlation, null when unvoiced/not measured. */
  f0_correlation: number | null;
}

export interface Track {
  target_lang: string;
  segments: DubSegment[];
  mix: MixPlan;
  qc: QCReport;
}

export interface StageTiming {
  stage_name: string;
  duration_ms: number;
  rtf: number;
  cache_hit: boolean;
}

export interface PipelineRun {
  run_id: string;
  profile: string;
  started_unix_ms: string | number;
  completed_unix_ms: string | number;
  total_rtf: number;
  status: string;
  stages: StageTiming[];
  c2pa_manifest_uri: string;
}

export interface MediaInfo {
  path: string;
  sample_rate: number;
  channels: number;
  duration_sec: number;
  fps: number;
  source_lang: string;
}

export interface DubProject {
  project_id: string;
  media: MediaInfo;
  speakers: Speaker[];
  utterances: Utterance[];
  tracks: Track[];
  run: PipelineRun;
}

export interface JobStatus {
  job_id: string;
  project_id: string;
  status: string;
  stage: string;
  progress: number;
  rtf: number;
  message: string;
  target_langs: string[];
  output_dir: string;
  created_unix: number;
  artifacts: Record<string, any>;
}

export function normalizeStrategyLabel(s: string | number): string {
  if (typeof s === "string") return s;
  const map: Record<number, string> = {
    0: "FIT_NONE",
    1: "FIT_TRANSLATE",
    2: "FIT_DURATION",
    3: "FIT_STRETCH",
    4: "FIT_GAP",
    5: "FIT_OVERFLOW",
  };
  return map[s] || "FIT_NONE";
}
