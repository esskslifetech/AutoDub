import React, { useState, useRef } from "react";
import {
  DubProject,
  DubSegment,
  Track,
  Utterance,
  normalizeStrategyLabel,
} from "./types";

interface TimelineEditorProps {
  jobId: string;
  project: DubProject;
  selectedLang: string;
  onSelectLang: (lang: string) => void;
  onPatchSegment: (
    targetLang: string,
    uttId: string,
    action: "retranslate" | "resynth" | "accept",
    textTgt?: string,
    startSec?: number,
    endSec?: number
  ) => Promise<void>;
  patchingUttId: string | null;
}

const STRATEGY_COLORS: Record<string, string> = {
  FIT_NONE: "#10b981",
  FIT_TRANSLATE: "#3b82f6",
  FIT_DURATION: "#8b5cf6",
  FIT_STRETCH: "#f59e0b",
  FIT_GAP: "#06b6d4",
  FIT_OVERFLOW: "#ef4444",
};

const STRATEGY_BADGE_DESC: Record<string, string> = {
  FIT_NONE: "L0 Natural Fit (40/120/250 ms budget)",
  FIT_TRANSLATE: "L1 Isometric Re-decode",
  FIT_DURATION: "L2 Phoneme Duration Control",
  FIT_STRETCH: "L3 C++ WSOLA Stretch (≤15%)",
  FIT_GAP: "L4 Silence Gap Borrow (≤40%)",
  FIT_OVERFLOW: "L5 Overflow + Duck (Review)",
};

export const TimelineEditor: React.FC<TimelineEditorProps> = ({
  jobId,
  project,
  selectedLang,
  onSelectLang,
  onPatchSegment,
  patchingUttId,
}) => {
  const tracks = project.tracks || [];
  const activeTrack: Track | undefined =
    tracks.find((t) => t.target_lang === selectedLang) || tracks[0];

  const [selectedUttId, setSelectedUttId] = useState<string>(
    project.utterances?.[0]?.utt_id || ""
  );
  const [editedText, setEditedText] = useState<Record<string, string>>({});
  const [dragWindow, setDragWindow] = useState<
    Record<string, { start: number; end: number }>
  >({});
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const durationSec = Math.max(1, project.media?.duration_sec || 12);
  const uttMap: Record<string, Utterance> = {};
  (project.utterances || []).forEach((u) => {
    uttMap[u.utt_id] = u;
  });

  const handleSeek = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = sec;
    }
  };

  const getSegmentText = (seg: DubSegment) => {
    const key = `${activeTrack?.target_lang}_${seg.utt_id}`;
    return editedText[key] !== undefined ? editedText[key] : seg.text_tgt;
  };

  const setSegmentText = (seg: DubSegment, val: string) => {
    const key = `${activeTrack?.target_lang}_${seg.utt_id}`;
    setEditedText((prev) => ({ ...prev, [key]: val }));
  };

  const adjustBoundary = (
    seg: DubSegment,
    edge: "start" | "end",
    deltaSec: number
  ) => {
    const key = `${activeTrack?.target_lang}_${seg.utt_id}`;
    const cur = dragWindow[key] || { start: seg.start_sec, end: seg.end_sec };
    const next = {
      start:
        edge === "start"
          ? Math.max(0, Number((cur.start + deltaSec).toFixed(2)))
          : cur.start,
      end:
        edge === "end"
          ? Math.min(durationSec, Number((cur.end + deltaSec).toFixed(2)))
          : cur.end,
    };
    if (next.end - next.start >= 0.25) {
      setDragWindow((prev) => ({ ...prev, [key]: next }));
    }
  };

  return (
    <div className="timeline-editor-grid">
      {/* Top Row: Video Preview + Track QC Summary */}
      <div className="studio-top-row">
        <div className="video-card">
          <div className="card-header-bar">
            <span className="card-title">
              Dubbed Output Preview ({activeTrack?.target_lang.toUpperCase()})
            </span>
            <div className="lang-pill-group">
              {tracks.map((t) => {
                const flags = t.qc?.review_flags || 0;
                return (
                  <button
                    key={t.target_lang}
                    className={`lang-pill ${
                      t.target_lang === activeTrack?.target_lang ? "active" : ""
                    }`}
                    onClick={() => onSelectLang(t.target_lang)}
                  >
                    {t.target_lang.toUpperCase()}
                    {flags > 0 && <span className="flag-dot">{flags}</span>}
                  </button>
                );
              })}
            </div>
          </div>
          {activeTrack ? (
            <video
              ref={videoRef}
              key={`${jobId}_${activeTrack.target_lang}`}
              className="studio-video-player"
              controls
              src={`/v1/media/${jobId}/dub_${activeTrack.target_lang}.mp4`}
            />
          ) : (
            <div className="empty-box">No dubbed track available</div>
          )}
          <div className="video-sub-links">
            {activeTrack && (
              <>
                <a
                  href={`/v1/media/${jobId}/dub_${activeTrack.target_lang}.mp4`}
                  target="_blank"
                  rel="noreferrer"
                  className="mini-link"
                >
                  Download MP4 ({activeTrack.target_lang.toUpperCase()})
                </a>
                <a
                  href={`/v1/media/${jobId}/subtitles_${activeTrack.target_lang}.srt`}
                  target="_blank"
                  rel="noreferrer"
                  className="mini-link"
                >
                  SRT Subtitles
                </a>
                <a
                  href={`/v1/media/${jobId}/subtitles_${activeTrack.target_lang}.vtt`}
                  target="_blank"
                  rel="noreferrer"
                  className="mini-link"
                >
                  WebVTT
                </a>
                <a
                  href={`/v1/media/${jobId}/c2pa_manifest.json`}
                  target="_blank"
                  rel="noreferrer"
                  className="mini-link"
                >
                  C2PA Manifest
                </a>
              </>
            )}
          </div>
        </div>

        {/* QC Metrics & Resolution Ladder Telemetry */}
        <div className="qc-metrics-card">
          <div className="card-header-bar">
            <span className="card-title">
              Quality Bar Telemetry — {activeTrack?.target_lang.toUpperCase()}
            </span>
            <span
              className={`status-badge ${
                (activeTrack?.qc?.review_flags || 0) > 0
                  ? "needs-review"
                  : "passed"
              }`}
            >
              {(activeTrack?.qc?.review_flags || 0) > 0
                ? `${activeTrack?.qc?.review_flags} L5 Review Flag(s)`
                : "All Segments Locked"}
            </span>
          </div>

          <div className="kpi-grid">
            <div className="kpi-box">
              <div className="kpi-label">Boundary Sync Drift</div>
              <div className="kpi-value">
                {(activeTrack?.qc?.sync_drift_ms || 0).toFixed(1)} ms
              </div>
              <div className="kpi-sub">Budget: 40/120/250 ms by visibility</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Identity Cosine</div>
              <div className="kpi-value">
                {(() => {
                  const id =
                    activeTrack?.qc?.identity_cosine ??
                    activeTrack?.qc?.speaker_similarity;
                  return typeof id === "number" && id >= 0
                    ? id.toFixed(3)
                    : "n/a";
                })()}
              </div>
              <div className="kpi-sub">Measured cos(SE(dub), SE(ref))</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Pipeline Speed (RTF)</div>
              <div className="kpi-value">
                {(project.run?.total_rtf || 0) > 0
                  ? `${project.run.total_rtf.toFixed(4)}x`
                  : "n/a"}
              </div>
              <div className="kpi-sub">C++20 AVX2 + Parallel DAG</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">WPM Rate Deviation</div>
              <div className="kpi-value">
                {(activeTrack?.qc?.wpm_deviation || 0).toFixed(1)}%
              </div>
              <div className="kpi-sub">L1–L4 Pacing Fit</div>
            </div>
          </div>

          <div className="ladder-legend">
            <div className="legend-title">
              L1–L5 Resolution Ladder Distribution
            </div>
            <div className="ladder-chips">
              {Object.entries(STRATEGY_BADGE_DESC).map(([code, label]) => {
                const count = (activeTrack?.segments || []).filter(
                  (s) => normalizeStrategyLabel(s.fit_strategy) === code
                ).length;
                return (
                  <div
                    key={code}
                    className="ladder-chip"
                    style={{ borderColor: STRATEGY_COLORS[code] }}
                  >
                    <span
                      className="chip-dot"
                      style={{ background: STRATEGY_COLORS[code] }}
                    />
                    <span className="chip-name">{label}</span>
                    <span className="chip-count">{count}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Dual-Layer Waveform + Timeline Lock Track Visualizer */}
      <div className="timeline-track-card">
        <div className="card-header-bar">
          <span className="card-title">
            Dual-Layer Vocal Timeline Lock (Source EN vs. Dub{" "}
            {activeTrack?.target_lang.toUpperCase()} + VAD GapMap)
          </span>
          <span className="timeline-hint">
            Click any utterance block to jump video playhead & inspect F0 prosody
          </span>
        </div>

        <div className="timeline-lanes">
          {/* Time Ruler */}
          <div className="time-ruler">
            {Array.from({ length: Math.ceil(durationSec) + 1 }).map((_, sec) => (
              <div
                key={sec}
                className="ruler-tick"
                style={{ left: `${(sec / durationSec) * 100}%` }}
              >
                <span>{sec}s</span>
              </div>
            ))}
          </div>

          {/* Lane 1: Source Vocal Utterances + Prosody F0 */}
          <div className="timeline-lane">
            <div className="lane-label">
              SOURCE ({project.media?.source_lang?.toUpperCase() || "EN"})
            </div>
            <div className="lane-canvas">
              {(project.utterances || []).map((u) => {
                const leftPct = (u.start_sec / durationSec) * 100;
                const widthPct =
                  ((u.end_sec - u.start_sec) / durationSec) * 100;
                return (
                  <div
                    key={u.utt_id}
                    className={`utt-block source ${
                      selectedUttId === u.utt_id ? "selected" : ""
                    }`}
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                    onClick={() => {
                      setSelectedUttId(u.utt_id);
                      handleSeek(u.start_sec);
                    }}
                    title={`${u.utt_id} (${u.start_sec}s - ${u.end_sec}s): ${u.text_src}`}
                  >
                    <div className="utt-block-header">
                      <span>{u.utt_id}</span>
                      <span>{u.speaker_id}</span>
                    </div>
                    <div className="utt-block-text">{u.text_src}</div>
                    <div className="utt-gap-meta">
                      Borrowable gap: {u.gap?.borrowable_ms?.toFixed(0) || 0}ms
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Lane 2: Locked Target Dub Segments */}
          <div className="timeline-lane">
            <div className="lane-label">
              DUB LOCK ({activeTrack?.target_lang.toUpperCase()})
            </div>
            <div className="lane-canvas">
              {(activeTrack?.segments || []).map((seg) => {
                const strat = normalizeStrategyLabel(seg.fit_strategy);
                const color = STRATEGY_COLORS[strat] || "#3b82f6";
                const leftPct = (seg.start_sec / durationSec) * 100;
                const widthPct =
                  ((seg.end_sec - seg.start_sec) / durationSec) * 100;
                return (
                  <div
                    key={seg.utt_id}
                    className={`utt-block dub ${
                      selectedUttId === seg.utt_id ? "selected" : ""
                    }`}
                    style={{
                      left: `${leftPct}%`,
                      width: `${widthPct}%`,
                      borderColor: color,
                      background: `${color}22`,
                    }}
                    onClick={() => {
                      setSelectedUttId(seg.utt_id);
                      handleSeek(seg.start_sec);
                    }}
                  >
                    <div className="utt-block-header">
                      <span style={{ color }}>{strat}</span>
                      <span>{(seg.fit_ratio * 100).toFixed(0)}%</span>
                    </div>
                    <div className="utt-block-text">{seg.text_tgt}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Segment-by-Segment Editor & L1-L5 Controls */}
      <div className="segments-table-card">
        <div className="card-header-bar">
          <span className="card-title">
            Segment Inspector & Interactive Timeline Lock Controls
          </span>
          <span className="timeline-hint">
            Edit translation, drag/nudge window bounds, or trigger L1/L2/L5 actions
          </span>
        </div>

        <div className="segments-list">
          {(activeTrack?.segments || []).map((seg) => {
            const utt = uttMap[seg.utt_id];
            const strat = normalizeStrategyLabel(seg.fit_strategy);
            const color = STRATEGY_COLORS[strat] || "#3b82f6";
            const key = `${activeTrack?.target_lang}_${seg.utt_id}`;
            const win = dragWindow[key] || {
              start: seg.start_sec,
              end: seg.end_sec,
            };
            const isPatching = patchingUttId === seg.utt_id;

            return (
              <div
                key={seg.utt_id}
                className={`segment-row-card ${
                  selectedUttId === seg.utt_id ? "active-row" : ""
                }`}
              >
                <div className="seg-col-meta">
                  <div className="seg-id-row">
                    <span className="seg-utt-id">{seg.utt_id}</span>
                    <span className="seg-speaker-tag">
                      {utt?.speaker_id || "spk_00"} •{" "}
                      {utt?.prosody?.mean_f0?.toFixed(0) || 155} Hz
                    </span>
                  </div>
                  <div
                    className="seg-strategy-pill"
                    style={{
                      background: `${color}22`,
                      color,
                      borderColor: color,
                    }}
                  >
                    {STRATEGY_BADGE_DESC[strat] || strat}
                  </div>
                  <div className="seg-timing-controls">
                    <span>
                      Window: <strong>{win.start.toFixed(2)}s</strong> –{" "}
                      <strong>{win.end.toFixed(2)}s</strong> (
                      {(win.end - win.start).toFixed(2)}s)
                    </span>
                    <div className="nudge-btns">
                      <button
                        type="button"
                        className="nudge-btn"
                        title="Expand end by +50ms"
                        onClick={() => adjustBoundary(seg, "end", 0.05)}
                      >
                        End +50ms
                      </button>
                      <button
                        type="button"
                        className="nudge-btn"
                        title="Shrink end by -50ms"
                        onClick={() => adjustBoundary(seg, "end", -0.05)}
                      >
                        End -50ms
                      </button>
                    </div>
                  </div>
                  <div className="seg-synth-stat">
                    Raw TTS: {seg.synth_duration_sec.toFixed(2)}s | Fit Ratio:{" "}
                    {seg.fit_ratio.toFixed(3)} | Phonemes:{" "}
                    {utt?.phonemes?.length || 0}
                  </div>
                </div>

                <div className="seg-col-texts">
                  <div className="src-text-line">
                    <span className="lang-tag">SRC</span> {utt?.text_src}
                  </div>
                  <div className="tgt-edit-row">
                    <span className="lang-tag tgt">
                      {activeTrack.target_lang.toUpperCase()}
                    </span>
                    <input
                      type="text"
                      className="tgt-text-input"
                      value={getSegmentText(seg)}
                      onChange={(e) => setSegmentText(seg, e.target.value)}
                    />
                  </div>
                  <audio
                    controls
                    className="seg-audio-mini"
                    src={`/v1/media/${jobId}/work/segments/${activeTrack.target_lang}/${seg.utt_id}.wav`}
                  />
                </div>

                <div className="seg-col-actions">
                  <button
                    type="button"
                    className="action-btn l1"
                    disabled={isPatching}
                    onClick={() =>
                      onPatchSegment(
                        activeTrack.target_lang,
                        seg.utt_id,
                        "retranslate"
                      )
                    }
                  >
                    {isPatching ? "Working..." : "L1 Concise Re-Translate"}
                  </button>
                  <button
                    type="button"
                    className="action-btn l2"
                    disabled={isPatching}
                    onClick={() =>
                      onPatchSegment(
                        activeTrack.target_lang,
                        seg.utt_id,
                        "resynth",
                        getSegmentText(seg),
                        win.start,
                        win.end
                      )
                    }
                  >
                    {isPatching ? "Synthesizing..." : "Re-Synth & Lock (C++)"}
                  </button>
                  {strat === "FIT_OVERFLOW" && (
                    <button
                      type="button"
                      className="action-btn accept"
                      disabled={isPatching}
                      onClick={() =>
                        onPatchSegment(
                          activeTrack.target_lang,
                          seg.utt_id,
                          "accept"
                        )
                      }
                    >
                      Accept L5 Overflow
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
