import React, { useState } from "react";
import { DubProject, DubSegment, Utterance, normalizeStrategyLabel } from "./types";

interface ReviewQueueProps {
  jobId: string;
  project: DubProject;
  onPatchSegment: (
    targetLang: string,
    uttId: string,
    action: "retranslate" | "resynth" | "accept",
    textTgt?: string
  ) => Promise<void>;
  patchingUttId: string | null;
}

interface FlaggedItem {
  targetLang: string;
  segment: DubSegment;
  utterance?: Utterance;
}

export const ReviewQueue: React.FC<ReviewQueueProps> = ({
  jobId,
  project,
  onPatchSegment,
  patchingUttId,
}) => {
  const [customTexts, setCustomTexts] = useState<Record<string, string>>({});

  const uttMap: Record<string, Utterance> = {};
  (project.utterances || []).forEach((u) => {
    uttMap[u.utt_id] = u;
  });

  const flaggedItems: FlaggedItem[] = [];
  (project.tracks || []).forEach((t) => {
    (t.segments || []).forEach((seg) => {
      if (normalizeStrategyLabel(seg.fit_strategy) === "FIT_OVERFLOW") {
        flaggedItems.push({
          targetLang: t.target_lang,
          segment: seg,
          utterance: uttMap[seg.utt_id],
        });
      }
    });
  });

  return (
    <div className="review-queue-container">
      <div className="card-header-bar">
        <div>
          <h2 className="section-heading">
            L5 Overflow Human Review Queue (<code>needs_review</code>)
          </h2>
          <p className="section-sub">
            When L5 fires on &gt; 5% of segments, the pipeline emits a{" "}
            <code>needs_review</code> signal. Resolve each L5 overflow in 30
            seconds with 1-click L1 Concise Re-Translation, custom editing, or
            ducked overflow acceptance.
          </p>
        </div>
        <span
          className={`status-badge ${
            flaggedItems.length > 0 ? "needs-review" : "passed"
          }`}
        >
          {flaggedItems.length > 0
            ? `${flaggedItems.length} Segment(s) Awaiting Review`
            : "0 Pending Reviews — All Tracks Clean"}
        </span>
      </div>

      {flaggedItems.length === 0 ? (
        <div className="empty-review-banner">
          <h3>All Target Tracks Locked Within Quality Bars!</h3>
          <p>
            Every segment across {(project.tracks || []).length} target
            language(s) landed in L0–L4 without L5 overflow flags.
          </p>
        </div>
      ) : (
        <div className="review-cards-list">
          {flaggedItems.map(({ targetLang, segment, utterance }) => {
            const key = `${targetLang}_${segment.utt_id}`;
            const textVal =
              customTexts[key] !== undefined
                ? customTexts[key]
                : segment.text_tgt;
            const winDur = (segment.end_sec - segment.start_sec).toFixed(2);
            const isWorking = patchingUttId === segment.utt_id;

            return (
              <div key={key} className="review-item-card">
                <div className="review-item-header">
                  <span className="lang-badge-lg">
                    {targetLang.toUpperCase()}
                  </span>
                  <span className="seg-utt-id">{segment.utt_id}</span>
                  <span className="overflow-alert-pill">
                    L5 FIT_OVERFLOW • Raw TTS {segment.synth_duration_sec.toFixed(2)}s vs
                    Window {winDur}s
                  </span>
                  <span className="gap-info">
                    Silence Gap Borrowable:{" "}
                    {utterance?.gap?.borrowable_ms?.toFixed(0) || 0}ms
                  </span>
                </div>

                <div className="review-comparison-grid">
                  <div className="review-box">
                    <div className="box-label">
                      Source Utterance ({segment.start_sec.toFixed(2)}s –{" "}
                      {segment.end_sec.toFixed(2)}s)
                    </div>
                    <div className="box-text">{utterance?.text_src}</div>
                  </div>

                  <div className="review-box">
                    <div className="box-label">
                      Target Translation ({targetLang.toUpperCase()})
                    </div>
                    <input
                      type="text"
                      className="tgt-text-input"
                      value={textVal}
                      onChange={(e) =>
                        setCustomTexts((prev) => ({
                          ...prev,
                          [key]: e.target.value,
                        }))
                      }
                    />
                    <audio
                      controls
                      className="seg-audio-mini"
                      src={`/v1/media/${jobId}/work/segments/${targetLang}/${segment.utt_id}.wav`}
                    />
                  </div>
                </div>

                <div className="review-actions-row">
                  <button
                    type="button"
                    className="action-btn l1"
                    disabled={isWorking}
                    onClick={() =>
                      onPatchSegment(targetLang, segment.utt_id, "retranslate")
                    }
                  >
                    1. Auto Concise Re-Translate (L1)
                  </button>
                  <button
                    type="button"
                    className="action-btn l2"
                    disabled={isWorking}
                    onClick={() =>
                      onPatchSegment(
                        targetLang,
                        segment.utt_id,
                        "resynth",
                        textVal
                      )
                    }
                  >
                    2. Re-Synthesize Edited Text (L2/L3)
                  </button>
                  <button
                    type="button"
                    className="action-btn accept"
                    disabled={isWorking}
                    onClick={() =>
                      onPatchSegment(targetLang, segment.utt_id, "accept")
                    }
                  >
                    3. Accept Overflow + 20ms Crossfade Duck
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
