import React, { useMemo, useRef, useState } from "react";

interface Props {
  jobId: string;
  targetLang: string;
  uttId?: string;
}

/**
 * Blind ABX preference test: A = source, B = dub, X = a hidden copy of one of
 * them. The rater answers "X sounds like A / B / tie". Votes are the only
 * source of human MOS in this project; they are stored via POST /v1/abx.
 */
export const AbxPanel: React.FC<Props> = ({ jobId, targetLang, uttId = "" }) => {
  const aRef = useRef<HTMLAudioElement>(null);
  const bRef = useRef<HTMLAudioElement>(null);
  const xRef = useRef<HTMLAudioElement>(null);
  const [trial, setTrial] = useState(0);
  const [xIsA, setXIsA] = useState(true);
  const [votes, setVotes] = useState<string[]>([]);
  const [submitting, setSubmitting] = useState(false);

  const sourceUrl = `/v1/media/${jobId}/source.mp4`;
  const dubUrl = `/v1/media/${jobId}/dub_${targetLang}.mp4`;
  const xUrl = useMemo(() => (xIsA ? sourceUrl : dubUrl), [xIsA, sourceUrl, dubUrl]);

  const play = (ref: React.RefObject<HTMLAudioElement>) => {
    [aRef, bRef, xRef].forEach((r) => r.current?.pause());
    const el = ref.current;
    if (el) {
      el.currentTime = 0;
      void el.play();
    }
  };

  const newTrial = () => {
    setXIsA(Math.random() < 0.5);
    setTrial((t) => t + 1);
  };

  const vote = async (choice: "A" | "B" | "tie") => {
    setSubmitting(true);
    try {
      const resp = await fetch("/v1/abx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          target_lang: targetLang,
          utt_id: uttId,
          choice,
          reference: "source-vs-dub",
        }),
      });
      if (resp.ok) {
        const truth = xIsA ? "A" : "B";
        setVotes((v) => [...v, `${choice === "tie" ? "tie" : choice === truth ? "correct" : "wrong"}`]);
        newTrial();
      }
    } finally {
      setSubmitting(false);
    }
  };

  const correct = votes.filter((v) => v === "correct").length;
  const total = votes.filter((v) => v !== "tie").length;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <h3 style={{ margin: 0 }}>ABX Preference Test ({targetLang.toUpperCase()})</h3>
      <p style={{ margin: 0, fontSize: 12, opacity: 0.75 }}>
        Listen blind. A = source voice, B = dubbed voice, X = one of them. Which does X sound like?
      </p>
      <div style={{ display: "flex", gap: 8 }}>
        <button onClick={() => play(aRef)}>▶ Play A (source)</button>
        <button onClick={() => play(bRef)}>▶ Play B (dub)</button>
        <button onClick={() => play(xRef)}>▶ Play X (blind)</button>
      </div>
      <div style={{ display: "flex", gap: 8 }}>
        <button disabled={submitting} onClick={() => vote("A")}>X sounds like A</button>
        <button disabled={submitting} onClick={() => vote("B")}>X sounds like B</button>
        <button disabled={submitting} onClick={() => vote("tie")}>Can't tell (tie)</button>
      </div>
      <div style={{ fontSize: 12, opacity: 0.8 }}>
        Trial {trial + 1} · score {correct}/{total || 0} identifiable
        {votes.length > 0 && ` · last: ${votes[votes.length - 1]}`}
      </div>
      <audio ref={aRef} src={sourceUrl} preload="none" />
      <audio ref={bRef} src={dubUrl} preload="none" />
      <audio ref={xRef} src={xUrl} preload="none" />
    </div>
  );
};
