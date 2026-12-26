import React, { useEffect, useRef, useState } from "react";

interface Props {
  jobId: string;
  relPath: string;
  height?: number;
  color?: string;
}

/**
 * Waveform of a job artifact served by /v1/media. `relPath` is relative to the
 * job output directory, e.g. "work/segments/hi/utt_001.wav" or "dub_hi.mp4".
 */
export const WaveformView: React.FC<Props> = ({
  jobId,
  relPath,
  height = 64,
  color = "#38bdf8",
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [error, setError] = useState<string>("");

  useEffect(() => {
    let cancelled = false;
    setError("");
    const draw = async () => {
      try {
        const resp = await fetch(`/v1/media/${jobId}/${relPath}`);
        if (!resp.ok) throw new Error(`media ${relPath} not found (${resp.status})`);
        const buf = await resp.arrayBuffer();
        const ctx = new (window.AudioContext || (window as any).webkitAudioContext)();
        const decoded = await ctx.decodeAudioData(buf);
        await ctx.close();
        if (cancelled) return;
        const data = decoded.getChannelData(0);
        const canvas = canvasRef.current;
        if (!canvas) return;
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 600;
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        const g = canvas.getContext("2d");
        if (!g) return;
        g.scale(dpr, dpr);
        g.clearRect(0, 0, width, height);
        g.fillStyle = color;
        const step = Math.max(1, Math.floor(data.length / width));
        for (let x = 0; x < width; x++) {
          let peak = 0;
          for (let j = 0; j < step; j++) {
            const v = Math.abs(data[x * step + j] || 0);
            if (v > peak) peak = v;
          }
          const h = Math.max(1, peak * height);
          g.fillRect(x, (height - h) / 2, 1, h);
        }
      } catch (e: any) {
        if (!cancelled) setError(String(e?.message || e));
      }
    };
    if (jobId && relPath) draw();
    return () => {
      cancelled = true;
    };
  }, [jobId, relPath, height, color]);

  return (
    <div style={{ width: "100%" }}>
      <canvas ref={canvasRef} style={{ width: "100%", height }} />
      {error && <div style={{ color: "#f87171", fontSize: 11 }}>{error}</div>}
    </div>
  );
};
