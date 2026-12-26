import React, { useEffect, useState } from "react";
import { DubProject, JobStatus, normalizeStrategyLabel } from "./types";
import { TimelineEditor } from "./TimelineEditor";
import { ReviewQueue } from "./ReviewQueue";
import { VoiceEnrollment } from "./VoiceEnrollment";
import { UploadDropzone } from "./UploadDropzone";
import { DubbingControls } from "./DubbingControls";
import { WaveformView } from "./WaveformView";
import { AbxPanel } from "./AbxPanel";

const ALL_LANGS = [
  "hi", "es", "ja", "fr", "de", "zh", "ar", "pt", "ko", "id", "ta", "te", "bn", "en",
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<"editor" | "review" | "voices" | "abx">(
    "editor"
  );
  const [jobs, setJobs] = useState<JobStatus[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>("");
  const [project, setProject] = useState<DubProject | null>(null);
  const [selectedLang, setSelectedLang] = useState<string>("hi");
  const [voices, setVoices] = useState<any[]>([]);
  const [patchingUttId, setPatchingUttId] = useState<string | null>(null);

  // New Job Launcher state
  const [newLangs, setNewLangs] = useState<string[]>(["hi", "es", "ja"]);
  const [newProfile, setNewProfile] = useState<string>("fast");
  const [newVoice, setNewVoice] = useState<string>("auto");
  const [inputPath, setInputPath] = useState<string | null>(null);
  const [register, setRegister] = useState<number>(0.65);
  const [accent, setAccent] = useState<number>(0);
  const [targetLocale, setTargetLocale] = useState<string>("hi-IN");
  const [launching, setLaunching] = useState<boolean>(false);
  const [liveProgress, setLiveProgress] = useState<{
    stage: string;
    progress: number;
    message: string;
  } | null>(null);

  const fetchJobs = async (autoSelectFirst = false) => {
    try {
      const resp = await fetch("/v1/jobs");
      if (resp.ok) {
        const list: JobStatus[] = await resp.json();
        setJobs(list);
        if (autoSelectFirst && list.length > 0 && !selectedJobId) {
          setSelectedJobId(list[0].job_id);
        }
      }
    } catch (e) {
      console.error("Failed to fetch jobs:", e);
    }
  };

  const fetchVoices = async () => {
    try {
      const resp = await fetch("/v1/voices");
      if (resp.ok) {
        setVoices(await resp.json());
      }
    } catch (e) {
      console.error("Failed to fetch voices:", e);
    }
  };

  const fetchTimeline = async (jobId: string) => {
    if (!jobId) return;
    try {
      const resp = await fetch(`/v1/jobs/${jobId}/timeline`);
      if (resp.ok) {
        const data: DubProject = await resp.json();
        setProject(data);
        if (
          data.tracks &&
          data.tracks.length > 0 &&
          !data.tracks.some((t) => t.target_lang === selectedLang)
        ) {
          setSelectedLang(data.tracks[0].target_lang);
        }
      }
    } catch (e) {
      console.error("Failed to fetch timeline:", e);
    }
  };

  useEffect(() => {
    fetchJobs(true);
    fetchVoices();
  }, []);

  useEffect(() => {
    if (selectedJobId) {
      fetchTimeline(selectedJobId);
    }
  }, [selectedJobId]);

  const handleLaunchJob = async () => {
    if (newLangs.length === 0) return;
    setLaunching(true);
    setLiveProgress({
      stage: "queued",
      progress: 0.02,
      message: "Submitting Auto-Dub DAG job...",
    });

    try {
      const resp = await fetch("/v1/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          input_path: inputPath || undefined,
          target_langs: newLangs,
          quality: newProfile,
          voice: newVoice,
          register_dial: register,
          accent_dial: accent,
        }),
      });
      if (!resp.ok) throw new Error("Failed to create job");
      const created: JobStatus = await resp.json();

      // Connect WebSocket for live progress stream
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/v1/jobs/${created.job_id}/stream`;
      const ws = new WebSocket(wsUrl);

      ws.onmessage = async (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.stage && msg.stage !== "heartbeat") {
            setLiveProgress({
              stage: msg.stage,
              progress: Number(msg.progress || 0),
              message: msg.message || msg.stage,
            });
          }
          if (msg.stage === "done" || msg.stage === "error") {
            ws.close();
            await fetchJobs(false);
            setSelectedJobId(created.job_id);
            await fetchTimeline(created.job_id);
            setLaunching(false);
            setTimeout(() => setLiveProgress(null), 1500);
          }
        } catch {
          // ignore
        }
      };

      ws.onerror = async () => {
        await fetchJobs(false);
        setSelectedJobId(created.job_id);
        setLaunching(false);
        setLiveProgress(null);
      };
    } catch (e) {
      console.error(e);
      setLaunching(false);
      setLiveProgress(null);
    }
  };

  const handlePatchSegment = async (
    targetLang: string,
    uttId: string,
    action: "retranslate" | "resynth" | "accept",
    textTgt?: string,
    startSec?: number,
    endSec?: number
  ) => {
    if (!selectedJobId) return;
    setPatchingUttId(uttId);
    try {
      const resp = await fetch(`/v1/timeline/${selectedJobId}/patch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_lang: targetLang,
          utt_id: uttId,
          action,
          text_tgt: textTgt,
          start_sec: startSec,
          end_sec: endSec,
        }),
      });
      if (resp.ok) {
        const updated: DubProject = await resp.json();
        setProject(updated);
        await fetchJobs(false);
      }
    } finally {
      setPatchingUttId(null);
    }
  };

  const totalReviewFlags = (project?.tracks || []).reduce(
    (acc, t) =>
      acc +
      (t.segments || []).filter(
        (s) => normalizeStrategyLabel(s.fit_strategy) === "FIT_OVERFLOW"
      ).length,
    0
  );

  const toggleNewLang = (code: string) => {
    setNewLangs((prev) =>
      prev.includes(code) ? prev.filter((x) => x !== code) : [...prev, code]
    );
  };

  return (
    <div className="app-shell">
      {/* Top Studio Header */}
      <header className="studio-header">
        <div className="brand-block">
          <div className="brand-logo">AD</div>
          <div>
            <h1 className="brand-title">
              Auto-Dub Studio <span className="v-tag">v1.0 C++20 AVX2</span>
            </h1>
            <p className="brand-sub">
              Isometric L1–L5 Timeline Lock (40/120/250 ms budget) • VoicePassport Consent •
              AudioSeal + C2PA
            </p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="studio-tabs">
          <button
            className={`tab-btn ${activeTab === "editor" ? "active" : ""}`}
            onClick={() => setActiveTab("editor")}
          >
            Timeline Lock Editor
          </button>
          <button
            className={`tab-btn ${activeTab === "review" ? "active" : ""}`}
            onClick={() => setActiveTab("review")}
          >
            Needs Review Queue
            {totalReviewFlags > 0 && (
              <span className="tab-badge-warn">{totalReviewFlags}</span>
            )}
          </button>
          <button
            className={`tab-btn ${activeTab === "voices" ? "active" : ""}`}
            onClick={() => setActiveTab("voices")}
          >
            VoicePassports ({voices.length})
          </button>
          <button
            className={`tab-btn ${activeTab === "abx" ? "active" : ""}`}
            onClick={() => setActiveTab("abx")}
          >
            ABX Panel
          </button>
        </nav>

        {/* Job Selector */}
        <div className="job-selector-box">
          <span className="selector-label">Active Project:</span>
          <select
            className="job-select"
            value={selectedJobId}
            onChange={(e) => setSelectedJobId(e.target.value)}
          >
            {jobs.map((j) => (
              <option key={j.job_id} value={j.job_id}>
                {j.job_id} ({j.target_langs.join(",").toUpperCase()}) —{" "}
                {j.status.toUpperCase()} [RTF {j.rtf.toFixed(3)}]
              </option>
            ))}
          </select>
        </div>
      </header>

      {/* Quick Dubbing Job Launcher Bar */}
      <section className="launcher-bar">
        <div className="launcher-group">
          <UploadDropzone value={inputPath} onChange={setInputPath} />
        </div>
        <div className="launcher-group">
          <DubbingControls
            register={register}
            onRegisterChange={setRegister}
            accent={accent}
            onAccentChange={setAccent}
            targetLocale={targetLocale}
            onTargetLocaleChange={setTargetLocale}
          />
        </div>
        <div className="launcher-group">
          <span className="launcher-label">Target Languages:</span>
          <div className="mini-lang-pills">
            {ALL_LANGS.map((code) => (
              <button
                key={code}
                type="button"
                className={`mini-lang-btn ${
                  newLangs.includes(code) ? "on" : ""
                }`}
                onClick={() => toggleNewLang(code)}
              >
                {code.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="launcher-controls">
          <select
            className="mini-select"
            value={newProfile}
            onChange={(e) => setNewProfile(e.target.value)}
          >
            <option value="fast">Profile: Fast (INT8)</option>
            <option value="quality">Profile: Quality (PSOLA/FP16)</option>
            <option value="realtime">Profile: Realtime</option>
          </select>

          <select
            className="mini-select"
            value={newVoice}
            onChange={(e) => setNewVoice(e.target.value)}
          >
            <option value="auto">Voice: Auto Consented</option>
            {voices.map((v) => (
              <option key={v.subject_id} value={v.subject_id}>
                Voice: {v.display_name}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="launch-btn"
            disabled={launching || newLangs.length === 0}
            onClick={handleLaunchJob}
          >
            {launching ? "Running DAG..." : "+ Run Auto-Dub Job"}
          </button>
        </div>
      </section>

      {/* Live WebSocket Stage Progress Banner */}
      {liveProgress && (
        <div className="ws-progress-banner">
          <div className="ws-progress-info">
            <strong>
              Live WebSocket Stream [{liveProgress.stage.toUpperCase()}]
            </strong>
            <span>{liveProgress.message}</span>
            <span>{Math.round(liveProgress.progress * 100)}%</span>
          </div>
          <div className="ws-progress-track">
            <div
              className="ws-progress-fill"
              style={{ width: `${Math.round(liveProgress.progress * 100)}%` }}
            />
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <main className="studio-main">
        {activeTab === "editor" && project && (
          <TimelineEditor
            jobId={selectedJobId}
            project={project}
            selectedLang={selectedLang}
            onSelectLang={setSelectedLang}
            onPatchSegment={handlePatchSegment}
            patchingUttId={patchingUttId}
          />
        )}

        {activeTab === "review" && project && (
          <ReviewQueue
            jobId={selectedJobId}
            project={project}
            onPatchSegment={handlePatchSegment}
            patchingUttId={patchingUttId}
          />
        )}

        {activeTab === "voices" && (
          <VoiceEnrollment voices={voices} onEnrollSuccess={fetchVoices} />
        )}

        {activeTab === "abx" && selectedJobId && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <AbxPanel jobId={selectedJobId} targetLang={selectedLang} />
            <div>
              <h4 style={{ margin: "0 0 6px" }}>Dub waveform ({selectedLang.toUpperCase()})</h4>
              <WaveformView jobId={selectedJobId} relPath={`work/mixed_${selectedLang}_48k.wav`} />
            </div>
          </div>
        )}
      </main>
    </div>
  );
};
