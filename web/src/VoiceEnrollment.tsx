import React, { useState } from "react";

interface EnrolledRecord {
  speaker_id: string;
  subject_id: string;
  display_name: string;
  avg_pitch_hz: number;
  speaking_rate: number;
  passport: {
    passport_id: string;
    subject_id: string;
    consent_artifact_uri: string;
    consent_unix: number;
    expires_unix: number;
    allowed_langs: string[];
    allowed_uses: string[];
    watermark_payload: string;
    synthetic_disclosure: boolean;
    signature?: string;
  };
}

interface VoiceEnrollmentProps {
  voices: EnrolledRecord[];
  onEnrollSuccess: () => Promise<void>;
}

const ALL_V1_LANGS = [
  "en", "hi", "es", "fr", "de", "ja", "zh",
  "ar", "pt", "ko", "id", "ta", "te", "bn",
];

export const VoiceEnrollment: React.FC<VoiceEnrollmentProps> = ({
  voices,
  onEnrollSuccess,
}) => {
  const [subjectId, setSubjectId] = useState("alice_speaker");
  const [consentUri, setConsentUri] = useState(
    "consent://signed/alice_speaker_consent_2026.pdf"
  );
  const [selectedLangs, setSelectedLangs] = useState<string[]>(ALL_V1_LANGS);
  const [disclosure, setDisclosure] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const toggleLang = (code: string) => {
    setSelectedLangs((prev) =>
      prev.includes(code) ? prev.filter((x) => x !== code) : [...prev, code]
    );
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setErrorMsg(null);
    setSuccessMsg(null);

    try {
      const resp = await fetch("/v1/voices/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subject_id: subjectId,
          consent_artifact_uri: consentUri,
          allowed_langs: selectedLangs,
          allowed_uses: ["dubbing", "education", "accessibility"],
          synthetic_disclosure: disclosure,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || "Enrollment rejected by safety gate");
      }
      const data = await resp.json();
      setSuccessMsg(
        `Enrolled VoicePassport ${data.passport_id} (${data.watermark_payload})`
      );
      await onEnrollSuccess();
    } catch (err: any) {
      setErrorMsg(err.message || String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="voice-enrollment-grid">
      {/* Left: Enrollment Form */}
      <div className="enroll-form-card">
        <h2 className="section-heading">
          Consented VoicePassport Enrollment (Stage 7 &amp; 14 Gate)
        </h2>
        <p className="section-sub">
          Voice cloning is strictly gated on a signed{" "}
          <code>VoicePassport</code> with{" "}
          <code>synthetic_disclosure = true</code> and a cryptographic{" "}
          <code>AudioSeal</code> watermark payload.
        </p>

        <form onSubmit={handleSubmit} className="enroll-form">
          <label className="form-label">
            Subject Identifier
            <input
              type="text"
              className="form-input"
              value={subjectId}
              onChange={(e) => setSubjectId(e.target.value)}
              placeholder="e.g. alice_speaker"
              required
            />
          </label>

          <label className="form-label">
            Signed Consent Artifact URI / File
            <input
              type="text"
              className="form-input"
              value={consentUri}
              onChange={(e) => setConsentUri(e.target.value)}
              placeholder="consent://signed/alice_consent.pdf"
              required
            />
          </label>

          <div className="form-label">
            Authorized Target Languages (v1 14 Languages)
            <div className="lang-checkbox-grid">
              {ALL_V1_LANGS.map((code) => (
                <button
                  key={code}
                  type="button"
                  className={`lang-toggle-btn ${
                    selectedLangs.includes(code) ? "selected" : ""
                  }`}
                  onClick={() => toggleLang(code)}
                >
                  {code.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={disclosure}
              onChange={(e) => setDisclosure(e.target.checked)}
            />
            <span>
              Mandatory <code>synthetic_disclosure = true</code> (Required by
              timeline.proto contract &amp; C2PA)
            </span>
          </label>

          {errorMsg && <div className="alert-box error">{errorMsg}</div>}
          {successMsg && <div className="alert-box success">{successMsg}</div>}

          <button type="submit" className="primary-btn" disabled={submitting}>
            {submitting
              ? "Extracting 256-d ECAPA Voiceprint & Signing..."
              : "Enroll Speaker & Issue Signed VoicePassport"}
          </button>
        </form>
      </div>

      {/* Right: Registered VoicePassports Store */}
      <div className="enrolled-list-card">
        <h2 className="section-heading">
          Signed VoicePassport Registry ({voices.length})
        </h2>
        <div className="passports-scroll">
          {voices.map((v) => (
            <div key={v.passport.passport_id} className="passport-item">
              <div className="passport-top">
                <div>
                  <strong>{v.display_name}</strong>{" "}
                  <span className="mono-badge">{v.speaker_id}</span>
                </div>
                <span className="status-badge passed">
                  HMAC Verified • Disclosure:{" "}
                  {v.passport.synthetic_disclosure ? "TRUE" : "FALSE"}
                </span>
              </div>
              <div className="passport-meta-grid">
                <div>
                  <span className="meta-k">Passport ID:</span>{" "}
                  <code>{v.passport.passport_id}</code>
                </div>
                <div>
                  <span className="meta-k">Avg Pitch / Rate:</span>{" "}
                  {v.avg_pitch_hz.toFixed(1)} Hz / {v.speaking_rate.toFixed(1)}{" "}
                  syll/s
                </div>
                <div>
                  <span className="meta-k">Consent URI:</span>{" "}
                  <code>{v.passport.consent_artifact_uri}</code>
                </div>
                <div>
                  <span className="meta-k">AudioSeal Payload:</span>{" "}
                  <code>{v.passport.watermark_payload}</code>
                </div>
                <div>
                  <span className="meta-k">Allowed Langs:</span>{" "}
                  {v.passport.allowed_langs.map((l) => l.toUpperCase()).join(", ")}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
