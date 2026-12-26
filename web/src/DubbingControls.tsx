import React from "react";

interface Props {
  register: number;
  onRegisterChange: (value: number) => void;
  accent?: number;
  onAccentChange?: (value: number) => void;
  targetLocale?: string;
  onTargetLocaleChange?: (locale: string) => void;
}

const LOCALES = [
  "es-ES", "es-MX", "pt-BR", "pt-PT", "fr-FR", "de-DE", "hi-IN",
  "ja-JP", "zh-CN", "ko-KR", "ar-SA", "id-ID", "ta-IN", "te-IN", "bn-BD",
];

/** Register + accent controls. Register is wired end-to-end; accent is AccentDial (experimental). */
export const DubbingControls: React.FC<Props> = ({
  register,
  onRegisterChange,
  accent = 0,
  onAccentChange,
  targetLocale = "hi-IN",
  onTargetLocaleChange,
}) => {
  return (
    <div style={{ display: "flex", gap: 18, alignItems: "center", flexWrap: "wrap" }}>
      <label style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12 }}>
        <span>Register</span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={register}
          onChange={(e) => onRegisterChange(Number(e.target.value))}
          style={{ width: 130 }}
        />
        <span style={{ opacity: 0.7, width: 72 }}>
          {register.toFixed(2)} {register <= 0.35 ? "(formal)" : register >= 0.65 ? "(street)" : "(neutral)"}
        </span>
      </label>

      <label style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12 }}>
        <span>Target locale</span>
        <select
          value={targetLocale}
          onChange={(e) => onTargetLocaleChange?.(e.target.value)}
          style={{ background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 6, padding: "3px 6px" }}
        >
          {LOCALES.map((code) => (
            <option key={code} value={code}>{code}</option>
          ))}
        </select>
      </label>

      <label
        title="AccentDial interpolates the render embedding toward the target-language carrier voice. Identity QC still measures cos(SE(dub), SE(ref)) against the unblended speaker."
        style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12, opacity: 0.85 }}
      >
        <span>Accent flavour</span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={accent}
          onChange={(e) => onAccentChange?.(Number(e.target.value))}
          style={{ width: 90 }}
        />
        <span style={{ opacity: 0.7, width: 88 }}>
          {accent.toFixed(2)} {accent > 0 ? "(experimental)" : "(off)"}
        </span>
      </label>
    </div>
  );
};
