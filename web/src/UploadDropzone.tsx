import React, { useRef, useState } from "react";

interface Props {
  value: string | null;
  onChange: (path: string | null) => void;
}

/**
 * Source media picker. The API consumes a server-visible path, so in a browser we
 * show the picked filename and let the user type the workspace path; desktop
 * shells that expose `file.path` fill it automatically.
 */
export const UploadDropzone: React.FC<Props> = ({ value, onChange }) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [fileName, setFileName] = useState<string>("");
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    setFileName(file.name);
    const nativePath = (file as any).path as string | undefined;
    onChange(nativePath || "");
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        handleFiles(e.dataTransfer.files);
      }}
      onClick={() => inputRef.current?.click()}
      style={{
        border: `2px dashed ${dragging ? "#38bdf8" : "#334155"}`,
        borderRadius: 10,
        padding: "10px 14px",
        cursor: "pointer",
        minWidth: 240,
        background: dragging ? "rgba(56,189,248,0.08)" : "transparent",
      }}
      title="Drop a video/audio file, then confirm the server-visible path"
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/*,audio/*"
        hidden
        onChange={(e) => handleFiles(e.target.files)}
      />
      <div style={{ fontSize: 12, opacity: 0.85 }}>
        {fileName ? `Selected: ${fileName}` : "Drop source video/audio or click to browse"}
      </div>
      <input
        type="text"
        value={value ?? ""}
        placeholder="server-visible path (e.g. demo_output/input.mp4)"
        onClick={(e) => e.stopPropagation()}
        onChange={(e) => onChange(e.target.value || null)}
        style={{
          marginTop: 6,
          width: "100%",
          background: "#0f172a",
          color: "#e2e8f0",
          border: "1px solid #334155",
          borderRadius: 6,
          padding: "4px 8px",
          fontSize: 12,
        }}
      />
    </div>
  );
};
