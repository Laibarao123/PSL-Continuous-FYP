// Drag-and-drop upload (mp4 / mov / avi).
import { useRef, useState } from "react";

const OK = [".mp4", ".mov", ".avi"];

export default function UploadBox({ file, onFile }: { file: File | null; onFile: (f: File | null) => void }) {
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const take = (f: File | undefined) => {
    if (!f) return;
    const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
    if (!OK.includes(ext)) { setErr("Only MP4, MOV or AVI files are supported."); return; }
    setErr(null);
    onFile(f);
  };

  return (
    <div>
      <div
        role="button" tabIndex={0}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); take(e.dataTransfer.files[0]); }}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
          drag ? "border-brand-500 bg-brand-50" : "border-slate-300 bg-slate-50 hover:border-brand-500"}`}>
        <svg className="mb-2 h-8 w-8 text-brand-700" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
          <path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        {file ? (
          <p className="text-sm"><span className="font-medium text-slate-800">{file.name}</span>
            <span className="text-slate-500"> · {(file.size / 1e6).toFixed(1)} MB</span></p>
        ) : (
          <p className="text-sm text-slate-600"><span className="font-medium text-brand-700">Click to choose</span> or drag a video here</p>
        )}
        <p className="mt-1 text-xs text-slate-500">MP4, MOV or AVI · name it like S04_BANK01_T4.mp4 to get an evaluation</p>
        <input ref={input} type="file" accept=".mp4,.mov,.avi,video/mp4,video/quicktime,video/x-msvideo" className="hidden"
          onChange={(e) => take(e.target.files?.[0])} />
      </div>
      {err && <p className="mt-2 text-sm text-rose-600">{err}</p>}
    </div>
  );
}
