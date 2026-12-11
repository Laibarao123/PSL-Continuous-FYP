// Searchable dropdown: raw_videos ki list, S04 T4 par "honest test" badge.
import { useEffect, useMemo, useRef, useState } from "react";
import type { VideoItem } from "../api";
import { Badge } from "./ui";

export default function VideoPicker({ videos, value, onChange }: {
  videos: VideoItem[]; value: string | null; onChange: (name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [onlyHonest, setOnlyHonest] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const list = useMemo(() => {
    const tokens = q.trim().toUpperCase().split(/\s+/).filter(Boolean);
    return videos.filter((v) => (!onlyHonest || v.honest_test) &&
      tokens.every((t) => v.name.toUpperCase().includes(t)));
  }, [videos, q, onlyHonest]);

  const selected = videos.find((v) => v.name === value);

  return (
    <div ref={box} className="relative">
      <button type="button" onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between rounded-xl border border-slate-300 bg-white px-4 py-3 text-left hover:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200">
        <span className="flex items-center gap-2">
          <span className="font-medium text-slate-800">{selected ? selected.name : "Select a video"}</span>
          {selected?.honest_test && <Badge>honest test</Badge>}
        </span>
        <svg className="h-4 w-4 text-slate-400" viewBox="0 0 20 20" fill="currentColor" aria-hidden>
          <path d="M5.3 7.3a1 1 0 0 1 1.4 0L10 10.6l3.3-3.3a1 1 0 1 1 1.4 1.4l-4 4a1 1 0 0 1-1.4 0l-4-4a1 1 0 0 1 0-1.4z" />
        </svg>
      </button>
      {open && (
        <div className="absolute z-20 mt-2 w-full rounded-xl border border-slate-200 bg-white p-2 shadow-card">
          <input autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search, e.g. S04 BANK T4"
            className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none" />
          <label className="mt-2 flex cursor-pointer items-center gap-2 px-1 text-xs text-slate-600">
            <input type="checkbox" checked={onlyHonest} onChange={(e) => setOnlyHonest(e.target.checked)}
              className="accent-brand-700" />
            Show only honest-test videos (S04 T4, not seen in training)
          </label>
          <ul className="mt-2 max-h-72 overflow-y-auto" role="listbox">
            {list.slice(0, 300).map((v) => (
                <li key={v.name}>
                  <button type="button" role="option" aria-selected={v.name === value}
                    onClick={() => { onChange(v.name); setOpen(false); }}
                    className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm hover:bg-brand-50 ${
                      v.name === value ? "bg-brand-50 text-brand-800" : "text-slate-700"}`}>
                    <span className="font-mono">{v.name}</span>
                    {v.honest_test && <Badge>honest test</Badge>}
                  </button>
                </li>
            ))}
            {list.length === 0 && <li className="px-3 py-4 text-center text-sm text-slate-500">No videos match.</li>}
          </ul>
        </div>
      )}
    </div>
  );
}
