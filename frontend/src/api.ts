// Backend (app/server.py) ke types aur calls.

export interface VideoItem {
  name: string;
  signer: string | null;
  sentence_id: string | null;
  take: string | null;
  honest_test: boolean;
}

export interface Token {
  sign: string;
  confidence: number; // %
  start_s: number;
  end_s: number;
}

export interface Candidate {
  id: string;
  prob: number; // %
  urdu: string;
  english: string;
}

export interface AlignOp {
  op: "ok" | "sub" | "del" | "ins";
  ref: string | null;
  hyp: string | null;
}

export interface Truth {
  video_id: string;
  gloss: string;
  sentence_id: string;
  S: number;
  D: number;
  I: number;
  N: number;
  wer: number; // %
  exact: boolean;
  head_correct: boolean;
  in_training: boolean;
  excluded: boolean;
  alignment: AlignOp[];
}

export interface RecognizeResult {
  id: string;
  name: string;
  signer: string | null;
  signer_known: boolean;
  gloss: string;
  tokens: Token[];
  top3: Candidate[];
  truth: Truth | null;
  timings: { extraction: number; preprocessing: number; model: number; total: number };
  frames: number;
  trim: [number, number];
  video_url: string;
  overlay_url: string | null;
}

export interface ModelInfo {
  name: string;
  architecture: string[];
  training: {
    videos: number;
    signers: string[];
    test: string;
    epochs: number;
    seeds: number[];
    options: string[];
  };
  results: { setup: string; wer: number; sentence_acc?: number; approx?: boolean }[];
  vocab_size: number;
  n_sentences: number;
}

async function asJson<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j?.detail) msg = String(j.detail);
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const getModelInfo = () => fetch("/api/model-info").then((r) => asJson<ModelInfo>(r));
export const getVideos = () => fetch("/api/videos").then((r) => asJson<VideoItem[]>(r));

export function recognize(src: { name?: string; file?: File }): Promise<RecognizeResult> {
  const fd = new FormData();
  if (src.file) fd.append("file", src.file);
  else if (src.name) fd.append("name", src.name);
  return fetch("/api/recognize", { method: "POST", body: fd }).then((r) => asJson<RecognizeResult>(r));
}
