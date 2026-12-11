"""
data_loader.py - Phase 3 ka shared data loader (classifier scripts 11, 12 isay import karti hain)

Ye kya karta hai:
  1. annotations/dataset_index.csv se sirf include=True videos (636) leta hai.
  2. features/processed/<video_id>.npy (T, 392) load kar ke sirf signing wala hissa
     arr[trim_start:trim_end] leta hai (trim_end exclusive; idle frames hat jate hain).
  3. Hand-shape columns (lhshape_*, rhshape_*) ko [-3, 3] par clip karta hai: 99.9% values
     +-3 ke andar hain; is se bahar wale ikka dukka outliers (ghalat hand size) model ko
     kharab na karein.
  4. drop_pose_z=True ho to pose_*_z columns hata deta hai (MediaPipe pose ka z kam reliable
     hai, -7 tak values; is option se dono tareeqe compare ho sakte hain).
  5. Labels: sentence_id -> 0..39 (sorted, maslan BANK-01 = 0), domain -> 0..3 (sorted),
     signer (S03..S08) LOSO folds ke liye.
  6. truncated_start = reports/preprocessing_report.csv ka active_at_start (recording shuru
     hote waqt signing pehle se jaari thi). Results mein in videos ki accuracy alag dekhi jati hai.
features/ ko sirf parha jata hai, kuch likha nahi jata.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from common import ANN_DIR, REPORTS_DIR, ROOT

PROC_DIR = ROOT / "features" / "processed"
INDEX_CSV = ANN_DIR / "dataset_index.csv"
PREP_REPORT = REPORTS_DIR / "preprocessing_report.csv"
SHAPE_CLIP = 3.0


@dataclass
class Dataset:
    X: list                      # list of (T_i, D) float32 arrays (trimmed)
    meta: pd.DataFrame           # video_id, signer, domain, sentence_id, take, y, y_domain, truncated_start
    feature_names: list
    sentences: list              # index -> sentence_id
    domains: list                # index -> domain
    sent_domain: np.ndarray = field(default=None)   # sentence index -> domain index

    @property
    def y(self):
        return self.meta["y"].to_numpy()

    @property
    def signers(self):
        return self.meta["signer"].to_numpy()


def load_dataset(drop_pose_z=False, include_only=True):
    names = (PROC_DIR / "feature_names.txt").read_text(encoding="utf-8").split()
    idx = pd.read_csv(INDEX_CSV, encoding="utf-8-sig")
    if include_only:
        idx = idx[idx["include"].astype(bool)]
    idx = idx.sort_values("video_id").reset_index(drop=True)

    prep = pd.read_csv(PREP_REPORT)[["video_id", "active_at_start"]]
    idx = idx.merge(prep, on="video_id", how="left")
    idx["truncated_start"] = idx["active_at_start"].fillna(False).astype(bool)

    shape_cols = np.array([n.startswith(("lhshape_", "rhshape_")) for n in names])
    keep = np.array([not (drop_pose_z and n.startswith("pose_") and n.endswith("_z")) for n in names])

    X = []
    for r in idx.itertuples():
        a = np.load(PROC_DIR / f"{r.video_id}.npy")[int(r.trim_start):int(r.trim_end)]
        a = a.copy()
        a[:, shape_cols] = np.clip(a[:, shape_cols], -SHAPE_CLIP, SHAPE_CLIP)
        X.append(a[:, keep].astype(np.float32))

    sentences = sorted(idx["sentence_id"].unique())
    domains = sorted(idx["domain"].unique())
    s2i = {s: i for i, s in enumerate(sentences)}
    d2i = {d: i for i, d in enumerate(domains)}
    meta = idx[["video_id", "signer", "domain", "sentence_id", "take", "truncated_start"]].copy()
    meta["y"] = meta["sentence_id"].map(s2i)
    meta["y_domain"] = meta["domain"].map(d2i)
    sent_domain = np.array([d2i[s.split("-")[0]] for s in sentences])
    return Dataset(X, meta, [n for n, k in zip(names, keep) if k], sentences, domains, sent_domain)


def loso_folds(signers):
    """Leave-One-Signer-Out: har signer ek dafa test."""
    return [(s, signers != s, signers == s) for s in sorted(set(signers))]


def take_split(meta):
    """Signer-dependent split: T1-T3 train, T4 test."""
    return meta["take"].to_numpy() != "T4", meta["take"].to_numpy() == "T4"
