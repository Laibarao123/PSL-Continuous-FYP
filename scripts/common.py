"""
common.py - Phase 1 scripts ki shared settings.

Yahan project ke paths, signers/domains/sentences/takes ki list aur video naam
ka regex pattern ek jagah rakha hai, taake har script same definition use kare.
Ye file khud kuch nahi chalati.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_videos"
ANN_DIR = ROOT / "annotations"
REPORTS_DIR = ROOT / "reports"
GLOSS_XLSX = ANN_DIR / "gloss_annotations.xlsx"
VIDEOS_CSV = ANN_DIR / "videos.csv"

SIGNERS = ["S03", "S04", "S07", "S08"]
DOMAINS = ["HOSP", "NADRA", "BANK", "TRANS"]
SENTENCES = [f"{i:02d}" for i in range(1, 11)]
TAKES = ["T1", "T2", "T3", "T4"]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

# Sahi naam: S03_BANK01_T1.mp4
NAME_RE = re.compile(
    r"^(?P<signer>S\d{2})_(?P<domain>HOSP|NADRA|BANK|TRANS)(?P<sent>0[1-9]|10)_(?P<take>T[1-4])\.mp4$"
)


def parse_name(filename):
    """Agar naam format mein hai to dict (signer, domain, sent, take) warna None."""
    m = NAME_RE.match(filename)
    return m.groupdict() if m else None


def list_videos():
    """raw_videos/ (sub-folders samait) ki saari video files, sorted."""
    return sorted(p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
