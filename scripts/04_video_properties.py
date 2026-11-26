"""
04_video_properties.py - Har video ki technical properties (Phase 1, Step 4)

Ye script kya karti hai:
  1. OpenCV (cv2.VideoCapture) se har video kholti hai aur parhti hai:
       width, height (resolution), FPS, frame count (header wala), duration (sec),
       codec (FOURCC), file size.
  2. Video sach mein readable hai ya nahi, ye check karne ke liye saare frames decode
     karti hai (--fast option par sirf pehla, beech ka aur aakhri frame). Decode hue
     frames ki asal ginti "frames_decoded" mein jati hai, kyunke header ki frame count
     kabhi kabhi ghalat hoti hai. Jo video khul na sake ya frame na de -> readable=False.
  3. Outputs:
       reports/video_properties.csv          -> har video ki ek row
       reports/video_properties_summary.txt  -> resolutions/FPS ki ginti, duration stats,
                                                signer-wise aur domain-wise average duration,
                                                unreadable videos, outliers (bohat chhoti/lambi)
  Videos ko sirf PARHA jata hai; koi file modify nahi hoti.

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\04_video_properties.py [--fast]
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import pandas as pd

from common import RAW_DIR, REPORTS_DIR, VIDEOS_CSV, parse_name, list_videos

sys.stdout.reconfigure(encoding="utf-8")
FAST = "--fast" in sys.argv


def probe(path):
    info = parse_name(path.name) or {}
    row = {"video_id": path.stem, "file": path.relative_to(RAW_DIR).as_posix(),
           "signer": info.get("signer", ""), "domain": info.get("domain", ""),
           "size_mb": round(path.stat().st_size / 1e6, 2), "readable": False,
           "width": None, "height": None, "fps": None, "frames_header": None,
           "frames_decoded": None, "duration_s": None, "codec": "", "error": ""}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            row["error"] = "open failed"
            return row
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        row.update(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                   height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                   fps=round(fps, 3), frames_header=n,
                   codec="".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip())
        if FAST:
            ok_all = True
            for idx in (0, n // 2, max(n - 1, 0)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, _ = cap.read()
                ok_all &= ok
            decoded = n if ok_all else 0
        else:
            # Seek ke bajaye seedha parhte jao (variable-FPS phone videos mein aakhri
            # frame par seek fail ho jata hai, chahe video theek ho).
            decoded = failed = 0
            while cap.grab():
                ok, _ = cap.retrieve()
                decoded += 1
                failed += not ok
            if failed:
                row["error"] = f"{failed} frames decode failed"
        row["frames_decoded"] = decoded
        if decoded > 0 and fps > 0:
            row["readable"] = True
            row["duration_s"] = round(decoded / fps, 3)
        elif not row["error"]:
            row["error"] = "no frames / fps=0"
    except Exception as e:  # noqa: BLE001
        row["error"] = repr(e)
    finally:
        cap.release()
    return row


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    videos = list_videos()
    print(f"{len(videos)} videos probe ho rahi hain ({'fast' if FAST else 'full decode'}) ...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(probe, videos))
    # Disk load ki wajah se FFmpeg "stream timeout" de sakta hai -> mashkook videos
    # (error, ya header aur decoded frames mein farq) ko akele dobara check karo.
    for i, r in enumerate(rows):
        hdr, dec = r["frames_header"], r["frames_decoded"]
        if r["error"] or not r["readable"] or (hdr is not None and dec is not None and abs(hdr - dec) > 2):
            rows[i] = probe(videos[i])
            print(f"  retry {r['video_id']}: frames {dec} -> {rows[i]['frames_decoded']}, error='{rows[i]['error']}'")
    df = pd.DataFrame(rows).sort_values("video_id")
    if VIDEOS_CSV.exists():
        inc = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")[["video_id", "include"]]
        df = df.merge(inc, on="video_id", how="left")
    df.to_csv(REPORTS_DIR / "video_properties.csv", index=False)

    ok = df[df["readable"]]
    bad = df[~df["readable"] | (df["error"] != "")]
    hdr_diff = ok[(ok["frames_header"] - ok["frames_decoded"]).abs() > 2]
    d = ok["duration_s"]
    q1, q3 = d.quantile(0.25), d.quantile(0.75)
    outl = ok[(d < q1 - 1.5 * (q3 - q1)) | (d > q3 + 1.5 * (q3 - q1))]

    def grp(col):
        t = ok.groupby(col).agg(videos=("video_id", "count"), avg_dur_s=("duration_s", "mean"),
                                min_dur_s=("duration_s", "min"), max_dur_s=("duration_s", "max"),
                                avg_frames=("frames_decoded", "mean"))
        return t.round(2).to_string()

    res = (ok["width"].astype(str) + "x" + ok["height"].astype(str)).value_counts()
    out = [
        "VIDEO PROPERTIES SUMMARY",
        "=" * 60,
        f"Total videos: {len(df)} | Readable: {len(ok)} | Unreadable/error: {len(bad)}",
        "",
        "Resolution (WxH):", res.to_string(),
        "",
        "FPS:", ok["fps"].round(2).value_counts().sort_index().to_string(),
        "",
        "Codec:", ok["codec"].value_counts().to_string(),
        "",
        f"Duration (s): mean={d.mean():.2f} median={d.median():.2f} min={d.min():.2f} "
        f"max={d.max():.2f} std={d.std():.2f}",
        f"Frames     : mean={ok['frames_decoded'].mean():.1f} min={ok['frames_decoded'].min()} "
        f"max={ok['frames_decoded'].max()}",
        f"Total footage: {d.sum() / 60:.1f} min | Total size: {df['size_mb'].sum() / 1000:.2f} GB",
        "",
        "Signer-wise:", grp("signer"),
        "",
        "Domain-wise:", grp("domain"),
        "",
        f"Unreadable / errors ({len(bad)}):",
        bad[["video_id", "error"]].to_string(index=False) if len(bad) else "  Koi nahi.",
        "",
        f"Header frame count vs decoded farq > 2 ({len(hdr_diff)}):",
        hdr_diff[["video_id", "frames_header", "frames_decoded"]].to_string(index=False)
        if len(hdr_diff) else "  Koi nahi.",
        "",
        f"Duration outliers (IQR rule) ({len(outl)}):",
        outl[["video_id", "duration_s"]].to_string(index=False) if len(outl) else "  Koi nahi.",
        "",
        "5 sab se chhoti:", ok.nsmallest(5, "duration_s")[["video_id", "duration_s"]].to_string(index=False),
        "5 sab se lambi:", ok.nlargest(5, "duration_s")[["video_id", "duration_s"]].to_string(index=False),
    ]
    text = "\n".join(out) + "\n"
    (REPORTS_DIR / "video_properties_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
