#!/usr/bin/env python3
"""
Turn ordinary cow videos into ESP32-CAM-like recordings so the analysis pipeline can be
tested without hardware. Output mirrors cctv_recorder.py (recordings/<cam>/<date>/*.mp4
plus index.jsonl).

Degradation applied: centre-crop to 4:3, downscale, drop to a low frame rate, and JPEG
re-compress every frame (the ESP32 streams MJPEG).

Profiles (approximate real ESP32-CAM behaviour):
  esp_svga   800x600, 6 fps, JPEG q50   - best case with good WiFi
  esp_vga    640x480, 8 fps, JPEG q45
  esp_qvga   320x240, 12 fps, JPEG q40  - the sketch's default stream size
  original   no degradation (baseline for comparison)

    python make_sample_data.py --profile esp_vga --out sample/esp_vga clip1.mp4 clip2.mp4
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

PROFILES = {
    "esp_svga": (800, 600, 6, 50),
    "esp_vga": (640, 480, 8, 45),
    "esp_qvga": (320, 240, 12, 40),
    "original": (None, None, None, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default="esp_vga")
    ap.add_argument("--out", required=True, help="output root (like the recorder's storage_dir)")
    ap.add_argument("--camera", default="cam1")
    ap.add_argument("videos", nargs="+")
    args = ap.parse_args()
    W, H, FPS, Q = PROFILES[args.profile]
    out = Path(args.out)
    t = datetime(2026, 1, 1, 8, 0, 0)

    for v in args.videos:
        cap = cv2.VideoCapture(v)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = 1 if FPS is None else max(1, round(src_fps / FPS))
        dst_fps = src_fps if FPS is None else src_fps / step
        d = out / args.camera / t.strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{args.camera}_{t.strftime('%Y%m%d_%H%M%S')}.mp4"
        writer, n, i = None, 0, -1
        while True:
            ok, f = cap.read()
            if not ok:
                break
            i += 1
            if i % step:
                continue
            if W:
                h, w = f.shape[:2]
                cw = min(w, int(h * 4 / 3))
                x0 = (w - cw) // 2
                f = cv2.resize(f[:, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
                f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, Q])[1], cv2.IMREAD_COLOR)
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), dst_fps,
                                         (f.shape[1], f.shape[0]))
            writer.write(f)
            n += 1
        cap.release()
        if writer:
            writer.release()
        dur = n / dst_fps
        rec = {"camera": args.camera, "file": str(path), "start": t.isoformat(timespec="seconds"),
               "end": (t + timedelta(seconds=dur)).isoformat(timespec="seconds"),
               "frames": n, "fps": round(dst_fps, 2)}
        with open(out / "index.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{Path(v).name} -> {path.name}: {n} frames @ {dst_fps:.1f} fps")
        t += timedelta(seconds=int(dur) + 60)


if __name__ == "__main__":
    main()
