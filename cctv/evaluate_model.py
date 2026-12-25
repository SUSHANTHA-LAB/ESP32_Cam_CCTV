#!/usr/bin/env python3
"""
Run one or more YOLO models over recordings and save raw per-frame detections to JSON,
for make_report.py. There are no ground-truth labels, so this measures *behaviour*
(detection rate, count, confidence, speed, stability, rotation sensitivity), not accuracy.

    python evaluate_model.py sample_rec/*.mp4 --models yolo11n.pt yolo11s.pt --stride 3 --out eval.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

COW = 19  # COCO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--models", nargs="+", default=["yolo11n.pt"])
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.15, help="low floor; reports re-threshold later")
    ap.add_argument("--rot180-model", default=None,
                    help="also run this model on 180-degree rotated frames (inverted-camera test)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="eval.json")
    a = ap.parse_args()

    runs = [(m, False) for m in a.models]
    if a.rot180_model:
        runs.append((a.rot180_model, True))
    result = {"args": vars(a), "videos": {}}
    for v in a.videos:
        cap0 = cv2.VideoCapture(v)
        info = {"w": int(cap0.get(3)), "h": int(cap0.get(4)), "fps": cap0.get(5),
                "frames": int(cap0.get(7)), "runs": {}}
        cap0.release()
        for name, rot in runs:
            key = name + ("@rot180" if rot else "")
            model = YOLO(name)
            cap = cv2.VideoCapture(v)
            dets, ms, i = [], [], -1
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                i += 1
                if i % a.stride:
                    continue
                if rot:
                    f = cv2.rotate(f, cv2.ROTATE_180)
                t0 = time.time()
                r = model.predict(f, classes=[COW], conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
                ms.append((time.time() - t0) * 1000)
                dets.append({"i": i, "t": i / (info["fps"] or 15),
                             "d": [[round(x, 1) for x in b] + [round(c, 3)]
                                   for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]})
            cap.release()
            info["runs"][key] = {"frames": dets, "ms_per_frame": sum(ms) / max(1, len(ms))}
            print(f"{Path(v).name} {key}: {len(dets)} frames, {info['runs'][key]['ms_per_frame']:.0f} ms/frame", flush=True)
        result["videos"][v] = info
        Path(a.out).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
