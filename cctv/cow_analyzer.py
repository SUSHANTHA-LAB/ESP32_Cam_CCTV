#!/usr/bin/env python3
"""
Connector between the CCTV recorder and the cow-analysis stage.

Reads recordings/index.jsonl (written by cctv_recorder.py) - or scans a folder for
*.mp4 - and for every segment not yet processed:

  1. detects + tracks cows with a YOLO model (ultralytics, ByteTrack)
  2. assigns a persistent cow ID by appearance (coat colour/pattern gallery)
  3. classifies activity per cow:  moving / standing / lying_like
  4. flags possible mounting (the main visual estrus sign)
  5. appends results to analysis/ :
        events.jsonl          mounting events, new cows
        activity_hourly.csv   per cow per hour: seconds moving/standing/lying, distance
        segments.jsonl        one summary line per processed segment
        gallery.json          known cows (appearance embeddings)
        processed.json        which segments are done

Usage:
    python cow_analyzer.py --recordings recordings            # process backlog, exit
    python cow_analyzer.py --recordings recordings --watch    # keep polling for new segments
    python cow_analyzer.py --file clip.mp4 --annotate         # one-off file, writes clip.annotated.mp4

Models: --model yolo11n.pt is a generic COCO model (class 19 = cow). Swap in your own
fine-tuned weights (e.g. a cow behaviour / estrus model) with --model best.pt --classes 0.

IMPORTANT limits (see README notes): appearance ID is a heuristic that works best for
distinct coats and fixed cameras; posture and mounting are geometric heuristics on
bounding boxes. They are meant to get a working pipeline, not to replace a trained
behaviour classifier.
"""
import argparse
import csv
import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("analyzer")
COW_CLASS_COCO = 19


# --------------------------------------------------------------------------- #
# Appearance embedding / cow gallery
# --------------------------------------------------------------------------- #
def embed_crop(crop):
    """Coat colour histogram + coarse light/dark pattern -> L2-normalised vector."""
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
    hist /= hist.sum() + 1e-9
    gray = cv2.cvtColor(cv2.resize(crop, (16, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    pat = gray.astype(np.float32).flatten()
    pat = (pat - pat.mean()) / (pat.std() + 1e-6)
    v = np.concatenate([np.sqrt(hist) * 1.0, pat / np.sqrt(len(pat)) * 1.0])
    return v / (np.linalg.norm(v) + 1e-9)


class Gallery:
    def __init__(self, path, threshold):
        self.path = Path(path)
        self.threshold = threshold
        self.cows = {}  # id -> {"emb": [...], "n": int}
        if self.path.exists():
            self.cows = json.loads(self.path.read_text())

    def save(self):
        self.path.write_text(json.dumps(self.cows))

    def assign(self, track_embs):
        """track_embs: {track_id: mean_embedding}. Greedy 1-to-1 matching by similarity.
        Returns ({track_id: cow_id}, [new cow ids])."""
        pairs = []
        for t, e in track_embs.items():
            for cid, c in self.cows.items():
                pairs.append((float(np.dot(e, np.asarray(c["emb"]))), t, cid))
        pairs.sort(reverse=True)
        out, used = {}, set()
        for sim, t, cid in pairs:
            if sim < self.threshold:
                break
            if t in out or cid in used:
                continue
            out[t] = cid
            used.add(cid)
            c = self.cows[cid]
            n = c["n"]
            m = (np.asarray(c["emb"]) * n + track_embs[t]) / (n + 1)
            c["emb"] = (m / (np.linalg.norm(m) + 1e-9)).tolist()
            c["n"] = n + 1
        new = []
        for t, e in track_embs.items():
            if t not in out:
                cid = f"cow_{len(self.cows) + 1:03d}"
                self.cows[cid] = {"emb": e.tolist(), "n": 1}
                out[t] = cid
                new.append(cid)
        return out, new


# --------------------------------------------------------------------------- #
# Detection + tracking
# --------------------------------------------------------------------------- #
def track_video(model, path, args, annotate_path=None):
    """Returns (tracks, fps, size). tracks[tid] = list of dict(t, box, conf)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = None
    if annotate_path:
        writer = cv2.VideoWriter(str(annotate_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1, fps / args.stride), (w, h))
    tracks = defaultdict(list)
    embs = defaultdict(list)
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % args.stride:
            continue
        r = model.track(frame, persist=True, tracker=args.tracker, classes=args.classes,
                        conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        t = idx / fps
        if r.boxes is not None and r.boxes.id is not None:
            for b, tid, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist(),
                                  r.boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = [int(max(0, v)) for v in b]
                tracks[tid].append({"t": t, "box": (x1, y1, x2, y2), "conf": cf})
                if len(embs[tid]) < args.max_embs and idx % (args.stride * 3) == 0:
                    e = embed_crop(frame[y1:y2, x1:x2])
                    if e is not None:
                        embs[tid].append(e)
        if writer is not None:
            writer.write(r.plot())
    cap.release()
    if writer is not None:
        writer.release()
    # drop spurious tracks
    keep = {k: v for k, v in tracks.items() if len(v) >= args.min_track_frames}
    return keep, {k: embs[k] for k in keep}, fps, (w, h)


# --------------------------------------------------------------------------- #
# Activity + mounting heuristics (operate on bounding boxes over time)
# --------------------------------------------------------------------------- #
def per_second(track):
    """Collapse detections into 1 Hz samples: sec -> (cx, cy, w, h, box)."""
    bins = defaultdict(list)
    for d in track:
        bins[int(d["t"])].append(d["box"])
    out = {}
    for s, boxes in bins.items():
        a = np.mean(boxes, axis=0)
        out[s] = (((a[0] + a[2]) / 2), ((a[1] + a[3]) / 2), a[2] - a[0], a[3] - a[1], tuple(a))
    return out


def classify_activity(track, args):
    """Returns {second: label}, total_distance_in_body_lengths."""
    ps = per_second(track)
    secs = sorted(ps)
    labels, dist = {}, 0.0
    for s in secs:
        cx, cy, w, h, _ = ps[s]
        # displacement over a window to suppress box jitter
        prev = [k for k in secs if s - args.move_window <= k < s]
        disp = 0.0
        if prev:
            p = ps[prev[0]]
            disp = np.hypot(cx - p[0], cy - p[1]) / max(w, 1) / max(s - prev[0], 1)
        dist += disp
        if disp > args.move_thresh:
            labels[s] = "moving"
        elif h / max(w, 1) < args.lying_ratio:
            labels[s] = "lying_like"
        else:
            labels[s] = "standing"
    return labels, dist


def find_mounting(tracks, args):
    """Mounter = box overlapping another cow's box, positioned above it (image y smaller),
    sustained for >= mount_min_seconds. Returns list of (start_s, end_s, mounter_tid, mounted_tid)."""
    ps = {t: per_second(tr) for t, tr in tracks.items()}
    ids = list(ps)
    events = []
    for a in ids:
        for b in ids:
            if a == b:
                continue
            run = []
            for s in sorted(set(ps[a]) & set(ps[b])):
                ax, ay, aw, ah, abox = ps[a][s]
                bx, by, bw, bh, bbox = ps[b][s]
                ix = max(0, min(abox[2], bbox[2]) - max(abox[0], bbox[0]))
                iy = max(0, min(abox[3], bbox[3]) - max(abox[1], bbox[1]))
                overlap = ix * iy / max(1, min(aw * ah, bw * bh))
                above = ay < by - args.mount_above * bh and abox[1] < bbox[1]
                # similar apparent size => similar distance from the camera; a big overlap between a
                # near and a far cow is just perspective, not mounting
                ratio = (aw * ah) / max(1, bw * bh)
                ok = overlap >= args.mount_overlap and above and 0.5 <= ratio <= 2.0
                if ok and (not run or s - run[-1] <= 1):
                    run.append(s)
                else:
                    if len(run) >= args.mount_min_seconds:
                        events.append((run[0], run[-1], a, b))
                    run = [s] if ok else []
            if len(run) >= args.mount_min_seconds:
                events.append((run[0], run[-1], a, b))
    # one event per cow pair: keep the longest (tracker ID swaps / gaps create duplicates)
    best = {}
    for e in events:
        k = frozenset((e[2], e[3]))
        if k not in best or e[1] - e[0] > best[k][1] - best[k][0]:
            best[k] = e
    return sorted(best.values())


# --------------------------------------------------------------------------- #
# Segment processing + output
# --------------------------------------------------------------------------- #
class Outputs:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.processed_path = self.dir / "processed.json"
        self.processed = set(json.loads(self.processed_path.read_text())) if self.processed_path.exists() else set()
        self.hourly_path = self.dir / "activity_hourly.csv"
        self.hourly = defaultdict(lambda: defaultdict(float))
        if self.hourly_path.exists():
            with open(self.hourly_path) as f:
                for row in csv.DictReader(f):
                    k = (row["camera"], row["cow_id"], row["hour"])
                    for m in ("moving_s", "standing_s", "lying_like_s", "distance_bl"):
                        self.hourly[k][m] = float(row[m])

    def event(self, rec):
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def segment(self, rec):
        with open(self.dir / "segments.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def add_activity(self, cam, cow, start, labels, dist):
        for s, lab in labels.items():
            hour = (start + timedelta(seconds=s)).strftime("%Y-%m-%d %H:00")
            self.hourly[(cam, cow, hour)][lab + "_s"] += 1
        # distance credited to the hour of the segment start (segments are minutes long)
        self.hourly[(cam, cow, start.strftime("%Y-%m-%d %H:00"))]["distance_bl"] += dist

    def flush(self, gallery):
        with open(self.hourly_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["camera", "cow_id", "hour", "moving_s", "standing_s", "lying_like_s", "distance_bl"])
            for (cam, cow, hour), m in sorted(self.hourly.items()):
                w.writerow([cam, cow, hour] + [round(m[k], 1) for k in
                           ("moving_s", "standing_s", "lying_like_s", "distance_bl")])
        self.processed_path.write_text(json.dumps(sorted(self.processed)))
        gallery.save()


def process_segment(model, rec, args, gallery, out):
    path = Path(rec["file"])
    cam = rec.get("camera", "cam")
    start = datetime.fromisoformat(rec["start"]) if rec.get("start") else datetime.fromtimestamp(path.stat().st_mtime)
    t0 = time.time()
    ann = path.with_suffix(".annotated.mp4") if args.annotate else None
    tracks, embs, fps, _ = track_video(model, path, args, ann)

    mean_embs = {}
    for tid, es in embs.items():
        if es:
            m = np.mean(es, axis=0)
            mean_embs[tid] = m / (np.linalg.norm(m) + 1e-9)
    cow_of, new = gallery.assign(mean_embs) if mean_embs else ({}, [])
    for c in new:
        out.event({"type": "new_cow", "cow_id": c, "camera": cam, "time": start.isoformat(timespec="seconds"),
                   "segment": str(path)})

    summary = {}
    for tid, tr in tracks.items():
        cow = cow_of.get(tid, f"unid_{tid}")
        labels, dist = classify_activity(tr, args)
        out.add_activity(cam, cow, start, labels, dist)
        summary[cow] = {k: sum(1 for v in labels.values() if v == k) for k in ("moving", "standing", "lying_like")}

    for s, e, a, b in find_mounting(tracks, args):
        out.event({
            "type": "possible_mounting", "camera": cam,
            "start": (start + timedelta(seconds=s)).isoformat(timespec="seconds"),
            "end": (start + timedelta(seconds=e)).isoformat(timespec="seconds"),
            "mounter": cow_of.get(a, f"unid_{a}"), "mounted": cow_of.get(b, f"unid_{b}"),
            "segment": str(path), "offset_s": s,
        })
        log.warning("POSSIBLE MOUNTING %s: %s on %s at %s", cam, cow_of.get(a), cow_of.get(b), start)

    out.segment({"segment": str(path), "camera": cam, "start": start.isoformat(timespec="seconds"),
                 "tracks": len(tracks), "cows": summary, "process_s": round(time.time() - t0, 1)})
    out.processed.add(str(path))
    log.info("%s: %d tracks, %s (%.1fs)", path.name, len(tracks), sorted(set(cow_of.values())), time.time() - t0)


def pending_segments(rec_dir, out):
    index = Path(rec_dir) / "index.jsonl"
    recs = []
    if index.exists():
        for line in index.read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    else:
        recs = [{"file": str(p), "camera": p.parent.parent.name} for p in sorted(Path(rec_dir).rglob("*.mp4"))
                if ".annotated" not in p.name]
    return [r for r in recs if r["file"] not in out.processed and Path(r["file"]).exists()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", default="recordings")
    ap.add_argument("--out", default=None, help="default: <recordings>/../analysis")
    ap.add_argument("--file", help="analyse a single video instead of the recordings folder")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll", type=int, default=30, help="seconds between polls in --watch mode")
    ap.add_argument("--annotate", action="store_true", help="write <segment>.annotated.mp4 for checking")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--classes", type=int, nargs="+", default=[COW_CLASS_COCO])
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=1, help="analyse every Nth frame")
    ap.add_argument("--min-track-frames", type=int, default=5)
    ap.add_argument("--max-embs", type=int, default=30)
    ap.add_argument("--id-threshold", type=float, default=0.90, help="cosine similarity to reuse a cow ID")
    ap.add_argument("--move-window", type=int, default=3)
    ap.add_argument("--move-thresh", type=float, default=0.05, help="body-widths/second")
    ap.add_argument("--lying-ratio", type=float, default=0.55, help="box h/w below this => lying_like")
    ap.add_argument("--mount-overlap", type=float, default=0.30)
    ap.add_argument("--mount-above", type=float, default=0.15)
    ap.add_argument("--mount-min-seconds", type=int, default=2)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from ultralytics import YOLO
    model = YOLO(args.model)

    rec_dir = Path(args.recordings)
    out_dir = Path(args.out) if args.out else (rec_dir.resolve().parent / "analysis")
    out = Outputs(out_dir)
    gallery = Gallery(out_dir / "gallery.json", args.id_threshold)

    if args.file:
        recs = [{"file": args.file, "camera": "file", "start": datetime.now().isoformat(timespec="seconds")}]
        for r in recs:
            process_segment(model, r, args, gallery, out)
        out.flush(gallery)
        return

    while True:
        todo = pending_segments(rec_dir, out)
        # the recorder is still writing the newest file only until its index line exists,
        # so everything in the index is complete and safe to read
        for r in todo:
            try:
                model.predictor = None  # reset tracker state between segments
                process_segment(model, r, args, gallery, out)
            except Exception:
                log.exception("Failed on %s", r["file"])
                out.processed.add(r["file"])  # don't retry a corrupt file forever
            out.flush(gallery)
        if not args.watch:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
