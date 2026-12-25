#!/usr/bin/env python3
"""
Build a self-contained HTML report from evaluate_model.py output (and optionally the
analysis/ folder written by cow_analyzer.py).

    python make_report.py eval.json --analysis analysis --findings findings.html --out report.html
"""
import argparse
import base64
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np

THR = 0.25


def pct(x):
    return f"{100 * x:.0f}%"


def metrics(frames, thr, fps_eff):
    counts = [sum(1 for d in f["d"] if d[4] >= thr) for f in frames]
    confs = [d[4] for f in frames for d in f["d"] if d[4] >= thr]
    n = max(1, len(counts))
    present = [c > 0 for c in counts]
    flips = sum(1 for a, b in zip(present, present[1:]) if a != b)
    minutes = n / fps_eff / 60 if fps_eff else 1
    return {
        "rate": sum(present) / n,
        "mean_count": sum(counts) / n,
        "mean_conf": float(np.mean(confs)) if confs else 0.0,
        "flips_per_min": flips / max(minutes, 1e-9),
        "counts": counts,
    }


def b64(img, q=78):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def draw(frame, dets, thr, label=None):
    for x1, y1, x2, y2, c in dets:
        if c < thr:
            continue
        col = (0, 200, 0) if c >= 0.5 else (0, 190, 255)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(frame, f"{c:.2f}", (int(x1) + 2, max(12, int(y1) + 12)), 0, 0.45, col, 1, cv2.LINE_AA)
    if label:
        cv2.putText(frame, label, (6, 16), 0, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, label, (6, 16), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def timeline_svg(series, duration, ymax, w=860, h=120):
    """series: list of (label, color, [(t, value)])."""
    ml, mb = 30, 18
    pw, ph = w - ml - 6, h - mb - 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for yv in range(0, int(ymax) + 1):
        y = 6 + ph - ph * yv / ymax
        out.append(f'<line x1="{ml}" x2="{w-6}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e3e3e3"/>'
                   f'<text x="{ml-5}" y="{y+4:.1f}" font-size="10" text-anchor="end" fill="#777">{yv}</text>')
    for tv in range(0, int(duration) + 1, max(30, int(duration // 6 // 30 * 30) or 30)):
        x = ml + pw * tv / duration
        out.append(f'<text x="{x:.1f}" y="{h-4}" font-size="10" text-anchor="middle" fill="#777">{tv}s</text>')
    for label, col, pts in series:
        d = " ".join(f"{ml + pw * t / duration:.1f},{6 + ph - ph * min(v, ymax) / ymax:.1f}" for t, v in pts)
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" points="{d}"/>')
    out.append("</svg>")
    return "".join(out)


def smooth_per_second(frames, counts):
    by = {}
    for f, c in zip(frames, counts):
        by.setdefault(int(f["t"]), []).append(c)
    return [(s, max(v)) for s, v in sorted(by.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_json")
    ap.add_argument("--analysis")
    ap.add_argument("--findings", help="HTML snippet inserted as the summary section")
    ap.add_argument("--ref-model", default="yolo11s.pt", help="model used for timelines + gallery")
    ap.add_argument("--out", default="report.html")
    a = ap.parse_args()

    ev = json.loads(Path(a.eval_json).read_text())
    vids = ev["videos"]
    stride = ev["args"]["stride"]
    models = [m for m in next(iter(vids.values()))["runs"] if "@" not in m]
    rot_key = next((k for k in next(iter(vids.values()))["runs"] if "@rot180" in k), None)

    h = ["""<!doctype html><html><head><meta charset="utf-8"><title>ESP32-CAM cow detection report</title><style>
body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;color:#222}
h1{margin-bottom:0}h2{margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:.2em}
table{border-collapse:collapse;margin:.6em 0;font-size:14px}td,th{border:1px solid #ddd;padding:4px 10px;text-align:right}
th{background:#f4f4f4}td:first-child,th:first-child{text-align:left}
.note{background:#fff8e1;border-left:4px solid #f0b400;padding:.6em 1em;margin:1em 0}
.good{background:#e8f5e9;border-left:4px solid #43a047;padding:.6em 1em;margin:1em 0}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}.grid img{width:100%;border:1px solid #ccc}
.small{color:#666;font-size:13px}code{background:#f2f2f2;padding:1px 4px}</style></head><body>
<h1>ESP32-CAM cow detection report</h1>
<div class="small">Generic COCO YOLO11 models, class &ldquo;cow&rdquo;, no fine-tuning. No ground-truth labels exist, so numbers describe
detection behaviour, not true accuracy; the gallery lets you judge correctness by eye.</div>"""]

    if a.findings:
        h.append(Path(a.findings).read_text())

    # ---- data
    h.append("<h2>1. Recordings</h2><table><tr><th>File</th><th>Size</th><th>FPS</th><th>Duration</th><th>Frames analysed</th></tr>")
    for v, i in vids.items():
        first = next(iter(i["runs"].values()))
        h.append(f"<tr><td>{html.escape(Path(v).name)}</td><td>{i['w']}&times;{i['h']}</td><td>{i['fps']:.0f}</td>"
                 f"<td>{i['frames']/i['fps']:.0f} s</td><td>{len(first['frames'])} (every {stride}th)</td></tr>")
    h.append("</table>")

    # ---- model comparison
    fps_eff = next(iter(vids.values()))["fps"] / stride
    h.append(f"<h2>2. Model comparison (confidence &ge; {THR})</h2>"
             "<table><tr><th>Model</th><th>Frames with a cow</th><th>Avg cows / frame</th><th>Avg confidence</th>"
             "<th>Detection on/off flips per min</th><th>CPU ms / frame</th></tr>")
    for m in models:
        allf = [(i["runs"][m]["frames"]) for i in vids.values()]
        frames = [f for fs in allf for f in fs]
        ms = metrics(frames, THR, fps_eff)
        t = np.mean([i["runs"][m]["ms_per_frame"] for i in vids.values()])
        h.append(f"<tr><td>{m}</td><td>{pct(ms['rate'])}</td><td>{ms['mean_count']:.2f}</td>"
                 f"<td>{ms['mean_conf']:.2f}</td><td>{ms['flips_per_min']:.1f}</td><td>{t:.0f}</td></tr>")
    h.append("</table><div class='small'>&ldquo;Flips&rdquo; = how often detection switches between cow/no-cow from one analysed frame "
             "to the next. High values mean unstable detection, which breaks tracking and activity measures.</div>")

    h.append("<h3>Per recording</h3><table><tr><th>Recording</th>" + "".join(f"<th>{m}<br>frames w/ cow &middot; cows/frame</th>" for m in models))
    if rot_key:
        h.append(f"<th>{rot_key}<br>(frame rotated 180&deg;)</th>")
    h.append("</tr>")
    for v, i in vids.items():
        h.append(f"<tr><td>{html.escape(Path(v).name)}</td>")
        for m in models:
            ms = metrics(i["runs"][m]["frames"], THR, fps_eff)
            h.append(f"<td>{pct(ms['rate'])} &middot; {ms['mean_count']:.2f}</td>")
        if rot_key:
            ms = metrics(i["runs"][rot_key]["frames"], THR, fps_eff)
            h.append(f"<td>{pct(ms['rate'])} &middot; {ms['mean_count']:.2f}</td>")
        h.append("</tr>")
    h.append("</table>")

    # ---- confidence distribution
    h.append("<h3>Confidence distribution</h3><table><tr><th>Model</th><th>0.15&ndash;0.25</th><th>0.25&ndash;0.5</th><th>0.5&ndash;0.75</th><th>&ge;0.75</th></tr>")
    for m in models:
        cs = [d[4] for i in vids.values() for f in i["runs"][m]["frames"] for d in f["d"]]
        bins = np.histogram(cs, bins=[0.15, 0.25, 0.5, 0.75, 1.01])[0]
        tot = max(1, bins.sum())
        h.append(f"<tr><td>{m}</td>" + "".join(f"<td>{pct(b / tot)}</td>" for b in bins) + "</tr>")
    h.append("</table>")

    # ---- timelines
    ref = a.ref_model if a.ref_model in models else models[0]
    h.append(f"<h2>3. Cows detected over time ({ref})</h2><div class='small'>Max cows seen per second. "
             "<span style='color:#1565c0'>&#9632;</span> normal orientation"
             + (" &nbsp; <span style='color:#d84315'>&#9632;</span> frame rotated 180&deg;" if rot_key else "") + "</div>")
    for v, i in vids.items():
        fr = i["runs"][ref]["frames"]
        series = [("normal", "#1565c0", smooth_per_second(fr, metrics(fr, THR, fps_eff)["counts"]))]
        ymax = max([c for _, c in series[0][2]] + [1])
        if rot_key:
            fr2 = i["runs"][rot_key]["frames"]
            s2 = smooth_per_second(fr2, metrics(fr2, THR, fps_eff)["counts"])
            series.append(("rot", "#d84315", s2))
            ymax = max(ymax, max([c for _, c in s2] + [1]))
        h.append(f"<div><b>{html.escape(Path(v).name)}</b>{timeline_svg(series, i['frames'] / i['fps'], ymax)}</div>")

    # ---- gallery
    h.append(f"<h2>4. Sample frames ({ref}, boxes with conf &ge; {THR}; green &ge; 0.5, orange below)</h2>"
             "<div class='small'>Evenly spaced through each recording &mdash; not cherry-picked.</div>")
    for v, i in vids.items():
        fr = i["runs"][ref]["frames"]
        idxs = np.linspace(0, len(fr) - 1, 9).astype(int)
        cap = cv2.VideoCapture(v)
        h.append(f"<h3>{html.escape(Path(v).name)}</h3><div class='grid'>")
        for k in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr[k]["i"])
            ok, img = cap.read()
            if not ok:
                continue
            img = cv2.resize(draw(img, fr[k]["d"], THR, f"t={fr[k]['t']:.0f}s"), None, fx=1.0, fy=1.0)
            h.append(f"<img src='{b64(img)}'>")
        cap.release()
        h.append("</div>")

    # ---- pipeline outputs
    if a.analysis and (Path(a.analysis) / "segments.jsonl").exists():
        ad = Path(a.analysis)
        h.append("<h2>5. Tracking / ID / activity pipeline output</h2>"
                 "<div class='note'>These come from <code>cow_analyzer.py</code>. Treat as a pipeline smoke test: IDs and activity are "
                 "heuristics and the camera in these clips is moving, which makes activity numbers unreliable.</div>"
                 "<table><tr><th>Segment</th><th>Tracks kept</th><th>Cow IDs</th><th>Seconds (moving / standing / lying-like)</th></tr>")
        for line in (ad / "segments.jsonl").read_text().splitlines():
            r = json.loads(line)
            secs = {c: v for c, v in r["cows"].items()}
            tot = [sum(v[k] for v in secs.values()) for k in ("moving", "standing", "lying_like")]
            h.append(f"<tr><td>{html.escape(Path(r['segment']).name)}</td><td>{r['tracks']}</td>"
                     f"<td>{len(secs)}</td><td>{tot[0]} / {tot[1]} / {tot[2]}</td></tr>")
        h.append("</table>")
        ev_path = ad / "events.jsonl"
        evs = [json.loads(l) for l in ev_path.read_text().splitlines()] if ev_path.exists() else []
        mounts = [e for e in evs if e["type"] == "possible_mounting"]
        h.append(f"<p>Possible-mounting events flagged: <b>{len(mounts)}</b>"
                 + ("" if not mounts else " (review manually: " + ", ".join(
                     f"{html.escape(Path(e['segment']).name)} @ {e['offset_s']}s" for e in mounts) + ")") + ".</p>")

    h.append("</body></html>")
    Path(a.out).write_text("\n".join(h))
    print("wrote", a.out, f"({Path(a.out).stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
