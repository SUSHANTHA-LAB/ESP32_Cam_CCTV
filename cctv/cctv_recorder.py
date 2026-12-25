#!/usr/bin/env python3
"""
ESP32-CAM CCTV recorder.

Pulls the MJPEG stream from one or more ESP32-CAMs (static IPs), and:
  * writes time-stamped, fixed-length video segments, organised by camera/date
  * overlays a timestamp on every frame
  * reconnects automatically when the stream drops (and logs every outage)
  * keeps a JSONL index of segments (path, start/end, frames, fps) for the ML stage
  * deletes the oldest segments when the storage budget is exceeded
  * logs to console and a rotating log file

Usage:
    pip install opencv-python
    python cctv_recorder.py                       # uses config.json
    python cctv_recorder.py --config my.json
"""
import argparse
import json
import logging
import os
import logging.handlers
import signal
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2

DEFAULT_CONFIG = {
    "storage_dir": "recordings",
    "segment_seconds": 300,        # length of each video file
    "max_storage_gb": 200,         # oldest segments are deleted beyond this
    "stall_timeout_s": 10,         # no frame for this long => reconnect
    "reconnect_delay_s": 5,
    "target_fps": 5,               # frames stored per second (ESP32 rarely exceeds ~10-15)
    "timestamp_overlay": True,
    "cameras": [
        {
            "name": "cam1",
            "ip": "192.168.1.50",
            # Applied to the camera every time the recorder (re)connects, so the
            # settings survive an ESP32 reboot. Remove a key to leave it untouched.
            "settings": {
                "framesize": "VGA",     # QQVGA QVGA CIF HVGA VGA SVGA XGA HD SXGA UXGA
                "quality": 10,          # JPEG quality 4-63, LOWER = better quality/bigger
                "brightness": 0,        # -2..2
                "contrast": 0,          # -2..2
                "saturation": 0,        # -2..2
                "hmirror": 0,
                "vflip": 0,
                "awb": 1,               # auto white balance
                "agc": 1,               # auto gain
                "aec": 1,               # auto exposure
                "ae_level": 0,          # -2..2
                "gainceiling": 0,       # 0..6
                "special_effect": 0     # 0 none, 1 negative, 2 gray ...
            }
        }
    ],
}

# Order matches the esp32-camera framesize_t enum
FRAMESIZES = {
    "96X96": 0, "QQVGA": 1, "QCIF": 2, "HQVGA": 3, "240X240": 4, "QVGA": 5,
    "CIF": 6, "HVGA": 7, "VGA": 8, "SVGA": 9, "XGA": 10, "HD": 11,
    "SXGA": 12, "UXGA": 13,
}


def camera_urls(cam):
    """Return (stream_url, control_base) from either 'ip' or an explicit 'url'."""
    if "ip" in cam:
        ip = cam["ip"]
        port, sport = cam.get("port", 80), cam.get("stream_port", 81)
        base = f"http://{ip}" + ("" if port == 80 else f":{port}")
        return (cam.get("url") or f"http://{ip}:{sport}/stream"), base
    url = cam["url"]
    host = url.split("//", 1)[-1].split("/", 1)[0].split(":")[0]
    return url, f"http://{host}"


def esp_get(base, path, timeout=5):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return r.read()


def apply_settings(base, settings, log):
    """Push settings to the ESP32 via /control. framesize first (it resets some registers)."""
    items = sorted(settings.items(), key=lambda kv: kv[0] != "framesize")
    for var, val in items:
        if var == "framesize" and isinstance(val, str):
            if val.upper() not in FRAMESIZES:
                log.error("Unknown framesize %r (valid: %s)", val, ", ".join(FRAMESIZES))
                continue
            val = FRAMESIZES[val.upper()]
        try:
            esp_get(base, f"/control?var={var}&val={int(val)}")
            log.info("Set %s=%s", var, val)
        except (urllib.error.URLError, OSError, ValueError) as e:
            log.warning("Could not set %s=%s: %s", var, val, e)
            return False
        time.sleep(0.05)
    return True


# Make ffmpeg's HTTP read time out (microseconds) so a dead camera makes read() fail
# instead of blocking forever; lets us shut the reader thread down cleanly.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rw_timeout;8000000|timeout;8000000")


def load_config(path):
    cfg = dict(DEFAULT_CONFIG)
    p = Path(path)
    if p.exists():
        cfg.update(json.loads(p.read_text()))
    else:
        p.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
        logging.warning("Wrote default config to %s - edit it and restart", p)
    return cfg


class CameraRecorder(threading.Thread):
    def __init__(self, cam, cfg, stop_event, index_lock):
        super().__init__(name=cam["name"], daemon=True)
        self.name_ = cam["name"]
        self.url, self.control_base = camera_urls(cam)
        self.settings = cam.get("settings", {})
        self.cfg = cfg
        self.stop = stop_event
        self.index_lock = index_lock
        self.log = logging.getLogger(self.name_)
        self.root = Path(cfg["storage_dir"])
        self._reader = None

    # -- helpers -----------------------------------------------------------
    def _segment_path(self, start):
        d = self.root / self.name_ / start.strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{self.name_}_{start.strftime('%Y%m%d_%H%M%S')}.mp4"

    def _index(self, record):
        with self.index_lock:
            with open(self.root / "index.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

    def _open_stream(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    # -- main loop ---------------------------------------------------------
    def run(self):
        while not self.stop.is_set():
            if self.settings:
                apply_settings(self.control_base, self.settings, self.log)
            cap = self._open_stream()
            if cap is None:
                self.log.warning("Cannot open %s, retrying in %ss", self.url, self.cfg["reconnect_delay_s"])
                self.stop.wait(self.cfg["reconnect_delay_s"])
                continue
            self.log.info("Connected to %s", self.url)
            self._reader = None
            try:
                self._record(cap)
            except Exception:
                self.log.exception("Recording error")
            finally:
                # never release while the reader is inside cap.read() (can segfault)
                if self._reader is not None:
                    self._reader.join(timeout=15)
                if self._reader is None or not self._reader.is_alive():
                    cap.release()
                else:
                    self.log.error("Reader thread stuck; leaking capture handle")
            if not self.stop.is_set():
                self.log.warning("Stream lost, reconnecting in %ss", self.cfg["reconnect_delay_s"])
                self.stop.wait(self.cfg["reconnect_delay_s"])

    def _record(self, cap):
        # reader thread: cv2 read() blocks forever on a dead socket, so we watch
        # for stalls from outside and close the capture to unblock it.
        state = {"frame": None, "ts": time.time(), "alive": True}
        lock = threading.Lock()

        def reader():
            while state["alive"]:
                ok, frame = cap.read()
                if not ok:
                    state["alive"] = False
                    return
                with lock:
                    state["frame"] = frame
                    state["ts"] = time.time()

        t = threading.Thread(target=reader, daemon=True)
        self._reader = t
        t.start()

        writer = None
        seg_size = None
        seg_start = None
        seg_path = None
        frames = 0
        interval = 1.0 / self.cfg["target_fps"]
        next_write = 0.0
        last_ts = 0.0

        def close_segment():
            nonlocal writer
            if writer is None:
                return
            writer.release()
            writer = None
            if frames == 0:  # nothing written: don't leave an empty file or index entry
                seg_path.unlink(missing_ok=True)
                return
            end = datetime.now()
            dur = (end - seg_start).total_seconds()
            self._index({
                "camera": self.name_,
                "file": str(seg_path),
                "start": seg_start.isoformat(timespec="seconds"),
                "end": end.isoformat(timespec="seconds"),
                "frames": frames,
                "fps": round(frames / dur, 2) if dur > 0 else 0,
            })
            self.log.info("Closed %s (%d frames)", seg_path.name, frames)
            self._enforce_storage()

        try:
            while not self.stop.is_set() and state["alive"]:
                now = time.time()
                with lock:
                    frame, ts = state["frame"], state["ts"]
                if now - ts > self.cfg["stall_timeout_s"]:
                    self.log.warning("No frames for %ss", self.cfg["stall_timeout_s"])
                    break
                if frame is None or ts == last_ts or now < next_write:
                    time.sleep(0.01)
                    continue
                last_ts = ts
                next_write = now + interval

                if writer is None:
                    h, w = frame.shape[:2]
                    seg_size = (w, h)
                    seg_start = datetime.now()
                    seg_path = self._segment_path(seg_start)
                    writer = cv2.VideoWriter(
                        str(seg_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        self.cfg["target_fps"], (w, h))
                    frames = 0
                    self.log.info("Opened %s", seg_path.name)

                out = frame.copy()
                if self.cfg["timestamp_overlay"]:
                    cv2.putText(out, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                    cv2.putText(out, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                # frame size can change if someone alters resolution in the web UI
                if (out.shape[1], out.shape[0]) != seg_size:
                    close_segment()
                    continue  # next loop iteration starts a new segment at the new size
                writer.write(out)
                frames += 1

                if (datetime.now() - seg_start).total_seconds() >= self.cfg["segment_seconds"]:
                    close_segment()
        finally:
            state["alive"] = False
            close_segment()

    def _enforce_storage(self):
        limit = self.cfg["max_storage_gb"] * 1024 ** 3
        files = sorted(self.root.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        while total > limit and len(files) > 1:
            victim = files.pop(0)
            total -= victim.stat().st_size
            victim.unlink()
            self.log.warning("Storage limit reached, deleted %s", victim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--status", action="store_true",
                    help="print each camera's current settings and exit")
    ap.add_argument("--apply", action="store_true",
                    help="push the configured settings to each camera and exit")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    cfg = load_config(args.config)
    if args.status or args.apply:
        for c in cfg["cameras"]:
            _, base = camera_urls(c)
            log = logging.getLogger(c["name"])
            try:
                if args.apply:
                    apply_settings(base, c.get("settings", {}), log)
                print(c["name"], json.dumps(json.loads(esp_get(base, "/status")), indent=1))
            except (urllib.error.URLError, OSError) as e:
                log.error("Unreachable: %s", e)
        return
    root = Path(cfg["storage_dir"])
    root.mkdir(parents=True, exist_ok=True)
    fh = logging.handlers.RotatingFileHandler(root / "cctv.log", maxBytes=5_000_000, backupCount=5)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    lock = threading.Lock()
    workers = [CameraRecorder(c, cfg, stop, lock) for c in cfg["cameras"]]
    for w in workers:
        w.start()
    logging.info("Recording %d camera(s) to %s", len(workers), root.resolve())
    while not stop.is_set():
        stop.wait(1)
    for w in workers:
        w.join(timeout=15)
    logging.info("Stopped")


if __name__ == "__main__":
    main()
