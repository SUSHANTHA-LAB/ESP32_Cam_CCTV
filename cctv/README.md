# ESP32-CAM cow CCTV pipeline

```
ESP32-CAM --MJPEG--> cctv_recorder.py --> recordings/ (+ index.jsonl) --> cow_analyzer.py --> analysis/
```

Install: `pip install opencv-python ultralytics`

| Step | Command |
|---|---|
| Record (writes `config.json` on first run) | `python cctv_recorder.py` |
| Show camera's current settings | `python cctv_recorder.py --status` |
| Push `settings` from config now and exit | `python cctv_recorder.py --apply` |
| Analyse backlog once | `python cow_analyzer.py --recordings recordings` |
| Analyse continuously as segments arrive | `python cow_analyzer.py --recordings recordings --watch` |
| Debug one clip with boxes drawn | `python cow_analyzer.py --file clip.mp4 --annotate` |
| Make ESP32-like test data from any video | `python make_sample_data.py --profile esp_vga --out sample/esp_vga clip.mp4` |

Camera settings (`framesize`, `quality`, `brightness`, ...) live per camera in `config.json`
and are re-applied on every (re)connect. Frame rate cannot be set directly on the ESP32;
it follows from frame size, JPEG quality and WiFi. `target_fps` only limits what is stored.

Analyzer outputs in `analysis/`: `events.jsonl`, `activity_hourly.csv`, `segments.jsonl`,
`gallery.json`, `processed.json`.

## Known limits
- Default weights are generic COCO YOLO: fine for side/oblique views, **fails on overhead views**.
  Fine-tune on your own barn footage (or a cow dataset) and pass `--model best.pt --classes 0`.
- Cow ID is an appearance heuristic (colour + coarse pattern). Expect ID fragmentation in
  crowds, and look-alike cows being merged. Treat it as a starting point; for reliable ID use
  ear tags / a trained re-ID model.
- Activity (moving/standing/lying_like) and mounting are bounding-box heuristics with tunable
  thresholds (`--move-thresh`, `--lying-ratio`, `--mount-*`). Calibrate on your own camera
  before trusting alerts. They were NOT validated on real barn footage.
