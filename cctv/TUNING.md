# Tuning guide: every knob, what it does, and the next steps after field recording

Knobs are grouped by where they live. "Effect" says what moves when you turn it up.

## A. ESP32 camera (`settings` per camera in `config.json`, or the camera web UI)

| Knob | Range | What it does / how to use it |
|---|---|---|
| `framesize` | QQVGA..UXGA | Resolution. Higher = more pixels per cow (better detection, better ID) but lower fps, more WiFi load, bigger files. VGA/SVGA is the realistic sweet spot; QVGA loses distant cows. |
| `quality` | 4-63 (**lower = better**) | JPEG quantiser. Low numbers = sharper, bigger frames, lower fps. 10-12 is a good start; above ~20 blocks hurt detection of coat patterns. |
| `brightness`, `contrast`, `saturation` | -2..2 | Image tone. Your sample clips are heavily over-exposed: try `brightness -1`, `ae_level -1/-2` first. |
| `aec`, `ae_level`, `aec_value`, `aec2` | auto-exposure on/off, bias -2..2, manual 0-1200, night-ish "AEC DSP" | Exposure control. Auto + negative `ae_level` protects highlights (white sky behind dark cows). Manual `aec_value` gives constant exposure but fails as light changes. |
| `agc`, `agc_gain`, `gainceiling` | auto-gain on/off, manual 0-30, 0-6 | Sensor gain. Higher = brighter in the dark but noisier. Cap `gainceiling` to limit noise at night. |
| `awb`, `awb_gain`, `wb_mode` | on/off, on/off, 0-4 | White balance. Matters for colour-based cow ID: keep it fixed (`awb 0`, fixed `wb_mode`) so a cow's colour doesn't drift through the day. |
| `lenc`, `bpc`, `wpc`, `raw_gma`, `dcw` | on/off | Lens-shading correction, bad/white pixel correction, gamma, downsize. Leave on. |
| `hmirror`, `vflip` | 0/1 | Orientation. Part of your sample footage was upside-down: set `vflip 1` + `hmirror 1` to fix at the source (a rotated image hurts detection). |
| `special_effect` | 0-6 | Colour effects. Keep 0. |
| `led_intensity` | 0-255 | Flash LED (AI-Thinker). Do not use for 24/7 monitoring (heat, disturbs cows). |
| `xclk` (sketch `config.xclk_freq_hz`) | 10-20 MHz | Sensor clock. 20 MHz is default; 10 MHz is more stable on poor wiring but lowers fps. |
| `config.fb_count`, `grab_mode`, `jpeg_quality` (sketch) | | Frame buffers (2 + `CAMERA_GRAB_LATEST` keeps video current, needs PSRAM). Initial JPEG quality. |
| Hardware (not software) | | **Placement matters more than any knob**: mount fixed, 3-4 m high, angled so cows are >=100 px tall in VGA; avoid facing the sky/sun; use a NIR/IR-cut-removed module + IR light for night. |

## B. Recorder (`config.json`)

| Knob | What it does |
|---|---|
| `segment_seconds` | File length. Short = analysis latency is low, more files; long = fewer files, a crash loses more. |
| `target_fps` | Max frames stored per second. Cannot exceed what the camera delivers. Keep near the real stream fps so timing in the analyzer is accurate. |
| `stall_timeout_s`, `reconnect_delay_s` | How quickly a dead stream is noticed / retried. |
| `max_storage_gb` | Disk budget; oldest segments are deleted first. |
| `timestamp_overlay` | Burns time into pixels. Disable if you do not want text over the cows (it is also in the index, so you do not need it). |

## C. Detector (`cow_analyzer.py` arguments; the model itself)

| Knob | Effect |
|---|---|
| `--model` | The biggest lever. `yolo11n/s/m/l/x` trade speed for accuracy; **fine-tuned weights beat any size of generic model**. |
| `--classes` | Which class IDs count. COCO cow = 19. Your own model: its own IDs (e.g. `0`). |
| `--conf` | Detection threshold. Lower = more cows found but more false positives; raise to cut clutter. Tune on your validation set, typically 0.25-0.4. |
| `--imgsz` | Inference resolution. Your frames are small (400x296), so >640 gives no new information; 480-640 is fine and faster. |
| `--stride` | Analyse every Nth frame. Higher = faster, but tracking breaks if cows move far between frames. At 15 fps, 3 is a good start. |
| `--device` | `cpu`, `0` (GPU). A GPU makes `m`/`l` models practical in real time. |
| NMS IoU (`iou=` in `model.track`) | Overlap above which two boxes are merged. Lower it if herded cows merge into one box, raise if one cow gets two boxes. (Not exposed yet; one-line change.) |

## D. Tracking (`--tracker bytetrack.yaml`, or a custom YAML copied from ultralytics)

| Knob | Effect |
|---|---|
| `track_high_thresh` / `track_low_thresh` | Confidence split for ByteTrack's two matching passes. Lower `low` recovers occluded/dim cows. |
| `new_track_thresh` | Confidence needed to start a new track. Higher = fewer ghost tracks. |
| `track_buffer` | Frames a lost track is kept alive. Raise (e.g. 30-60) when cows are often hidden behind poles/other cows; too high causes ID swaps. |
| `match_thresh` | IoU needed to link a detection to a track. Lower = more tolerant of fast movement. |
| `--min-track-frames` | Drops short ghost tracks (default 5). |
| Swap tracker | `botsort.yaml` adds camera-motion compensation and optional appearance re-ID. |

## E. Cow identity (`--id-threshold`, `--max-embs`, `embed_crop`)

| Knob | Effect |
|---|---|
| `--id-threshold` (default 0.90) | Cosine similarity to reuse an existing ID. Higher = more new IDs (fragmentation); lower = different cows merged. Tune against clips where you know the cows. |
| `--max-embs` | Embeddings averaged per track (30). More = steadier, slower. |
| `embed_crop` | Colour-histogram bins and the 16x8 pattern grid. For real reliability replace with a trained re-ID embedding or ear-tag/collar numbers. |
| `gallery.json` | Editable: delete/merge IDs by hand and name real cows (e.g. `cow_003` -> `1042`). |

## F. Activity and mounting heuristics

| Knob | Effect |
|---|---|
| `--move-window` (3 s) | Seconds over which displacement is measured. Longer = ignores jitter but slower to react. |
| `--move-thresh` (0.05 body-widths/s) | Above this a cow is "moving". Raise if standing cows are labelled moving (box jitter); lower for slow walking. |
| `--lying-ratio` (0.55) | Box height/width below this = "lying_like". Depends on camera angle; calibrate with a few labelled lying/standing cows. |
| `--mount-overlap` (0.30) | Fraction of the smaller box that must overlap. |
| `--mount-above` (0.15) | How far (in mounted-cow heights) the mounter's centre must sit above. |
| `--mount-min-seconds` (2) | How long the posture must persist. Raise to cut false alarms. |
| size ratio 0.5-2.0 (in `find_mounting`) | Rejects perspective overlaps between near and far cows. |

## G. Fine-tuning the model itself (training hyper-parameters, `yolo train ...`)

| Knob | What it does |
|---|---|
| Base weights | Start from `yolo11s.pt`; `n` for edge boxes, `m` for accuracy if you have a GPU. |
| `epochs` | Passes over the data. 50-100 with early stopping (`patience=20`) is typical. |
| `imgsz` | Train at the size you deploy at (640, or 480 for these small frames). |
| `batch` | Images per step (limited by GPU RAM). |
| `lr0`, `lrf`, `optimizer` | Learning rate and decay. For fine-tuning use a small `lr0` (0.001-0.002); `optimizer=AdamW` is a safe default. |
| `freeze` | Number of backbone layers frozen. `freeze=10` helps when you have <500 labelled images. |
| Augmentation: `hsv_h/s/v`, `degrees`, `fliplr`, `flipud`, `scale`, `mosaic`, `mixup`, `translate` | Teaches robustness to what you will really see. For you: strong `hsv_v` (over-exposure), blur, JPEG-compression noise, `flipud`/`degrees=180` only if some cameras are inverted, `scale` for distance. |
| `cls`, `box`, `dfl` | Loss weights. Rarely touched. |
| Classes | Define your own: `cow`, plus behaviour classes if you train a behaviour model (`standing`, `lying`, `eating`, `mounting`, `walking`). |
| `val` split | Split **by camera/day**, not random frames, or the score will look better than reality. |

## Next steps after field recording

1. **Fix the capture first (day 1-2).** Mount cameras fixed, check a day of footage for over-exposure, night, motion blur. Set exposure/orientation/WB in `config.json`, record again. Aim for cows >=100 px tall.
2. **Collect a varied set**: daytime, dusk, night (IR), rain, crowded feeding time, calm periods. Several days, 2+ cameras if possible.
3. **Baseline**: run `evaluate_model.py` + `make_report.py` on the new footage. This tells you the generic model's failure modes (night? occlusion? overhead?).
4. **Label** 300-1000 frames: sample frames spread over times/cameras (use `evaluate_model.py` disagreements or low-confidence frames to find hard ones). Tools: CVAT, Label Studio, Roboflow. Start with one class (`cow`). Auto-label with the generic model and correct the errors; that is 5-10x faster.
5. **Fine-tune a detector** on those labels (section G), validate on a held-out *day/camera*. Compare to the baseline with the same report.
6. **Tracking**: tune `track_buffer`, `--stride` on a few minutes of crowded footage; check ID swaps by watching `--annotate` output.
7. **Identity**: pick a strategy. Ear-tag/collar numbers (OCR) or a trained re-ID model are reliable; coat appearance alone is only good for distinct coats. Manually seed `gallery.json` from known cows.
8. **Behaviour**: label short clips with the behaviours you need (standing, lying, mounting, chin-resting, walking). Either train YOLO classes for them (as the estrus papers do) or train a small classifier on tracked crops. Replace the geometric heuristics in `classify_activity`/`find_mounting`.
9. **Estrus logic**: heat is a *change versus that cow's own baseline*. Accumulate per-cow `activity_hourly.csv` for >=2 weeks, then alert on e.g. activity >1.5-2x the cow's rolling baseline, plus mounting events and reduced lying time. Validate against farm records (insemination/heat dates) before trusting alerts.
10. **Operate**: run recorder + analyzer as services (systemd), monitor disk and camera uptime, back up `analysis/`, add a notification (email/Telegram) for `possible_mounting` events.
