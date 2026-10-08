# AI Volleyball Performance Analyzer

A local-first volleyball analysis website by **Mohamed Ajab**.

## Overview

Upload a back-view volleyball clip, calibrate the court, lock the camera-side six-player team, and review movement and ball-contact candidates in a browser. The former Streamlit entrypoint has been replaced by a FastAPI website with a standalone HTML/CSS/JavaScript frontend.

Inspired by platforms such as Balltime, this is an academic/portfolio implementation, not a copy of their proprietary software or a validated professional measurement system. **No claim of perfect or benchmarked volleyball accuracy is made.**

## Key Features

- Responsive video workspace with background jobs, progress, cancellation and session recovery.
- Four-corner calibration, numeric-coordinate fallback, metric court-line overlays and a synchronized 2D map.
- YOLO26 Small player detection, BoT-SORT appearance assistance or ByteTrack.
- Exactly six manually confirmed near-side teammates, exposed as P1-P6 rather than an ever-growing roster.
- Manual jersey labels and highlighted-player selection. Jersey numbers are not automatically recognized.
- Gap-aware median-smoothed positions, estimated distance/speed, tracked time and visible-frame coverage.
- Overlapping SAHI tiles for small-ball detection, followed by temporal association; no brightness fallback masquerading as neural detections.
- Optional three-frame VballNet-compatible ONNX ball heatmaps.
- Confidence-filtered pose wrists near detected balls, conservative contact candidates, and optional net-tape height calibration.
- Manual ball/ground-point contact-height measurements, explicit reviewed stat events, and editable contact review.
- Kills, attack errors/attempts, hitting percentage, serves, aces, service errors, assists, digs and blocks counted **only from reviewed events**.
- H.264 video with browser seeking, tracking/contact/stat CSVs, court PNG and a ZIP export.
- Human ball labels, per-session precision/recall at a 12-pixel tolerance, and a video-separated training-dataset exporter.

## Demo Workflow

1. Start with `python app.py` and open [the local website](http://127.0.0.1:8000).
2. Upload a clean MP4, MOV, AVI or MKV. Prefer one short rally filmed with a fixed camera behind the baseline.
3. Choose the first analysis frame where the full court and all six teammates are visible.
4. Mark **near left, near right, far right, far left**. Coordinates refer to the full 18 m court, not just the near half.
5. Optionally mark the net tape directly above the left and right **court sidelines**, not the outside net posts. Set its known height (e.g. 2.43 m or 2.24 m).
6. Save calibration and run the three-second tracking preview.
7. Select a preview frame, click exactly six near-side player boxes, optionally enter jersey labels, and lock the roster.
8. Choose a highlighted player and analysis duration. A duration of 0 processes the remaining video from the calibration frame.
9. Generate analysis. Scrub the annotated video and inspect the court map, movement table and coverage.
10. Review contact candidates, correct their player/event, and check Reviewed. Add missed stat events manually. Height mode needs both net endpoints; mark the ball centre and its assumed vertical ground point.
11. Export the results. Ball-label mode supports visible ball centres and explicitly reviewed invisible frames.

Changing the player model, detection threshold or tracker requires another preview and roster lock. Calibration changes invalidate older analysis. Other settings and the highlighted player may be changed before analysis.

## Tech Stack

Python, FastAPI, Uvicorn, OpenCV, Ultralytics, PyTorch, SAHI, SciPy, NumPy, Pandas, Matplotlib and bundled FFmpeg. The browser uses standard JavaScript, Canvas and locally packaged Lucide icons. ONNX Runtime is optional.

**Node.js is not required to run the website.** It is only needed for frontend development tools and browser tests. There is no CDN dependency and no Streamlit dependency.

## System Architecture

```text
app.py                       Local website server
web/
  index.html                 Application workspace
  app.js                     Calibration, playback, review and exports
  styles.css                 Responsive layout
  vendor/                    Lucide icons and upstream license
src/
  web_api.py                 Validated HTTP API, session isolation, jobs
  pipeline.py                End-to-end inference and output orchestration
  config.py                  Relative paths and court constants
  video_utils.py             Frame extraction and metadata
  detection.py               Neural models and confidence-filtered pose
  tracking.py                Player tracking and observations
  roster.py                  Six-person identity gates
  precision.py               SAHI inference, smoothing, ball evaluation
  temporal_ball.py           Optional three-frame ONNX adapter
  calibration.py             Homography and court-line projection
  camera_3d.py               Vertical calibration and height fitting
  pose_enrichment.py         Targeted wrist inference
  volleyball_metrics.py      Movement and contact candidates
  analysis.py                Movement helpers and legacy jump research
  stat_sheet.py              Human-reviewed official-style counts
  visualisation.py           Annotation and map export
  export_utils.py            Video and CSV writers
tools/                       Dataset export, training, smoke tests
tests/                       API, geometry, roster and metrics tests
models/                      Local trusted weights
uploads/<session UUID>/      Input videos, excluded from Git
output/sessions/<UUID>/      Independent analysis outputs, excluded from Git
```

One worker processes inference jobs in sequence, avoiding shared mutable model/tracker state between videos. Sessions persist locally; refresh or reopen the same `?video=UUID` URL to resume. Server restarts mark interrupted jobs for retry.

## How It Works

### Video Upload

Uploads are limited to 2 GB, saved under generated session IDs, and checked with OpenCV. Frames are served at their original resolution so click coordinates do not depend on screen size. MP4/H.264 is the most reliable input.

### Court Calibration

OpenCV validates a convex, non-crossed four-corner polygon. The target coordinates are `(0,0), (9,0), (9,18), (0,18)`. The near team plays in approximately `0 <= y <= 9`.

### Homography Mapping

The bottom centre of each player box is mapped to court metres. Inverse homography draws boundaries, the centre line at 9 m, and attack lines at 6 m and 12 m. This transformation applies to points on the **floor plane only**. Jumping feet are not ground-truth floor locations.

### Player Detection And Tracking

YOLO26 Small is the default; local player weights and YOLOv8 Nano are available. BoT-SORT uses appearance assistance and motion; ByteTrack is a fallback. Short-gap recovery also checks the confirmed player's torso-colour histogram. Raw IDs can still fragment or swap. The confirmed roster never grows beyond six, never borrows another locked player's original raw ID, and leaves long/ambiguous gaps missing. Reassociated IDs are flagged for review. Coverage reports visibility, **not identity accuracy**.

### Ball Detection

The default ball model is `models/ball.pt` when present, otherwise the general YOLO26 sports-ball class. SAHI overlapping tiles preserve more detail for small objects at a significant CPU cost. Temporal association requires repeated observed detections; it does not invent extrapolated ball positions.

If `models/vballnet.onnx` exists, the optional temporal backend uses three consecutive RGB frames. See [models/README.md](models/README.md). It is not enabled without appropriate weights and ONNX Runtime.

The court ball path is explicitly an **image-to-floor projection**, not a recovered airborne XY/3D trajectory. A single image ray cannot uniquely determine a ball's world position without additional constraints.

### Movement And Contact Analysis

Five-observation median smoothing operates separately across short contiguous track segments. Distance excludes gaps over 0.25 seconds and steps implying speeds above 10 m/s. Estimates still include detection jitter and ground-contact assumptions.

Contact candidates require upper-body/wrist proximity and a trajectory change. Labels such as set/attack are guesses, not final stat-sheet decisions. Two known-height net points augment the ground homography into a vertical projection. Height is solved analytically, rejected outside 0-4.5 m or with excessive pixel residual, and assumes a known ground point directly under the ball.

Height refers approximately to the **ball centre**, not a precisely measured hand/ball contact surface. Manual ground-point selection improves control but does not remove monocular depth ambiguity.

The website intentionally reports jump height as unavailable: bounding-box motion alone cannot reliably distinguish a jump from perspective, crouching or player motion. Legacy jump helpers remain as research utilities, not active performance claims.

## Installation

Python 3.11 or 3.12 is recommended for broad ML-wheel compatibility. The current workspace was also exercised with Python 3.14 on Windows. CPU inference works; a compatible CUDA PyTorch installation improves speed.

Windows PowerShell:

```powershell
git clone https://github.com/Mohamedajab/volleyball_detector.git
cd volleyball_detector
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Already have the repository:

```powershell
git pull
python -m pip install -r requirements.txt
python app.py
```

First inference may download official YOLO weights. For offline use, place trusted weights in `models/` in advance. Downloads and missing model errors are shown by the processing job.

## Running The App

```powershell
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Stop older Streamlit processes with Ctrl+C; the website no longer uses `streamlit run app.py`.

If port 8000 is occupied:

```powershell
python app.py --port 8001
```

The default server binds to loopback. It is a local website, **not an authenticated public hosting service**. Do not expose it directly to the internet. Production deployment needs authentication, a reverse proxy with body limits, TLS, durable storage, retention controls and a proper job queue.

## Output Files

Each session has independent files in `output/sessions/<UUID>/`:

| File | Content |
| --- | --- |
| `annotated_video.mp4` | H.264 court/player/ball annotations; highlighted player chosen before processing |
| `player_tracking.csv` | Confirmed-team observations, raw IDs, roster IDs and selected-player flags |
| `team_players.csv` | Movement estimates, visible frames and coverage for P1-P6 |
| `ball_tracking.csv` | Observed ball pixels, model source and approximate floor projections |
| `ball_contacts.csv` | Contact candidates plus subsequent human reviews/manual events |
| `reviewed_stat_sheet.csv` | Counts from reviewed, classified events only |
| `top_down_court.png` | Static team path and ball projection |
| `analysis_manifest.json` | Calibration, matrices, selected roster/settings and limitations |
| `ball_labels.csv` | Only explicitly human-labelled frames |
| `analysis.zip` | Available exports bundled |

Video timestamps and frame numbers refer to the original clip. A limited-duration run annotates only that interval while preserving the original video timeline. Audio is not retained. Table/CSV reviews update immediately; the encoded video contains the candidates present at generation time. Browser highlighting can change without rewriting that video.

## Validation And ML Improvement

```powershell
python -m pip install -r requirements-dev.txt
python -m compileall .
python -m pytest -q
python -m ruff check app.py src tests --select F
```

The migration was exercised end-to-end on a two-second analysis window of an existing 1920x1080 back-view clip: real neural player/ball inference, six-player locking, CSV/PNG output and browser-playable H.264 export. This is a **functional smoke test, not an accuracy benchmark or a full-match validation**.

Browser checks (server running):

```powershell
npm ci
npx playwright install chromium
npm run test:web
```

`node tools/browser-smoke.mjs --latest` also exercises a completed real-video session created by `tools/smoke_video.py`. Browser screenshots/reports stay in ignored `output/browser-tests/`. Tests cover desktop, 768 px and 390 px layouts, canvas pixels, playback, reviews, exports and refresh.

For genuine model improvement, label multiple complete videos, including explicit negatives. Export **different videos** into train/validation/test splits to avoid adjacent-frame leakage:

```powershell
python -m tools.export_ball_dataset --train TRAIN_VIDEO_UUID --val VAL_VIDEO_UUID --test TEST_VIDEO_UUID
python tools/train_ball_model.py --data training/ball_dataset/ball.yaml --epochs 100 --device cpu
```

Use a GPU device such as `--device 0` for practical training. Inspect exported circular-box labels first; ball radius is manually supplied. Never turn unreviewed frames into negative labels. Compare precision/recall on held-out matches and audit identity swaps and contact-height errors against manual/video reference measurements before promoting weights to `models/ball.pt`. No new trained weights are bundled or claimed here.

## Limitations

- Fixed-camera, back-view clips with all court corners visible are required. Pans, zooms, cuts and changing lens distortion invalidate the single calibration.
- Six-player locking limits the roster size; it does not guarantee identity correctness. Similar jerseys, overlapping blockers and long occlusions still cause missed or mistaken associations.
- Jersey entries are labels, not OCR/ReID training. Substitutions and re-identification after long gaps require another clip/preview.
- General COCO ball detection is not volleyball-specific training. Motion blur, small balls, occlusion and distant crowds remain difficult. Temporal weights from another dataset also need local validation.
- Per-session ball scores cover only reviewed frames and can be biased; they are not a global accuracy certification.
- Contact guesses require review. Zero confirmed contacts does not prove that no contacts happened.
- Single-camera ball/contact-height estimates depend on camera angle, correct net endpoints, calibration quality, assumed ground position and detection quality. Small reprojection error is not proof of metric accuracy.
- Airborne ball floor projections and airborne player feet are not true ground positions.
- Jump height is unavailable in the active workflow. Speed/distance are approximate, not biomechanics measurements.
- CPU inference, tiled detection and re-encoding are slow. Start with a short rally or a short analysis duration.
- Cancellation is cooperative between inference frames; model loading and final encoding may finish before cancellation is observed.
- Local videos and outputs remain on disk until manually removed. They are never committed by the workflow.
- There is no public-hosting authentication, automatic retention policy or proprietary Balltime model.

## Research And Future Improvements

The implementation decisions and source comparisons are documented in [docs/RESEARCH.md](docs/RESEARCH.md). Priorities are volleyball-specific held-out evaluation, identity-correction timelines, trained jersey recognition, multi-camera or physics-constrained 3D reconstruction, better rally/action models and longer-match performance testing.

## Author

**Mohamed Ajab**
Academic project rebuilt as a portfolio-oriented sports-video workspace.
