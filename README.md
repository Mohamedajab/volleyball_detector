# AI Volleyball Performance Analyzer

A local-first volleyball analysis website by **Mohamed Ajab**.

## Overview

Upload a back-view volleyball clip, calibrate the court, lock the camera-side six-player team, and review movement and ball-contact candidates in a browser. The former Streamlit entrypoint has been replaced by a FastAPI website with a standalone HTML/CSS/JavaScript frontend.

Inspired by platforms such as Balltime, this is an academic/portfolio implementation, not a copy of their proprietary software or a validated professional measurement system. **Small exploratory tests are documented; perfect accuracy and Balltime parity are not claimed.**

## Key Features

- Responsive video workspace with background jobs, progress, cancellation and session recovery.
- Four-corner calibration, numeric-coordinate fallback, metric court-line overlays and a synchronized 2D map.
- YOLO26 Small player detection, BoT-SORT appearance assistance or ByteTrack.
- Exactly six manually confirmed near-side teammates, exposed as P1-P6 rather than an ever-growing roster.
- Manual jersey labels and highlighted-player selection. Jersey numbers are not automatically recognized.
- Gap-aware median-smoothed positions, estimated distance/speed, tracked time and visible-frame coverage.
- Bundled, genuinely pretrained volleyball-specific VballNet V4 neural network: nine grayscale frames, nine ball heatmaps and radius maps. CPU ONNX inference works without separately hunting for ball weights.
- Optional YOLO/SAHI baseline for comparison, temporal teleport rejection, and the legacy three-RGB-frame ONNX adapter.
- Adaptive player appearance, weak-detection association, original-ID recovery and two-sided observed-tracklet recovery. Ambiguous identities still need review.
- Frame-specific identity corrections with exclusive P1-P6 assignments, saved correction history, and a rebuild of video/metrics/CSVs that preserves reviewed stat events.
- Confidence-filtered pose wrists near detected balls, conservative contact candidates, and optional net-tape height calibration.
- Manual ball/ground-point contact-height measurements, explicit reviewed stat events, and editable contact review.
- Conditional gravity-constrained 3D flight fits with observability, residual and image-noise gates. Short/ambiguous trajectories abstain; contact-height disagreements are rejected.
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
10. When an identity switches, choose the person-check icon, select P1-P6, click that player's detected box and save the identity. Repeat at later failures as necessary, then rebuild analysis. Saved corrections can be revisited or removed. Missing detections cannot be restored by this tool.
    In Identity mode, choose a tracking gap to seek its first missing frame. Click again where player boxes overlap to cycle through the observed detections.
11. Review contact candidates, correct their player/event, and check Reviewed. Add missed stat events manually. Height mode needs both net endpoints; mark the ball centre and its assumed vertical ground point.
12. Export the results. Ball-label mode supports visible ball centres and explicitly reviewed invisible frames.

Changing the player model, detection threshold or tracker requires another preview and roster lock. Calibration changes invalidate older analysis. Other settings and the highlighted player may be changed before analysis.

## Tech Stack

Python, FastAPI, Uvicorn, OpenCV, Ultralytics, PyTorch, ONNX Runtime, SAHI, SciPy, NumPy, Pandas, Matplotlib and bundled FFmpeg. The browser uses standard JavaScript, Canvas and locally packaged Lucide icons.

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
  sequence_ball.py           Bundled nine-frame volleyball neural model
  flight_3d.py               Conditional gravity-constrained reconstruction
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

One worker processes inference jobs in sequence, avoiding shared mutable model/tracker state between videos. Sessions persist locally; refresh or reopen the same `?video=UUID` URL to resume. Server restarts mark interrupted jobs for retry. New analysis/rebuild files are published through one generation pointer only after completion; failures preserve the last completed video and CSVs. Pending identity edits display the previous analysis until rebuilt.

## How It Works

### Video Upload

Uploads are limited to 2 GB, saved under generated session IDs, and checked with OpenCV. Frames are served at their original resolution so click coordinates do not depend on screen size. MP4/H.264 is the most reliable input.

### Court Calibration

OpenCV validates a convex, non-crossed four-corner polygon. The target coordinates are `(0,0), (9,0), (9,18), (0,18)`. The near team plays in approximately `0 <= y <= 9`.

### Homography Mapping

The bottom centre of each player box is mapped to court metres. Inverse homography draws boundaries, the centre line at 9 m, and attack lines at 6 m and 12 m. This transformation applies to points on the **floor plane only**. Jumping feet are not ground-truth floor locations.

### Player Detection And Tracking

YOLO26 Small is the default; local player weights and YOLOv8 Nano are available. BoT-SORT uses appearance assistance and motion; ByteTrack is a fallback. Weak detections reach the tracker's second association stage instead of being discarded before tracking. Persistent callbacks are enabled from the first frame, with state cleared once per job.

Torso appearance adapts while retaining the original uniform descriptor as a reference against drift. Global Hungarian matching combines image-centre motion, appearance and a small raw-ID continuity bonus. Short image extrapolation limits errors after partial occlusion; airborne feet do not immediately break an otherwise continuous identity. Replacement fragments normally require near-court position, with a short image-continuity exception for jumps. Offline tracklets use at least three agreeing identity anchors to recover existing observations before/after a gap; no synthetic missing boxes are counted. Matching original IDs can recover long gaps with appearance evidence. Raw IDs can still fragment or swap. The confirmed roster never grows beyond six, and ambiguous unknown fragments remain missing. Reassociated IDs are flagged for review. Coverage reports visibility, **not identity accuracy**.

Manual identity anchors reset the corresponding player's appearance/motion state at an observed frame. A detection cannot belong to two players in that frame. Rebuild uses saved raw player observations and reruns ball, pose, metrics and exports; it does not fabricate missing player boxes. Explicit anchors and subsequent associations are marked in the tracking CSV. Corrections guide future association but cannot guarantee correctness throughout later occlusions. Kills and other human-reviewed stat events are preserved.

### Ball Detection

The default is the bundled MIT-licensed `models/vballnet_v4.onnx`, pretrained by Alexander Sigatchov. Input is nine grayscale frames at 512x288; output is nine location heatmaps plus learned radius planes. Weighted component centres are restored to original video pixels. Partial batches are padded at the end without shifting frame numbers; batches are anchored to the source timeline. Isolated teleports can be rejected using both neighbours, preserving real contact turns. Model provenance, revision and SHA-256 are recorded alongside the weights.

Select the YOLO comparison backend to use `models/ball.pt` or general YOLO26 sports-ball weights, optionally with SAHI tiles. No bright-object fallback is used. The older optional `models/vballnet.onnx` contract is retained if the bundled V4 file is unavailable. See [models/README.md](models/README.md).

The CSV's `court_x_m/court_y_m` remain explicitly **image-to-floor projections**. With valid net calibration, sufficiently long, consistent flight segments may also receive separate `world_x_m/world_y_m/ball_height_m` estimates from a gravity-only model. The map uses accepted flight XY estimates where available, otherwise the clearly labelled floor fallback. These are conditional reconstructions, not triangulation. A single image ray cannot uniquely determine a ball's world position without additional constraints.

### Movement And Contact Analysis

Five-observation median smoothing operates separately across short contiguous track segments. Distance excludes gaps over 0.25 seconds and steps implying speeds above 10 m/s. Estimates still include detection jitter and ground-contact assumptions.

Contact candidates require upper-body/wrist proximity and a trajectory change. Separate local temporal fits estimate incoming/outgoing velocity; time-based suppression selects the best-supported impact frame. Labels such as set/attack are guesses, not final stat-sheet decisions. Two known-height net points augment the ground homography into a vertical projection. Height is solved analytically, rejected outside 0-4.5 m or above 8 px residual, and assumes a known ground point directly under the ball.

Experimental 3D fits solve initial XYZ/velocity under gravity and refine image reprojection with robust nonlinear least squares. At least 12 observations, 0.35 seconds of flight, a nondegenerate solve, physical bounds, low reprojection residual and an image-noise height standard deviation below 0.3 m are required. Accepted fits can cross-check contact height; inconsistent depths/heights are rejected. **That uncertainty is conditional on the model and excludes camera errors, lens distortion, drag/spin and incorrect impact segmentation. It is not a certified accuracy interval.**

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

Each session stores state in `output/sessions/<UUID>/`. Completed files are in its current `analysis-<generation UUID>/` folder; older sessions may use the session root. The API/download links select the current generation automatically. Ball labels remain in the session root. Previous generations stay on disk for recovery and consume additional space.

| File | Content |
| --- | --- |
| `annotated_video.mp4` | H.264 court/player/ball annotations; highlighted player chosen before processing |
| `player_tracking.csv` | Confirmed-team observations, raw IDs, roster IDs and selected-player flags |
| `team_players.csv` | Movement estimates, visible frames and coverage for P1-P6 |
| `ball_tracking.csv` | Observed ball pixels, model source and approximate floor projections |
| `ball_contacts.csv` | Contact candidates plus subsequent human reviews/manual events |
| `reviewed_stat_sheet.csv` | Counts from reviewed, classified events only |
| `top_down_court.png` | Static team path and ball projection |
| `analysis_manifest.json` | Calibration, matrices, selected roster/settings, identity anchors and limitations |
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

Real tests include a downloaded public indoor back-view clip (991 frames, approximately 33 seconds) and an existing professional back-view clip (717 frames). Detection was run across both full videos, and website analysis/export was exercised over complete remaining-rally intervals rather than only two seconds. Exploratory ball-coordinate and player-identity checks, source hashes, known failures and reproduction commands are in [docs/VALIDATION.md](docs/VALIDATION.md). These are **not held-out full-match or expert-labelled accuracy certifications**.

Fetch and reproduce the online ball comparison:

```powershell
python tools/fetch_research_sample.py
python tools/benchmark_footage.py --video sample_data/research_backview.mp4 --output output/online-benchmark --baseline --labels tests/fixtures/online_ball_labels.json
```

Browser checks (server running):

```powershell
npm ci
npx playwright install chromium
npm run test:web
```

`node tools/browser-smoke.mjs --latest` also exercises a completed real-video session created by `tools/smoke_video.py`. Browser screenshots/reports stay in ignored `output/browser-tests/`. Tests cover desktop, 768 px and 390 px layouts, canvas pixels, playback, reviews, exports and refresh.

`node tools/browser-identity.mjs --session VIDEO_UUID --labels tests/fixtures/online_identity_corrections.json` exercises saved corrections and a complete rebuild. This **modifies the test session** and requires the documented public practice clip with the same P1-P6 seed order. Supply corresponding labels for other footage; never reuse another video's pixel coordinates.

For genuine model improvement, label multiple complete videos, including explicit negatives. Export **different videos** into train/validation/test splits to avoid adjacent-frame leakage:

```powershell
python -m tools.export_ball_dataset --train TRAIN_VIDEO_UUID --val VAL_VIDEO_UUID --test TEST_VIDEO_UUID
python tools/train_ball_model.py --data training/ball_dataset/ball.yaml --epochs 100 --device cpu
```

Use a GPU device such as `--device 0` for practical training. Inspect exported circular-box labels first; ball radius is manually supplied. Never turn unreviewed frames into negative labels. Compare precision/recall on held-out matches and audit identity swaps and contact-height errors against reference measurements before promoting weights to `models/ball.pt`. The bundled V4 network is **third-party pretrained**, not newly trained by this project.

## Limitations

- Fixed-camera, back-view clips with all court corners visible are required. Pans, zooms, cuts and changing lens distortion invalidate the single calibration.
- Six-player locking limits the roster size; it does not guarantee identity correctness. Similar jerseys, overlapping blockers and long occlusions still cause missed or mistaken associations.
- Jersey entries are labels, not OCR/ReID training. Identity corrections can reconnect an existing roster player to a detected box after a gap. Undetected/fully occluded players stay missing; substitutions require another clip/preview.
- The default ball detector is volleyball-trained, but motion blur, occlusion, small balls, different venues and false detections on bodies remain difficult. The author's example may overlap its training data; this is not a clean held-out test.
- Per-session ball scores cover only reviewed frames and can be biased; they are not a global accuracy certification.
- Contact guesses require review. Zero confirmed contacts does not prove that no contacts happened.
- Single-camera ball/contact-height estimates depend on camera angle, correct net endpoints, calibration quality, assumed ground position and detection quality. Small reprojection error is not proof of metric accuracy.
- Airborne ball floor projections and airborne player feet are not true ground positions. Gravity fits are conditional, can be absent entirely on difficult footage, and are not validated with real-world 3D reference measurements.
- Jump height is unavailable in the active workflow. Speed/distance are approximate, not biomechanics measurements.
- CPU inference, tiled detection and re-encoding are slow. Start with a short rally or a short analysis duration.
- Cancellation is cooperative between inference frames; model loading and final encoding may finish before cancellation is observed.
- Local videos and outputs remain on disk until manually removed. They are never committed by the workflow.
- There is no public-hosting authentication, automatic retention policy or proprietary Balltime model.

## Research And Future Improvements

The implementation decisions and source comparisons are documented in [docs/RESEARCH.md](docs/RESEARCH.md). Priorities are volleyball-specific held-out evaluation, learned sports ReID and legibility-aware jersey recognition, better occlusion detection, calibrated multi-camera/reference height validation, rally/action models and longer-match performance testing.

## Author

**Mohamed Ajab**
Academic project rebuilt as a portfolio-oriented sports-video workspace.
