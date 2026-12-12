# Validation Record

Tested on Windows, Python 3.14, CPU inference, October 2026. These are development checks on small clips, not a claim of professional or perfect accuracy.

## Footage And Model Provenance

- Public indoor back-view practice clip: [author's original video](https://github.com/asigatchov/fast-volleyball-tracking-inference/blob/3aad1b98b5b744afb0100418e95892a5b0c23865/examples/gtu_20250316_002.mp4). 1920x1080, 991 frames, 29.970 fps, 33.07 seconds. SHA-256: `d92c2e1b3014efd51c62e917488366d8804b225ed4aaad77c025d5af914f7a80`.
- Existing local Italy/Germany back-view clip: 1920x1080, 717 frames, 30 fps, 23.9 seconds. It is separate from the downloaded example, but its relationship to model training data is unknown.
- VballNet V4 model: the author's pretrained nine-frame grayscale ONNX network, pinned at the same revision. SHA-256: `8eea11cc5c881fa008ec55b0f5732ab79f2e0e1833d7f586e680f3aaa98e4b8c`. The MIT license and provenance accompany the bundled weights.
- Video files, screenshots and generated analyses remain ignored by Git. The public sample is downloaded only for local testing; footage is not redistributed in this repository.

## Ball Localization

The coding agent visually labelled selected original frames; these labels are **not independently verified expert ground truth**. The public example could overlap the author's training set. Development choices were informed by these clips, so neither is a clean held-out evaluation.

V4 ran across both complete videos. The comparison uses YOLO26 sports-ball detection with SAHI tiles on the same labelled frames. The V4 heatmap threshold is 0.5; the YOLO confidence threshold is 0.2. Their scores have different meanings. Correct localization requires error <=12 original-image pixels. A mislocalized detection counts as both a false positive and a missed ball.

| Clip / Detector | Labelled Frames | Correct Visible Balls | False Positives | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public practice / V4 | 10 visible | 7 / 10 | 1 | 87.5% | 70.0% |
| Public practice / YOLO + tiles | 10 visible | 2 / 10 | 2 | 50.0% | 20.0% |
| Italy/Germany / V4 | 10 visible + 2 absent | 10 / 10 | 1 | 90.9% | 100.0% |
| Italy/Germany / YOLO + tiles | 10 visible + 2 absent | 3 / 10 | 9 | 25.0% | 30.0% |

The V4 Italy/Germany mean localization error was 3.25 px across the ten visible detections. It falsely identified part of a player's body at frame 450. The public clip contains misses and a wrong localization; its mean error across returned visible-frame detections was 27.04 px. Neither sparse sample measures full-video false-positive rate. The final Italy/Germany pipeline retained the same 12-label score after temporal outlier filtering.

## Six-Player Identity

The Italy/Germany analysis covers frames 180-716 (537 frames). Players were seeded as P1=#4, P2=#9, P3=#17, P4=#11, P5=#26, P6=#31. A first run exposed P2 dropping to 9.1% coverage when raw IDs changed between overlapping near/far players.

The revised association uses original and adaptive uniform descriptors, short image-motion prediction and global matching. Final observed-frame coverage: P1 98.9%, P2 93.1%, P3 100%, P4 99.6%, P5 97.4%, P6 99.8%. **Coverage is not identity accuracy.**

Thirty body-point identity checks (six players at frames 180, 240, 330, 420, 510) all matched the expected roster in the final output. Two initially swapped frame-330 labels were corrected after examining visible jersey numbers; a frame-240 point was moved from overlapping boxes to the player's torso. The corrected labels were used for evaluation. These sparse development checks do not establish zero identity switches between checked frames, and are not HOTA/IDF1 scores.

Final downstream analysis was replayed from captured raw player detections after association changes; ball inference, pose, metrics, overlays and encoding ran again. Replay is explicitly separate from fresh player inference.

### Difficult Practice Clip And Corrections

The public practice clip also ran through fresh player inference and full remaining-rally analysis (frames 210-990, 781 frames). Seed order: P1 black #7 front-left, P2 black top/white knee pads back-left, P3 red shirt back-centre, P4 grey shirt front-centre, P5 white shirt/red shorts back-right, P6 blue shirt/black trousers front-right. Automatic coverage was 97.7%, 98.6%, 100%, **23.7%**, **52.6%**, 99.1% respectively. Visual inspection found wrong associations as well as missing identities. Mixed clothing, similar near/far players and occlusion remain serious failure cases.

The browser correction test saved three explicit identity anchors at frame 690, reloaded the page, rebuilt analysis, decoded the new video and downloaded its tracking CSV. P1/P5 were missing at the labelled body points beforehand; P6 was already correct. All three matched the supplied identities afterward, and every frame retained at most one observation per P1-P6 slot. Corrected P5 coverage rose from 52.6% to 91.0%; P4 remained 23.7% because its missing observations were not invented. These are **user-assisted correction checks, not autonomous accuracy improvements or full-trajectory correctness scores**. Associations before/after the correction frames still need review.

The public pipeline retained 703 ball observations and four automatic contact candidates, with no accepted 3D fit or height. Correction anchors are in `tests/fixtures/online_identity_corrections.json`; their pixel coordinates and seed order are specific to this source video.

## Height And Contacts

The Italy/Germany run produced three automatic contact candidates before browser tests added a manual event. The accepted automatic height was approximately 3.06 m; other candidate heights were unavailable. There is no measured reference confirming that value. The conditional gravity solver accepted 158 observed ball frames; acceptance only establishes compatibility with the restricted model and pixel-noise gates.

Exact synthetic trajectories test numerical recovery; short, unobservable and inconsistent trajectories test abstention. Real-world height accuracy, contact recall, action-classification accuracy, drag/spin effects and sensitivity to calibration still require reference measurements. The wide-angle public practice clip failed net calibration with the selected endpoints, so its test uses court-only calibration and reports height unavailable.

## Functional Checks

The wrist-inference reach filter was replayed on the saved player and ball observations from both clips, using cached wrist predictions for retained crops. It selected 144 of 1,406 previous pose calls on the corrected practice session and 91 of 850 on the match session. Recomputing contacts yielded identical rows for all five practice candidates and all three match candidates. These counts measure inference work. End-to-end runtime also includes player tracking, ball inference and video encoding.

- Full suite: 52 tests passed, including exclusive manual anchors, invalid-correction rejection, fresh-ID guards and generation publication. Tracker/API tests also passed after the confidence setting was connected to per-job tracker configuration.
- `python -m compileall -q .` and Ruff undefined-name/import checks passed.
- Actual website upload, calibration, full remaining-rally processing and MP4/CSV/PNG generation were exercised.
- Chromium checks passed at desktop, 768 px and 390 px: decoded video, nonblank canvas/map pixels, responsive overflow checks, reviewed stats, downloads and refresh recovery.
- A real browser-driven identity rebuild passed on the public practice clip; API regressions verify failed rebuilds retain previous exports and successful rebuilds preserve reviewed stats.
- One upstream Starlette warning advises a future HTTP test-client migration; it did not fail the suite.

## Reproduction

```powershell
python tools/fetch_research_sample.py
python tools/benchmark_footage.py --video sample_data/research_backview.mp4 --output output/online-benchmark --baseline --labels tests/fixtures/online_ball_labels.json
python app.py
```

For a generated session:

```powershell
python tools/evaluate_session.py --session VIDEO_UUID --ball-labels tests/fixtures/independent_ball_labels.json --roster-labels tests/fixtures/roster_audit.json
node tools/browser-smoke.mjs --session VIDEO_UUID
```

Use those labels only with their corresponding source video and frame numbering. `node tools/browser-identity.mjs --session PRACTICE_VIDEO_UUID` modifies the practice test session using the documented correction anchors and rebuilds its exports. It is not an automatic identity evaluation.

`tools/reanalyse_session.py --session VIDEO_UUID` regenerates a test session from saved player candidates with the server stopped; it preserves identity anchors but overwrites that session's analyses and reviews. `--fresh-players` reruns player inference only when no saved identity anchors exist. Unlike the website's atomic generation workflow, this development tool writes in place. For independent accuracy estimates, label entire new matches, include absent-ball frames, and reserve them before tuning.
