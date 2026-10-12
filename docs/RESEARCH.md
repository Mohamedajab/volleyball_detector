# Research And Accuracy Decisions

Research reviewed for the website migration and accuracy overhaul, October 2026. These are public methods, not access to Balltime's proprietary models. Their benchmark results are not this project's measured accuracy.

## Player Identity

[Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/) describes BoT-SORT appearance-assisted tracking and ByteTrack association. This project uses those established implementations and keeps human-confirmed six-player identities separate from raw tracks. Appearance can help occlusion recovery, but teammates in identical uniforms remain ambiguous.

[Balltime's manual identification workflow](https://academy.balltime.com/record-and-upload-your-videos/setting-up-your-videos/manual-player-identification) and [its FAQ](https://academy.balltime.com/getting-started/faqs) expose human identification/correction as part of their public workflow. That supports using roster confirmation and event review here; it does not reveal their model architecture or establish equivalent performance.

The implemented correction tool lets the reviewer select an observed box at a particular frame and assign it to P1-P6. These hard anchors reset appearance/motion state, transfer exclusive raw-track ownership and propagate through subsequent association. They are not extra players or invented observations. Rebuilding reruns downstream analysis and publishes video, metrics and CSVs together; failed jobs leave the previous completed generation intact. Reviewed stat events survive identity rebuilds.

### Jersey Recognition And Sports Trackers

[Koshkina and Elder's official CVPRW 2024 implementation](https://github.com/mkoshkina/jersey-number-pipeline) combines legibility filtering, pose-guided torso crops, fine-tuned PARSeq text recognition, ReID outlier removal and tracklet-level consolidation. Its published weights/experiments target hockey and soccer, not volleyball. The repository specifies PyTorch 1.9 and several separate environments and carries a CC BY-NC 3.0 license. We did not bundle its code or claim to have installed or validated automatic jersey recognition. A future volleyball OCR experiment should use a legibility gate and agreement across frames; a single guessed number must not silently overwrite a locked identity.

[Deep-EIoU's official implementation](https://github.com/hsiangwei0903/Deep-EIoU) publishes sports detector and OSNet ReID checkpoints and combines expanded-overlap motion association with learned appearance. Its documented environment uses Python 3.7, PyTorch 1.13 and CUDA 11.6. This is a useful comparison candidate, not proof that swapping tracker names improves this Windows/CPU application. It was researched but not integrated; the tested path remains maintained Ultralytics tracking plus the explicit six-player association/correction layer. A sports-trained ReID ablation on held-out volleyball clips is still needed.

## Small And Temporal Ball Models
Short-gap roster recovery also checks a compact torso HSV histogram from the confirmed player. This is an additional conservative uniform-colour gate, not learned jersey recognition and not a replacement for BoT-SORT's appearance features. It can reject a differently coloured opponent but cannot distinguish identical teammates reliably.


[SAHI](https://obss.github.io/sahi/) provides overlapping sliced inference for small-object detection. This is integrated directly, not reimplemented. Its cost is additional passes through the network; improvements on the user's videos must be evaluated rather than assumed.

[TrackNetV3](https://github.com/qaz812345/TrackNetV3) uses temporal heatmaps and recovery for shuttlecocks. Its badminton weights are not treated as volleyball weights. [WASB-SBDT](https://github.com/nttcom/WASB-SBDT), a research baseline, publishes a [volleyball model column](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md); adopting that entire framework would require its preprocessing, weight license and dataset evaluation to be validated separately. It is not the default backend here.

[VballNet](https://github.com/asigatchov/vball-net) and the author's newer [Fast Volleyball Tracking Inference](https://github.com/asigatchov/fast-volleyball-tracking-inference) provide volleyball-focused temporal models. The newer official repository includes small MIT-licensed V4 weights, documented nine-grayscale-frame preprocessing, nine heatmaps plus radius maps, and public indoor back-view footage. This overhaul actually downloads, pins, attributes, bundles and runs that model. It replaces the generic COCO ball detector as the default, rather than merely adding an optional unloaded adapter. The older RGB adapter remains compatible. Our independent decoder validates tensor contracts and preserves partial-batch frame alignment.

[SportsMOT (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.pdf) documents sports-specific identity difficulty, including volleyball players with similar appearance and rapid motion. Its [MixSort implementation](https://github.com/MCG-NJU/MixSort) combines motion and learned appearance and reports association metrics. We retain maintained BoT-SORT/ByteTrack implementations rather than transplanting a separate older GPU training environment without testing it on Windows. We fix weak-detection input, persistent callbacks, adaptive appearance and observed-tracklet recovery, and audit labelled identities separately from coverage. We do not claim these are MixSort weights or trained jersey OCR.

[Balltime's recording guidance](https://academy.balltime.com/getting-started/faqs) recommends stable elevated baseline footage and avoids wide-angle optics. Its [attack-height guide](https://academy.balltime.com/video-breakdowns/attack-height) ties height overlays to court setup, while its [practice workflow](https://academy.balltime.com/record-and-upload-your-videos/setting-up-your-videos/uploading-practice-videos) includes manual athlete identification and grading attack outcomes. Those are observable workflow lessons, not disclosure of its neural architecture. They support calibration, explicit identity confirmation, and reviewed official-style statistics here.

## Contact Height And 3D

[Where Is The Ball? (CVPR Sports Workshop 2025)](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Ponglertnapakorn_Where_Is_The_Ball_3D_Ball_Trajectory_Estimation_From_2D_CVPRW_2025_paper.html) studies learned 3D trajectory reconstruction from 2D evidence. It is a materially different problem from applying a floor homography to an airborne ball. A single ray needs additional depth/trajectory constraints.

Here, the known court and net tape support a restricted vertical fit at an assumed ground XY position. The analytic projection solver, height bounds and residual gates improve numerical correctness. They do not remove errors in the selected net points or assumed ball depth. Heights are ball-centre estimates, not exact contact-surface measurements.

[Single-camera volleyball trajectory reconstruction research](https://scholar.nycu.edu.tw/en/publications/3d-ball-trajectory-reconstruction-from-single-camera-sports-video/) and [GraviCap (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/papers/Dabral_Gravity-Aware_Monocular_3D_Human-Object_Reconstruction_ICCV_2021_paper.pdf) motivate using physical dynamics as additional depth constraints. Our conditional implementation fits six initial-position/velocity parameters under fixed gravity, robustly minimizes image reprojection and abstains on short, degenerate, physically implausible or uncertain segments. It is an independently implemented baseline, not their neural models or a claim of equivalent results. Model-only image-noise covariance is not a bound on calibration/drag/spin errors; real-world height validation remains outstanding.

## Evaluation Before Accuracy Claims

- Detection: human-labelled held-out match videos, visible and invisible frames, pixel localization error, precision and recall; report thresholds and sampling bias.
- Identity: manually assigned six-player trajectories, ID switches, fragmentation, coverage and association metrics across crossings/occlusions. Coverage alone is not accuracy.
- Contacts: human-labelled contact timestamps and players, missed/false contacts and action classification errors.
- Height: reference measurements or synchronized calibrated cameras; absolute metre error versus court/net-point perturbation and ground-position ambiguity.
- Split training/validation/test data by entire source video or match, not adjacent random frames.

The website includes reviewed ball labels and video-separated dataset export to start this evaluation loop. It does not silently train on its own predictions, label unreviewed frames as negatives, or present heuristic scores as calibrated probabilities. Functional smoke tests are recorded separately from accuracy evidence.

The actual practice-video audit found high-coverage wrong identities and low-coverage occluded players despite better ball detection. This finding is recorded in [VALIDATION.md](VALIDATION.md), rather than treating six roster slots or a high coverage percentage as successful person identification. Corrected-frame checks are labelled user-assisted and are not included in autonomous accuracy claims.
