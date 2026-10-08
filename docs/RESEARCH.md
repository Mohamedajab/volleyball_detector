# Research And Accuracy Decisions

Research reviewed for the website migration, October 2026. These are public methods, not access to Balltime's proprietary models. Their benchmark results are not this project's measured accuracy.

## Player Identity

[Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/) describes BoT-SORT appearance-assisted tracking and ByteTrack association. This project uses those established implementations and keeps human-confirmed six-player identities separate from raw tracks. Appearance can help occlusion recovery, but teammates in identical uniforms remain ambiguous.

[Balltime's manual identification workflow](https://academy.balltime.com/record-and-upload-your-videos/setting-up-your-videos/manual-player-identification) and [its FAQ](https://academy.balltime.com/getting-started/faqs) expose human identification/correction as part of their public workflow. That supports using roster confirmation and event review here; it does not reveal their model architecture or establish equivalent performance.

## Small And Temporal Ball Models
Short-gap roster recovery also checks a compact torso HSV histogram from the confirmed player. This is an additional conservative uniform-colour gate, not learned jersey recognition and not a replacement for BoT-SORT's appearance features. It can reject a differently coloured opponent but cannot distinguish identical teammates reliably.


[SAHI](https://obss.github.io/sahi/) provides overlapping sliced inference for small-object detection. This is integrated directly, not reimplemented. Its cost is additional passes through the network; improvements on the user's videos must be evaluated rather than assumed.

[TrackNetV3](https://github.com/qaz812345/TrackNetV3) uses temporal heatmaps and recovery for shuttlecocks. Its badminton weights are not treated as volleyball weights. [WASB-SBDT](https://github.com/nttcom/WASB-SBDT), a research baseline, publishes a [volleyball model column](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md); adopting that entire framework would require its preprocessing, weight license and dataset evaluation to be validated separately. It is not the default backend here.

[VballNet](https://github.com/asigatchov/vball-net) is a volleyball-focused MIT-licensed temporal heatmap implementation with an ONNX interface. This project's optional adapter follows the documented three-RGB-frame input and three-heatmap output contract. The adapter is unit-tested with a synthetic runtime; actual third-party weights are not bundled or benchmarked. Official weight provenance and local validation are required before use.

## Contact Height And 3D

[Where Is The Ball? (CVPR Sports Workshop 2025)](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Ponglertnapakorn_Where_Is_The_Ball_3D_Ball_Trajectory_Estimation_From_2D_CVPRW_2025_paper.html) studies learned 3D trajectory reconstruction from 2D evidence. It is a materially different problem from applying a floor homography to an airborne ball. A single ray needs additional depth/trajectory constraints.

Here, the known court and net tape support a restricted vertical fit at an assumed ground XY position. The analytic projection solver, height bounds and residual gates improve numerical correctness. They do not remove errors in the selected net points or assumed ball depth. Heights are ball-centre estimates, not exact contact-surface measurements. Genuine 3D ball paths require stronger calibration/constraints or synchronized cameras.

## Evaluation Before Accuracy Claims

- Detection: human-labelled held-out match videos, visible and invisible frames, pixel localization error, precision and recall; report thresholds and sampling bias.
- Identity: manually assigned six-player trajectories, ID switches, fragmentation, coverage and association metrics across crossings/occlusions. Coverage alone is not accuracy.
- Contacts: human-labelled contact timestamps and players, missed/false contacts and action classification errors.
- Height: reference measurements or synchronized calibrated cameras; absolute metre error versus court/net-point perturbation and ground-position ambiguity.
- Split training/validation/test data by entire source video or match, not adjacent random frames.

The website includes reviewed ball labels and video-separated dataset export to start this evaluation loop. It does not silently train on its own predictions, label unreviewed frames as negatives, or present heuristic scores as calibrated probabilities. Functional smoke tests are recorded separately from accuracy evidence.
