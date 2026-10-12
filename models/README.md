# Model Files

Only load weights from sources you trust. PyTorch weight files can contain executable serialized content. Review model/data licenses before public or commercial deployment, including [Ultralytics licensing](https://www.ultralytics.com/license).

| Filename | Purpose |
| --- | --- |
| `yolo26s.pt` | Default general player/sports-ball detector; official weights downloaded on first inference if absent |
| `best.pt` | Local custom player weights, used only with Local player weights in the website |
| `ball.pt` | A validated volleyball-specific YOLO detector; preferred over general sports-ball weights |
| `yolov8n.pt` | Smaller player detector for slower computers |
| `yolov8n-pose.pt` | Local pose weights; otherwise the loader attempts official YOLO26 Nano Pose |
| `vballnet.onnx` | Optional three-frame volleyball heatmap model; takes priority over YOLO ball inference when present |
| `vballnet_v4.onnx` | Bundled default: volleyball-trained nine-frame grayscale heatmaps plus radius planes, under 1 MB |

The original project's tracked `best.pt` and pose file are retained. The small V4 ONNX model is explicitly included so the default ball workflow actually works after cloning. Other newly downloaded/trained `.pt` and `.onnx` files are ignored. Model age or size does not establish accuracy on a new volleyball clip.

## Bundled Volleyball Model

Author: Alexander Sigatchov. Source: [Fast Volleyball Tracking Inference](https://github.com/asigatchov/fast-volleyball-tracking-inference), revision `3aad1b98b5b744afb0100418e95892a5b0c23865`, original file `VballNetV4c_seq9_grayscale_20260908_213829.onnx`. SHA-256: `8eea11cc5c881fa008ec55b0f5732ab79f2e0e1833d7f586e680f3aaa98e4b8c`.

See `vballnet_v4.provenance.json` and the retained MIT license in `VBALLNET_LICENSE.txt`. Input `[B,9,288,512]` is grayscale float32 divided by 255; output `[B,18,288,512]` contains nine heatmaps followed by nine radius maps. Runtime uses CPU ONNX with four inference threads. Radius is regressed as a fraction of source-frame width, not interpreted as a heatmap-box diameter.

This project did not train this network. Exploratory tests and domain-transfer limitations are recorded in [../docs/VALIDATION.md](../docs/VALIDATION.md). The upstream author's performance table is not our benchmark.

## Optional Temporal Ball Backend

Install `python -m pip install -r requirements-ml.txt`. Obtain an appropriate ONNX model from the [VballNet author repository](https://github.com/asigatchov/vball-net), verify its provenance, licensing and validation data, and place it at `models/vballnet.onnx`.

Supported contract: one float32 RGB input `[1,9,H,W]` made from three consecutive frames normalized to 0-1, and output probability heatmaps `[1,3,H,W]`, ordered oldest to newest. H and W must be fixed positive integers. No padding/duplication of initial frames is reported as observed tracking. The first two frames have no temporal prediction.

This adapter is contract-tested, not benchmarked with the author's weights. A file with the right name but a different contract fails with a visible job error instead of silently producing incorrect coordinates. YOLO tiled-inference settings are not used by the temporal backend; its heatmap threshold is at least 0.5.

## Training

Use the website to label ball centres/radii and explicit invisible frames. `tools/export_ball_dataset.py` exports YOLO images/labels using disjoint video IDs for train/validation/test. Inspect labels and train with `tools/train_ball_model.py --data training/ball_dataset/ball.yaml --device 0`. Evaluate on unseen matches before promoting the trained `best.pt` to `models/ball.pt`. Training is not performed automatically on unverified predictions.
