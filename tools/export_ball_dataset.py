"""Export human-reviewed session frames as YOLO labels, split by whole video.

Example: python -m tools.export_ball_dataset --train UUID UUID --val UUID --test UUID
Unreviewed frames are deliberately not exported as negative training examples.
"""

import argparse
import json
from pathlib import Path
from uuid import UUID
import cv2
from src.config import OUTPUT_DIR, UPLOADS_DIR, PROJECT_ROOT
from src.video_utils import extract_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--val", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "training" / "ball_dataset"
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(
            "Output directory must be empty. Use a new dataset directory to avoid stale labels and split leakage."
        )
    groups = {"train": args.train, "val": args.val, "test": args.test}
    identities = [str(UUID(identity)) for ids in groups.values() for identity in ids]
    if len(set(identities)) != len(identities):
        parser.error("One video cannot appear in multiple dataset splits.")
    count = 0
    for split, ids in groups.items():
        for identity in ids:
            identity = str(UUID(identity))
            state = json.loads(
                (OUTPUT_DIR / "sessions" / identity / "session.json").read_text(
                    encoding="utf-8"
                )
            )
            video = UPLOADS_DIR / identity / ("video" + state["suffix"])
            for label in state["labels"]:
                frame = extract_frame(video, label["frame_number"])
                if frame is None:
                    raise ValueError(
                        f"Cannot decode {identity} frame {label['frame_number']}"
                    )
                image_dir = args.output / "images" / split
                label_dir = args.output / "labels" / split
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{identity}_{label['frame_number']}"
                if not cv2.imwrite(str(image_dir / (stem + ".jpg")), frame):
                    raise RuntimeError("Image export failed.")
                text = ""
                if label["visible"]:
                    h, w = frame.shape[:2]
                    r = label["radius_px"]
                    x1, x2 = max(0, label["x"] - r), min(w, label["x"] + r)
                    y1, y2 = max(0, label["y"] - r), min(h, label["y"] + r)
                    text = f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
                (label_dir / (stem + ".txt")).write_text(text, encoding="ascii")
                count += 1
    import yaml

    (args.output / "ball.yaml").write_text(
        yaml.safe_dump(
            dict(
                path=str(args.output.resolve()),
                train="images/train",
                val="images/val",
                test="images/test",
                names={0: "volleyball"},
            )
        ),
        encoding="utf-8",
    )
    print(
        f"Exported {count} reviewed frames to {args.output}. Audit labels before training."
    )


if __name__ == "__main__":
    main()
