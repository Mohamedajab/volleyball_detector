"""Reproducible inference, unannotated sheets, and labelled localisation tests."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS_DIR
from src.sequence_ball import SequenceBallDetector
from src.precision import evaluate_ball_labels, SmallBallDetector
from src.detection import load_ball_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/benchmark"))
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--labels", type=Path)
    parser.add_argument(
        "--frames", default="0,30,60,90,120,150,180,210,240,270,300,330"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    selected = [int(n) for n in args.frames.split(",") if int(n) < count]
    sheet = None
    for i, number in enumerate(selected):
        cap.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read frame {number}")
        cv2.imwrite(str(args.output / f"frame_{number}.jpg"), frame)
        thumb = cv2.resize(frame, (640, 360))
        cv2.putText(
            thumb,
            f"Frame {number}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        if sheet is None:
            import numpy as np

            sheet = np.zeros(((len(selected) + 2) // 3 * 360, 1920, 3), dtype=np.uint8)
        sheet[i // 3 * 360 : (i // 3 + 1) * 360, i % 3 * 640 : (i % 3 + 1) * 640] = (
            thumb
        )
    cap.release()
    cv2.imwrite(str(args.output / "unannotated_sheet.jpg"), sheet)
    started = time.monotonic()
    detector = SequenceBallDetector(MODELS_DIR / "vballnet_v4.onnx")
    predictions = []
    for number, candidates, _ in detector.iter_video(args.video, 0, count):
        if candidates:
            d = candidates[0]
            predictions.append(
                dict(
                    frame_number=number,
                    ball_center_x=(d.bbox[0] + d.bbox[2]) / 2,
                    ball_center_y=(d.bbox[1] + d.bbox[3]) / 2,
                    confidence=d.confidence,
                )
            )
    (args.output / "temporal.json").write_text(
        json.dumps(predictions, indent=2), encoding="utf-8"
    )
    report = dict(
        video=args.video.name,
        frame_count=count,
        fps=fps,
        temporal_detections=len(predictions),
        temporal_seconds=round(time.monotonic() - started, 2),
    )
    if args.baseline:
        model, _ = load_ball_model()
        baseline = SmallBallDetector(model, 0.2, True)
        rows = []
        cap = cv2.VideoCapture(str(args.video))
        for number in selected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, frame = cap.read()
            candidates = baseline.detect(frame) if ok else []
            if candidates:
                d = candidates[0]
                rows.append(
                    dict(
                        frame_number=number,
                        ball_center_x=(d.bbox[0] + d.bbox[2]) / 2,
                        ball_center_y=(d.bbox[1] + d.bbox[3]) / 2,
                    )
                )
        cap.release()
        (args.output / "baseline.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )
    if args.labels:
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        report["temporal_evaluation"] = evaluate_ball_labels(labels, predictions)
        baseline_path = args.output / "baseline.json"
        if baseline_path.exists():
            report["baseline_evaluation"] = evaluate_ball_labels(
                labels, json.loads(baseline_path.read_text())
            )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
