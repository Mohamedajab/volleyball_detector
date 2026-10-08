"""Train a volleyball detector from YOLO-format labels."""

from pathlib import Path
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a volleyball ball detector")
    parser.add_argument("--data", type=Path, default=Path("training/ball.yaml"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    data = args.data
    if not data.exists():
        raise SystemExit(
            "Create training/ball.yaml from ball.yaml.example after labelling frames."
        )
    result = YOLO("yolo26s.pt").train(
        data=str(data),
        epochs=args.epochs,
        imgsz=1280,
        batch=args.batch,
        device=args.device,
        project="runs/ball",
        name="volleyball",
        patience=20,
    )
    print("Training complete. Copy the validated best.pt to models/ball.pt.")
    print(result.save_dir)


if __name__ == "__main__":
    main()
