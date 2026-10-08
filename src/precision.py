"""Small-object inference and gap-aware smoothing, without invented observations."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .detection import Detection, detect_balls, _looks_like_ball_class


class SmallBallDetector:
    def __init__(self, model, threshold=0.2, tiled=True):
        self.model, self.threshold, self.tiled = model, threshold, tiled
        self.sliced_model = None
        if tiled and model is not None:
            from sahi.models.ultralytics import UltralyticsDetectionModel

            self.sliced_model = UltralyticsDetectionModel(
                model=model,
                confidence_threshold=threshold,
                device=str(model.device),
                image_size=640,
            )

    def detect(self, frame):
        if self.model is None:
            return []
        if not self.tiled:
            return detect_balls(self.model, frame, self.threshold)
        from sahi.predict import get_sliced_prediction

        prediction = get_sliced_prediction(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            self.sliced_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=True,
            verbose=0,
        )
        candidates = []
        for obj in prediction.object_prediction_list:
            if not _looks_like_ball_class(obj.category.name):
                continue
            bbox = tuple(map(float, obj.bbox.to_xyxy()))
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if 3 <= w <= frame.shape[1] * 0.12 and 3 <= h <= frame.shape[0] * 0.12:
                candidates.append(
                    Detection(bbox, obj.score.value, obj.category.id, obj.category.name)
                )
        return sorted(candidates, key=lambda d: -d.confidence)


def smooth_team_positions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["track_id", "frame_number"]).copy()
    for coordinate in ("court_x_m", "court_y_m"):
        out[coordinate + "_raw"] = out[coordinate]
    for _, player in out.groupby("track_id"):
        segments = player.timestamp_seconds.diff().gt(0.25).cumsum()
        for _, segment in player.groupby(segments):
            for coordinate in ("court_x_m", "court_y_m"):
                filtered = (
                    segment[coordinate].rolling(5, center=True, min_periods=1).median()
                )
                out.loc[segment.index, coordinate] = filtered.to_numpy()
    return out.sort_values(["frame_number", "track_id"]).reset_index(drop=True)


def evaluate_ball_labels(labels, predictions, tolerance_px=12):
    """Score only explicitly human-reviewed frames, including reviewed negatives."""
    predicted = {int(p["frame_number"]): p for p in predictions}
    tp = fp = fn = correct_absent = 0
    errors = []
    for label in labels:
        candidate = predicted.get(int(label["frame_number"]))
        if not label["visible"]:
            fp += candidate is not None
            correct_absent += candidate is None
        elif candidate is None:
            fn += 1
        else:
            error = float(
                np.hypot(
                    candidate["ball_center_x"] - label["x"],
                    candidate["ball_center_y"] - label["y"],
                )
            )
            errors.append(error)
            if error <= tolerance_px:
                tp += 1
            else:
                fp += 1
                fn += 1
    return dict(
        reviewed_frames=len(labels),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        correct_absent=correct_absent,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        mean_error_px=float(np.mean(errors)) if errors else None,
        tolerance_px=tolerance_px,
    )


def filter_ball_outliers(df, frame_width):
    """Reject isolated teleports using both neighbours; preserve impact turns."""
    if len(df) < 3:
        return df.copy()
    out = df.sort_values("frame_number").reset_index(drop=True).copy()
    keep = np.ones(len(out), dtype=bool)
    points = out[["ball_center_x", "ball_center_y"]].to_numpy(dtype=float)
    frames = out.frame_number.to_numpy()
    for i in range(1, len(out) - 1):
        if frames[i] - frames[i - 1] > 5 or frames[i + 1] - frames[i] > 5:
            continue
        incoming = np.linalg.norm(points[i] - points[i - 1])
        outgoing = np.linalg.norm(points[i + 1] - points[i])
        neighbours = np.linalg.norm(points[i + 1] - points[i - 1])
        gate = frame_width * 0.10
        if incoming > gate and outgoing > gate and neighbours < gate:
            keep[i] = False
    return out[keep].reset_index(drop=True)
