"""Analysis orchestrator shared by API jobs and smoke tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg

from .analysis import records_to_dataframe
from .ball_tracking import BallTracker
from .calibration import compute_homography
from .camera_3d import build_projection_matrix
from .config import DEFAULT_TRACKER_BACKEND, MODELS_DIR
from .detection import load_detection_model, load_ball_model, load_pose_model
from .export_utils import write_annotated_video, write_tracking_csv
from .flight_3d import reconstruct_ball_flights
from .pose_enrichment import enrich_hands_near_ball
from .precision import SmallBallDetector, smooth_team_positions, filter_ball_outliers
from .roster import team_records, ROSTER_ORDER
from .tracking import run_tracking_on_video
from .visualisation import generate_team_ball_court_map
from .volleyball_metrics import (
    ball_records_to_dataframe,
    estimate_ball_record,
    estimate_contacts,
    estimate_player_table,
)


def json_records(df):
    return json.loads(df.to_json(orient="records"))


def web_video(source: Path, destination: Path):
    """Produce browser-playable H.264, with seeking metadata at file start."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(source),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=3600,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if (
        result.returncode
        or not destination.exists()
        or destination.stat().st_size < 100
    ):
        raise RuntimeError("Browser video encoding failed: " + result.stderr[-600:])
    return destination


def track_preview(video, calibration, settings, metadata, progress):
    model, source = load_detection_model(settings["player_model"])
    h, _ = compute_homography(calibration["corners"])
    rows = run_tracking_on_video(
        str(video),
        model,
        h,
        settings["confidence"],
        90,
        30,
        frame_limit=max(1, round(metadata["fps"] * 3)),
        tracker_backend=DEFAULT_TRACKER_BACKEND
        if settings["tracker"] == "botsort"
        else "bytetrack.yaml",
        start_frame=calibration["frame_number"],
        progress_callback=progress,
    )
    if not rows:
        raise ValueError(
            "No players detected. Try a clearer frame, lower confidence, or another player model."
        )
    return rows, source


def analyse(
    video,
    output,
    calibration,
    settings,
    roster,
    metadata,
    progress,
    *,
    player_rows=None,
    identity_anchors=None,
):
    h, inverse = compute_homography(calibration["corners"])
    model, player_source = load_detection_model(settings["player_model"])
    duration = settings["duration_seconds"]
    limit = round(duration * metadata["fps"]) if duration else None
    rows = (
        player_rows
        if player_rows is not None
        else run_tracking_on_video(
            str(video),
            model,
            h,
            settings["confidence"],
            90,
            30,
            frame_limit=limit,
            start_frame=calibration["frame_number"],
            tracker_backend=DEFAULT_TRACKER_BACKEND
            if settings["tracker"] == "botsort"
            else "bytetrack.yaml",
            progress_callback=lambda p, m: progress(p * 0.43, m),
        )
    )
    df = records_to_dataframe(rows, selected_track_id=1)
    (output / "player_candidates.json").write_text(json.dumps(rows), encoding="utf-8")
    team = team_records(
        df, roster["track_ids"], roster["frame_number"], identity_anchors
    )
    if team.empty:
        raise ValueError(
            "The locked roster was not recovered. Rerun the preview with the same settings and select visible players."
        )
    team = smooth_team_positions(team)
    selected = settings.get("selected_player_id", 1)
    team["selected_player"] = team.track_id.eq(selected)
    team["jump_height_estimate_m"] = float("nan")
    # Ball inference is explicit: never replace a failed neural model with bright
    # objects that might be hands, lights, or shirt logos.
    temporal_path = MODELS_DIR / "vballnet.onnx"
    sequence_path = MODELS_DIR / "vballnet_v4.onnx"
    use_sequence = settings.get("ball_backend", "temporal") == "temporal"
    if use_sequence and sequence_path.is_file():
        from .sequence_ball import SequenceBallDetector

        detector = SequenceBallDetector(sequence_path, settings["ball_confidence"])
        ball_source = sequence_path.name
    elif use_sequence and temporal_path.is_file():
        from .temporal_ball import TemporalBallDetector

        detector = TemporalBallDetector(temporal_path, settings["ball_confidence"])
        ball_source = temporal_path.name
    else:
        ball_model, ball_source = load_ball_model()
        if ball_model is None:
            raise RuntimeError(
                "Ball model unavailable. Place trusted weights at models/ball.pt or connect to download YOLO26."
            )
        detector = SmallBallDetector(
            ball_model, settings["ball_confidence"], settings["tiled_ball"]
        )
    tracker = BallTracker()
    start = calibration["frame_number"]
    end = (
        min(metadata["frame_count"], start + limit)
        if limit
        else metadata["frame_count"]
    )
    ball_rows = []
    if use_sequence and sequence_path.is_file():
        for number, candidates, _ in detector.iter_video(
            video,
            start,
            end,
            lambda p, m: progress(0.43 + 0.27 * p, m),
        ):
            if candidates:
                record = estimate_ball_record(
                    candidates[0], number, number / metadata["fps"], h
                )
                record["source"] = "volleyball_temporal_v4"
                ball_rows.append(record)
    else:
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        try:
            for number in range(start, end):
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = number / metadata["fps"]
                detection = tracker.update(
                    detector.detect(frame), [], timestamp, frame.shape
                )
                if detection is not None:
                    record = estimate_ball_record(detection, number, timestamp, h)
                    record["source"] = (
                        "temporal_heatmap"
                        if temporal_path.is_file()
                        else "neural_tiled"
                        if settings["tiled_ball"]
                        else "neural"
                    )
                    ball_rows.append(record)
                progress(
                    0.43 + 0.27 * (number - start + 1) / max(1, end - start),
                    f"Detecting ball: frame {number + 1} / {end}",
                )
        finally:
            cap.release()
    balls = filter_ball_outliers(
        ball_records_to_dataframe(ball_rows), metadata["width"]
    )
    progress(0.71, "Estimating visible wrists near detected balls")
    pose_model, pose_source = load_pose_model()
    team = enrich_hands_near_ball(
        video,
        team,
        balls,
        pose_model,
        progress_callback=lambda p, m: progress(0.71 + 0.04 * p, m),
    )
    projection = None
    if len(calibration.get("net_points", [])) == 2:
        projection, _ = build_projection_matrix(
            inverse, calibration["net_points"], calibration["net_height_m"]
        )
    contacts = estimate_contacts(team, balls, ROSTER_ORDER, metadata["fps"], projection)
    balls = reconstruct_ball_flights(balls, projection, contacts)
    # Two estimates must agree before a flight fit can refine a contact height.
    # The fitted noise interval does not include camera calibration uncertainty.
    contacts["height_method"] = "assumed_player_ground"
    contacts["height_noise_std_m"] = float("nan")
    fitted_balls = {int(row.frame_number): row for row in balls.itertuples()}
    for index, contact in contacts.iterrows():
        ball = fitted_balls.get(int(contact.frame_number))
        if ball is None or ball.position_source != "gravity_model_estimate":
            continue
        if not math.isfinite(contact.contact_height_estimate_m):
            continue
        if (
            math.hypot(
                ball.world_x_m - contact.court_x_m, ball.world_y_m - contact.court_y_m
            )
            > 1.5
        ):
            contacts.at[index, "contact_height_estimate_m"] = float("nan")
            contacts.at[index, "confidence_note"] += (
                "; height rejected: fitted ball depth differs from player ground position"
            )
            continue
        if abs(ball.ball_height_m - contact.contact_height_estimate_m) > 0.4:
            contacts.at[index, "contact_height_estimate_m"] = float("nan")
            contacts.at[index, "confidence_note"] += (
                "; height rejected: flight/ground estimates disagree"
            )
        elif 0 <= ball.ball_height_m <= 4.5 and ball.height_noise_std_m <= 0.3:
            contacts.at[index, "contact_height_estimate_m"] = round(
                ball.ball_height_m, 2
            )
            contacts.at[index, "height_noise_std_m"] = ball.height_noise_std_m
            contacts.at[index, "height_method"] = "gravity_fit_with_ground_agreement"
            contacts.at[index, "confidence_note"] += (
                "; conditional gravity fit agrees with ground assumption"
            )
    contacts["Reviewed"] = False
    contacts["Event"] = ""
    contacts["id"] = [f"contact-{i}" for i in range(len(contacts))]
    table = estimate_player_table(team, ROSTER_ORDER, metadata["fps"], "roster_id")
    span = max(1, end - roster["frame_number"])
    table["coverage_pct"] = (100 * table.frames / span).clip(upper=100).round(1)
    for name, data in [
        ("player_tracking", team),
        ("team_players", table),
        ("ball_tracking", balls),
        ("ball_contacts", contacts),
    ]:
        if name == "player_tracking":
            write_tracking_csv(data, output / (name + ".csv"))
        else:
            data.to_csv(output / (name + ".csv"), index=False)
    generate_team_ball_court_map(
        team, balls, ROSTER_ORDER, output / "top_down_court.png"
    )
    progress(0.76, "Rendering court and locked-player annotations")
    raw = write_annotated_video(
        video,
        team,
        selected,
        inverse,
        metadata["fps"],
        [],
        output_path=output / "annotated_raw.mp4",
        ball_df=balls,
        team_track_ids=ROSTER_ORDER,
        contacts_df=contacts,
        progress_callback=lambda p, m: progress(0.76 + 0.17 * p, m),
    )
    progress(0.94, "Encoding browser video")
    web_video(raw, output / "annotated_video.mp4")
    warnings = [
        "Single-camera heights assume the ball is vertically above the player's ground point.",
        "Ball court coordinates remain floor projections. Separate world_x_m/world_y_m are conditional gravity-fit estimates, not triangulated measurements.",
        "No ground-truth accuracy score is available until frames are manually labelled.",
        "Jump height unavailable: body motion and perspective cannot reliably separate jumps here.",
    ]
    fitted_count = int(balls.position_source.eq("gravity_model_estimate").sum())
    warnings.append(
        f"Gravity reconstruction accepted {fitted_count} ball frames; all other airborne depths remain unknown. Image-noise intervals exclude calibration error and air resistance."
    )
    if balls.empty:
        warnings.append(
            "No ball trajectory confirmed. Movement output is available; add reviewed ball labels to measure detector quality."
        )
    if not pose_source:
        warnings.append(
            "Pose unavailable; contact candidates use approximate upper-body proximity."
        )
    for row in table.itertuples():
        if "," in row.raw_track_ids_seen:
            warnings.append(
                f"{row.roster_id}: raw IDs were reassociated. Review identity continuity before using that player's metrics."
            )
        if row.coverage_pct < 80:
            warnings.append(
                f"{row.roster_id}: only {row.coverage_pct}% coverage. Unobserved intervals are excluded; visible assignments still require review."
            )
    (output / "analysis_manifest.json").write_text(
        json.dumps(
            dict(
                calibration=calibration,
                settings=settings,
                roster=roster,
                identity_anchors=identity_anchors or [],
                pixel_to_court=h.tolist(),
                court_to_pixel=inverse.tolist(),
                warnings=warnings,
                analysed_start_frame=roster["frame_number"],
                analysed_end_frame=end,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    return dict(
        players=json_records(table),
        tracking=json_records(team),
        ball=json_records(balls),
        contacts=json_records(contacts),
        warnings=warnings,
        models=dict(
            players=Path(player_source).name,
            ball=Path(ball_source).name,
            pose=Path(pose_source).name if pose_source else None,
        ),
        analysed_start_frame=roster["frame_number"],
        analysed_end_frame=end,
    )
