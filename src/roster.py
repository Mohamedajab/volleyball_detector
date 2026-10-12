"""Six persistent people, independent of changing volleyball court zones."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROSTER_ORDER = [f"P{i}" for i in range(1, 7)]


def assign_near_side_roster_slots(
    df: pd.DataFrame, seed_ids=None, seed_frame: int = 0, identity_anchors=None
) -> pd.DataFrame:
    """Lock the roster once, with gated global assignment for short gaps.

    Raw tracker IDs provide continuity. Ambiguous or long gaps stay unassigned;
    no replacement people are automatically added to the locked roster.
    """
    out = df.copy().reset_index(drop=True)
    if "raw_track_id" not in out:
        out["raw_track_id"] = out.get("track_id", pd.Series(dtype=int))
    out["team_player"] = False
    out["team_side"] = "other"
    out["roster_id"] = ""
    out["roster_zone"] = ""
    out["identity_method"] = ""
    if out.empty:
        return out
    valid = out[np.isfinite(out.court_x_m) & np.isfinite(out.court_y_m)]
    # A selected player can leave the painted lines or jump at the net. Use a
    # wider continuity envelope; new identities still require the near half.
    valid = valid[
        valid.court_x_m.between(-2.0, 11.0) & valid.court_y_m.between(-3.0, 18.0)
    ]
    valid = valid[valid.frame_number >= seed_frame]
    if valid.empty:
        return out
    groups = list(valid.groupby("frame_number", sort=True))
    if seed_ids is None:
        initial = next((g for _, g in groups if len(g) >= 6), groups[0][1])
        initial = initial.sort_values("detection_confidence", ascending=False).head(6)
        seed_ids = (
            initial.sort_values(["court_x_m", "court_y_m"])
            .raw_track_id.astype(int)
            .tolist()
        )
    seed_ids = list(dict.fromkeys(map(int, seed_ids)))
    if not 1 <= len(seed_ids) <= 6:
        raise ValueError("Select between one and six near-side players.")
    states = {}
    owners = {raw: slot for slot, raw in enumerate(seed_ids)}
    anchors = {}
    for anchor in identity_anchors or []:
        number, raw = int(anchor["frame_number"]), int(anchor["raw_track_id"])
        slot = ROSTER_ORDER.index(anchor["player_id"])
        if slot >= len(seed_ids) or number < seed_frame:
            raise ValueError(
                "Identity correction is outside the locked roster or interval."
            )
        frame_anchors = anchors.setdefault(number, {})
        if raw in frame_anchors.values() or slot in frame_anchors:
            raise ValueError(
                "Identity corrections must be unique per player and detection."
            )
        if not ((valid.frame_number == number) & (valid.raw_track_id == raw)).any():
            raise ValueError(
                "An identity correction has no matching observed detection."
            )
        frame_anchors[slot] = raw
    for frame_number, group in groups:
        forced = anchors.get(frame_number, {})
        for slot, raw in forced.items():
            owners = {key: owner for key, owner in owners.items() if owner != slot}
            owners[raw] = slot
            seed_ids[slot] = raw
        rows = list(group.itertuples())
        costs = np.full((len(seed_ids), len(rows) + len(seed_ids)), 100.0)
        for slot, seed in enumerate(seed_ids):
            state = states.get(slot)
            for j, row in enumerate(rows):
                point = np.array([row.court_x_m, row.court_y_m], dtype=float)
                raw = int(row.raw_track_id)
                if slot in forced:
                    if raw == forced[slot]:
                        costs[slot, j] = -100.0
                    continue
                if raw in owners and owners[raw] != slot:
                    continue
                if state is None:
                    if raw == seed and row.court_y_m <= 9.0:
                        costs[slot, j] = 0.0
                    continue
                dt = float(row.timestamp_seconds) - state["time"]
                if dt <= 0:
                    continue
                same = raw == state["raw"]
                image_cost = _image_association_cost(state, row, dt)
                if image_cost is not None and not np.isfinite(image_cost):
                    continue
                jumping_continuity = (
                    image_cost is not None and dt <= 0.2 and image_cost < 0.6
                )
                if same and row.court_y_m > 10.5 and not jumping_continuity:
                    continue
                if (
                    not same
                    and (not 0 <= row.court_y_m <= 9.0 or not 0 <= row.court_x_m <= 9.0)
                    and not jumping_continuity
                ):
                    continue
                image_distance = None
                if state.get("image") is not None and hasattr(row, "bbox_center_x"):
                    image = np.array([row.bbox_center_x, row.bbox_center_y])
                    image_distance = float(np.linalg.norm(image - state["image"]))
                image_continuity = (
                    same
                    and dt <= 0.25
                    and image_distance is not None
                    and image_distance < max(30, (row.bbox_y2 - row.bbox_y1) * 0.6)
                )
                if (
                    image_cost is None
                    and not image_continuity
                    and np.linalg.norm(point - state["point"]) > 0.6 + 9.0 * dt
                ):
                    continue
                appearance_distance = 0.0
                histogram = getattr(row, "appearance_hist", None)
                if histogram is not None and state.get("appearance") is not None:
                    target = np.asarray(state["appearance"], dtype=float)
                    observed = np.asarray(histogram, dtype=float)
                    if observed.shape == target.shape:
                        affinity = float(
                            np.sqrt(np.maximum(0, target * observed)).sum()
                        )
                        appearance_distance = float(np.sqrt(max(0, 1 - affinity)))
                        anchor = state.get("anchor_appearance")
                        if isinstance(anchor, (list, np.ndarray)):
                            anchor_affinity = np.sqrt(
                                np.maximum(0, np.asarray(anchor) * observed)
                            ).sum()
                            anchor_distance = float(
                                np.sqrt(max(0, 1 - anchor_affinity))
                            )
                            if anchor_distance > 0.65:
                                continue
                            appearance_distance = max(
                                appearance_distance, anchor_distance * 0.7
                            )
                        if appearance_distance > (
                            0.65 if image_cost is not None else 0.8 if same else 0.45
                        ):
                            continue
                if not same and dt > 0.75:
                    continue
                if dt > 2.0:
                    # Only an original ID with matching appearance can reopen a
                    # long gap. Unknown fragments cannot replace roster people.
                    if (
                        not same
                        or raw != seed
                        or histogram is None
                        or appearance_distance > 0.45
                    ):
                        continue
                    costs[slot, j] = 0.5 + appearance_distance
                    continue
                prediction = state["point"] + state["velocity"] * min(dt, 0.3)
                if image_cost is not None:
                    # Raw IDs can switch to opponents during overlap. Motion
                    # and uniform appearance must outrank the continuity bonus.
                    costs[slot, j] = (
                        2 * image_cost + 2 * appearance_distance + (0 if same else 0.12)
                    )
                    continue
                costs[slot, j] = (
                    (
                        min(2, np.linalg.norm(point - prediction)) * 0.3
                        if image_continuity
                        else np.linalg.norm(point - prediction)
                    )
                    + (0.0 if same else 1.5)
                    + appearance_distance
                )
            costs[slot, len(rows) + slot] = 4.0
        slots, columns = linear_sum_assignment(costs)
        for slot, j in zip(slots, columns):
            if j >= len(rows) or costs[slot, j] >= 4.0:
                continue
            row = rows[j]
            point = np.array([row.court_x_m, row.court_y_m], dtype=float)
            previous = None if slot in forced else states.get(slot)
            velocity = np.zeros(2)
            image = (
                np.array([row.bbox_center_x, row.bbox_center_y])
                if hasattr(row, "bbox_center_x")
                else None
            )
            image_velocity = np.zeros(2)
            if previous is not None:
                dt = float(row.timestamp_seconds) - previous["time"]
                velocity = (
                    0.5 * previous["velocity"] + 0.5 * (point - previous["point"]) / dt
                )
                if image is not None and previous.get("image") is not None:
                    image_velocity = (
                        0.5 * previous["image_velocity"]
                        + 0.5 * (image - previous["image"]) / dt
                    )
                    speed = np.linalg.norm(image_velocity)
                    if speed > 2000:
                        image_velocity *= 2000 / speed
            states[slot] = dict(
                point=point,
                velocity=velocity,
                raw=int(row.raw_track_id),
                time=float(row.timestamp_seconds),
                image=image,
                image_velocity=image_velocity,
                image_height=float(row.bbox_y2 - row.bbox_y1)
                if hasattr(row, "bbox_y2")
                else None,
                appearance=_updated_appearance(previous, row),
                anchor_appearance=previous.get("anchor_appearance")
                if previous
                else getattr(row, "appearance_hist", None),
                manually_seeded=slot in forced
                or bool(previous and previous.get("manually_seeded")),
            )
            out.at[row.Index, "team_player"] = True
            out.at[row.Index, "team_side"] = "near_side_backview"
            out.at[row.Index, "roster_id"] = ROSTER_ORDER[slot]
            out.at[row.Index, "identity_method"] = (
                "manual_anchor"
                if slot in forced
                else "manual_seeded_association"
                if states[slot]["manually_seeded"]
                else "raw_id"
                if int(row.raw_track_id) == seed_ids[slot]
                else "short_gap_reassociation_review_required"
            )
    return _recover_anchored_tracklets(out, seed_frame)


def _image_association_cost(state, row, dt):
    if state.get("image") is None or not hasattr(row, "bbox_center_x"):
        return None
    point = np.array([row.bbox_center_x, row.bbox_center_y])
    # Occlusion often changes a box's centre abruptly. Limit extrapolation so
    # a single partial box cannot send the identity prediction off-screen.
    prediction = state["image"] + state["image_velocity"] * min(dt, 0.1)
    height = max(40, state["image_height"], row.bbox_y2 - row.bbox_y1)
    residual = float(np.linalg.norm(point - prediction))
    gate = height * 0.35 + 600 * min(dt, 0.75)
    if not np.isfinite(residual) or residual > gate:
        return float("inf")
    return residual / max(40, height * 0.5)


def _updated_appearance(previous, row):
    observed = getattr(row, "appearance_hist", None)
    old = previous.get("appearance") if previous else None
    if not isinstance(observed, (list, np.ndarray)):
        return old
    if old is None:
        return observed
    if int(row.raw_track_id) != previous["raw"]:
        return old
    updated = 0.9 * np.asarray(old) + 0.1 * np.asarray(observed)
    return (updated / max(1e-9, updated.sum())).tolist()


def _recover_anchored_tracklets(out, seed_frame):
    """Use later identity evidence to fill observed (not interpolated) tracklets.

    A raw tracklet must have three agreeing anchors. Conflicting identities,
    appearance changes, duplicate roster slots, and implausible motion abstain.
    """
    for _, raw in out[out.frame_number >= seed_frame].groupby("raw_track_id"):
        raw = raw.sort_values("frame_number")
        splits = raw.timestamp_seconds.diff().gt(0.5).cumsum()
        for _, tracklet in raw.groupby(splits):
            anchors = tracklet[tracklet.team_player]
            identities = anchors.roster_id.unique()
            if len(anchors) < 3 or len(identities) != 1:
                continue
            identity = identities[0]
            for row in tracklet[~tracklet.team_player].itertuples():
                if not (-2 <= row.court_x_m <= 11 and -3 <= row.court_y_m <= 10.5):
                    continue
                if (
                    (out.frame_number == row.frame_number) & (out.roster_id == identity)
                ).any():
                    continue
                anchor = anchors.iloc[
                    (anchors.timestamp_seconds - row.timestamp_seconds).abs().argmin()
                ]
                dt = abs(float(anchor.timestamp_seconds - row.timestamp_seconds))
                if (
                    dt > 2
                    or np.hypot(
                        row.court_x_m - anchor.court_x_m,
                        row.court_y_m - anchor.court_y_m,
                    )
                    > 0.6 + 9 * dt
                ):
                    continue
                target = anchor.get("appearance_hist")
                histogram = getattr(row, "appearance_hist", None)
                if isinstance(target, (list, np.ndarray)) and isinstance(
                    histogram, (list, np.ndarray)
                ):
                    affinity = np.sqrt(
                        np.maximum(0, np.asarray(target) * np.asarray(histogram))
                    ).sum()
                    if np.sqrt(max(0, 1 - affinity)) > 0.55:
                        continue
                for key, value in dict(
                    team_player=True,
                    team_side="near_side_backview",
                    roster_id=identity,
                    identity_method="offline_tracklet_review_required",
                ).items():
                    out.at[row.Index, key] = value
    return out


def roster_ids_from_dataframe(df):
    return [
        value
        for value in ROSTER_ORDER
        if "roster_id" in df and value in set(df.roster_id)
    ]


def team_records(df, seed_ids=None, seed_frame=0, identity_anchors=None):
    result = assign_near_side_roster_slots(df, seed_ids, seed_frame, identity_anchors)
    result = result[result.team_player].copy()
    result["track_id"] = result.roster_id.str[1:].astype(int)
    return result
