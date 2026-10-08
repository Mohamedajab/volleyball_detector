"""Conditional monocular reconstruction under a gravity-only flight model.

This is not triangulation. Short, ill-conditioned or inconsistent flights
abstain; fit uncertainty covers image noise, not wrong camera calibration.
"""

import numpy as np
from scipy.optimize import least_squares


def fit_ballistic_flight(projection, timestamps, pixels):
    p = np.asarray(projection, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    uv = np.asarray(pixels, dtype=float)
    if p.shape != (3, 4) or len(t) < 12 or uv.shape != (len(t), 2):
        return None
    t = t - t[0]
    if (
        not np.isfinite(p).all()
        or not np.isfinite(uv).all()
        or not np.isfinite(t).all()
    ):
        return None
    if not 0.35 <= t[-1] <= 3 or np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > 0.16:
        return None
    a, b = [], []
    for time, pixel in zip(t, uv):
        for axis in range(2):
            q = p[axis] - pixel[axis] * p[2]
            a.append(np.r_[q[:3], q[:3] * time])
            b.append(-q[3] + 4.905 * time**2 * q[2])
    a, b = np.asarray(a), np.asarray(b)
    scales = np.linalg.norm(a, axis=1)
    if np.any(scales < 1e-9):
        return None
    a, b = a / scales[:, None], b / scales
    initial, _, rank, singular = np.linalg.lstsq(a, b, rcond=None)
    if rank != 6 or singular[0] / singular[-1] > 1e5:
        return None
    lower = np.array([-4, -5, 0, -35, -35, -25])
    upper = np.array([13, 23, 8, 35, 35, 25])
    if np.any(initial <= lower) or np.any(initial >= upper):
        return None

    def positions(parameters):
        xyz = parameters[:3] + t[:, None] * parameters[3:]
        xyz[:, 2] -= 4.905 * t**2
        return xyz

    def residual(parameters):
        xyz = positions(parameters)
        image = np.c_[xyz, np.ones(len(xyz))] @ p.T
        depth = image[:, 2:3]
        depth = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        return (image[:, :2] / depth - uv).ravel()

    result = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=3,
        max_nfev=200,
    )
    if not result.success:
        return None
    xyz = positions(result.x)
    error = np.linalg.norm(residual(result.x).reshape(-1, 2), axis=1)
    if np.median(error) > 4 or np.percentile(error, 90) > 8:
        return None
    if np.any(xyz[:, 2] < 0.05) or np.any(xyz[:, 2] > 8):
        return None
    if (
        np.any(xyz[:, 0] < -3)
        or np.any(xyz[:, 0] > 12)
        or np.any(xyz[:, 1] < -4)
        or np.any(xyz[:, 1] > 22)
    ):
        return None
    information = result.jac.T @ result.jac
    if np.linalg.matrix_rank(information) < 6:
        return None
    covariance = np.linalg.inv(information) * max(9, float(np.mean(error**2)))
    jacobian_height = np.zeros((len(t), 6))
    jacobian_height[:, 2], jacobian_height[:, 5] = 1, t
    std = np.sqrt(
        np.maximum(
            0, np.einsum("ij,jk,ik->i", jacobian_height, covariance, jacobian_height)
        )
    )
    if np.max(std) > 0.3:
        return None
    return dict(xyz=xyz, height_std_m=std, error_px=error, parameters=result.x)


def reconstruct_ball_flights(balls, projection, contacts):
    from .volleyball_metrics import _contact_velocities

    out = balls.copy()
    for name in (
        "world_x_m",
        "world_y_m",
        "ball_height_m",
        "height_noise_std_m",
        "flight_fit_error_px",
    ):
        out[name] = np.nan
    out["position_source"] = "floor_projection"
    if projection is None or len(out) < 12:
        return out
    out = out.sort_values("frame_number").reset_index(drop=True)
    edges = {0, len(out)}
    for i in range(1, len(out) - 1):
        if out.timestamp_seconds.iloc[i] - out.timestamp_seconds.iloc[i - 1] > 0.16:
            edges.add(i)
    changes = []
    for i in range(5, len(out) - 5):
        if out.timestamp_seconds.iloc[i + 1] - out.timestamp_seconds.iloc[i - 1] > 0.16:
            continue
        incoming, outgoing = _contact_velocities(out, i)
        impulse = float(np.linalg.norm(incoming - outgoing))
        if impulse > 300:
            changes.append((impulse, i))
    chosen = []
    for _, i in sorted(changes, reverse=True):
        if not any(
            abs(out.timestamp_seconds.iloc[i] - out.timestamp_seconds.iloc[j]) < 0.25
            for j in chosen
        ):
            chosen.append(i)
    edges.update(chosen)
    if not contacts.empty:
        for timestamp in contacts.timestamp_seconds:
            edges.add(int((out.timestamp_seconds - timestamp).abs().argmin()))
    edges = sorted(edges)
    for begin, end in zip(edges, edges[1:]):
        segment = out.iloc[begin:end]
        fitted = fit_ballistic_flight(
            projection,
            segment.timestamp_seconds,
            segment[["ball_center_x", "ball_center_y"]],
        )
        if fitted is None:
            continue
        for column, values in zip(
            ("world_x_m", "world_y_m", "ball_height_m"), fitted["xyz"].T
        ):
            out.loc[segment.index, column] = values
        out.loc[segment.index, "height_noise_std_m"] = fitted["height_std_m"]
        out.loc[segment.index, "flight_fit_error_px"] = fitted["error_px"]
        out.loc[segment.index, "position_source"] = "gravity_model_estimate"
    return out
