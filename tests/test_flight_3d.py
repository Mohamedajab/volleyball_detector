import numpy as np
from src.camera_3d import project_point
from src.flight_3d import fit_ballistic_flight


def trajectory():
    p = np.array([[500, 30, 20, 2000], [0, 150, -500, 3000], [0, 0.04, 0.08, 4]])
    t = np.arange(45) / 30
    xyz = np.array([3, 5, 3]) + t[:, None] * [2, 5, 8]
    xyz[:, 2] -= 4.905 * t**2
    pixels = np.array([project_point(p, point) for point in xyz])
    return p, t, xyz, pixels


def test_gravity_recovers_metric_height_from_calibrated_sequence():
    p, t, xyz, pixels = trajectory()
    fitted = fit_ballistic_flight(p, t, pixels)
    assert fitted is not None
    assert np.allclose(fitted["xyz"], xyz, atol=1e-5)


def test_short_or_unobservable_sequence_abstains():
    p, t, _, pixels = trajectory()
    assert fit_ballistic_flight(p, t[:5], pixels[:5]) is None
    affine = np.array([[100, 0, 0, 50], [0, 0, -100, 700], [0, 0, 0, 1]])
    assert fit_ballistic_flight(affine, t, pixels) is None


def test_wrong_trajectory_does_not_become_trusted_height():
    p, t, _, pixels = trajectory()
    pixels[::2] += [120, 90]
    assert fit_ballistic_flight(p, t, pixels) is None
