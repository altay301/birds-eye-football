"""Virtual broadcast camera (src/sanal_kamera.py): the homography it reports must match the image it renders."""
import numpy as np
import pytest

import sanal_kamera as sk
from sanal_kamera_olc import kare_hatasi

P = np.r_[1578, 1124, 2015, 955, -0.644, 0.019, -0.013, 51.3, 80.9, -10.9, np.zeros(8)]


@pytest.mark.parametrize("x", [15.0, 52.5, 90.0])
def test_map_and_homography_agree(x):
    """Pitch point -> virtual pixel -> panorama pixel equals pitch point -> panorama pixel."""
    R, K = sk.sanal(P, x, 30.0, 1500.0)
    pitch_points = np.array([[x, 20.0], [x + 4, 30.0], [x - 4, 35.0]])
    q = np.c_[pitch_points, np.ones(3)] @ np.linalg.inv(sk.homografi(P, R, K)).T
    uv = np.round(q[:, :2] / q[:, 2:]).astype(int)
    H = sk.homografi(P, R, K)
    back = np.c_[uv, np.ones(3)] @ H.T                        # the rounded pixel's own pitch position
    mx, my = sk.harita(P, R, K)
    expected = sk.panoramaya(P, back[:, :2] / back[:, 2:])
    got = np.c_[mx[uv[:, 1], uv[:, 0]], my[uv[:, 1], uv[:, 0]]]
    assert np.abs(got - expected).max() < 0.1


def test_error_is_zero_for_the_true_homography_and_grows_with_a_shift():
    R, K = sk.sanal(P, 52.5, 30.0, 1500.0)
    H = sk.homografi(P, R, K)
    from homografi import isareti_duzelt
    H = isareti_duzelt(H, [[640, 700]])
    shift = np.array([[1, 0, 2.0], [0, 1, 0], [0, 0, 1]])
    assert kare_hatasi(H, H)[0] == pytest.approx(0, abs=1e-6)
    assert kare_hatasi(H, shift @ H)[0] == pytest.approx(2.0, abs=1e-6)
    assert np.isnan(kare_hatasi(H, None)[0])
