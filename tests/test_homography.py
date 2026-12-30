"""Homography estimation against cameras whose answer is known exactly."""
import numpy as np
import pytest

import pitch
import sentetik
from homografi import dejenere_mi, homografi_hesapla, isareti_duzelt, noktalari_donustur
from keypoint_tahmin import ransac_homografi


def _broadcast_camera(seed=3):
    """A random broadcast-like camera from the synthetic generator with >= 8 visible landmarks."""
    rng = np.random.default_rng(seed)
    while True:
        K, R, C = sentetik.rastgele_kamera(rng)
        X = np.column_stack([pitch.NOKTA_KOORD, np.zeros(pitch.NOKTA_SAYISI)])
        uv, depth = sentetik.izdusur(K, R, C, X)
        vis = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < sentetik.W) & (uv[:, 1] >= 0) & (uv[:, 1] < sentetik.H)
        if vis.sum() >= 8 and dejenere_mi(pitch.NOKTA_KOORD[vis]) is None:
            return K, R, C, uv, vis


def test_ground_homography_equals_full_projection_for_ground_points():
    K, R, C, uv, vis = _broadcast_camera()
    Hz = sentetik.zemin_homografisi(K, R, C)              # pitch (m) -> image (px)
    np.testing.assert_allclose(noktalari_donustur(Hz, pitch.NOKTA_KOORD)[vis], uv[vis], atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_exact_correspondences_recover_the_camera(seed):
    K, R, C, uv, vis = _broadcast_camera(seed)
    sonuc = homografi_hesapla(uv[vis], pitch.NOKTA_KOORD[vis])
    assert sonuc.hata_metre < 1e-3
    # Any ground point, not only the landmarks, must map back to where the camera sees it.
    rng = np.random.default_rng(seed)
    ground = rng.uniform([0, 0], [105, 68], size=(50, 2))
    px = noktalari_donustur(sentetik.zemin_homografisi(K, R, C), ground)
    ok = np.isfinite(px).all(1)
    np.testing.assert_allclose(noktalari_donustur(sonuc.H, px[ok]), ground[ok], atol=1e-3)


def test_ransac_rejects_wrong_landmark_ids():
    K, R, C, uv, vis = _broadcast_camera(1)
    ids = list(np.where(vis)[0])
    rng = np.random.default_rng(0)
    noktalar = [{"id": int(i), "px": uv[i] + rng.normal(0, 1.0, 2)} for i in ids]
    # Two confidently wrong predictions: right place, wrong landmark id.
    noktalar[0]["id"], noktalar[1]["id"] = noktalar[1]["id"], noktalar[0]["id"]
    kal = ransac_homografi(noktalar)
    assert kal is not None
    assert not kal.icerdeki[0] and not kal.icerdeki[1]
    assert kal.hata_metre < 0.5


def test_too_few_or_collinear_points_are_refused():
    assert ransac_homografi([{"id": 0, "px": np.zeros(2)}] * 3) is None
    centre_line = [i for i, (x, _) in enumerate(pitch.NOKTA_KOORD) if abs(x - 52.5) < 1e-6]
    assert len(centre_line) >= 4
    assert dejenere_mi(pitch.NOKTA_KOORD[centre_line]) is not None
    with pytest.raises(ValueError):
        homografi_hesapla(np.random.rand(len(centre_line), 2) * 100, pitch.NOKTA_KOORD[centre_line])


def test_sign_fix_keeps_pitch_points_in_front_of_the_camera():
    K, R, C, uv, vis = _broadcast_camera(2)
    H = homografi_hesapla(uv[vis], pitch.NOKTA_KOORD[vis]).H
    # -H is the same projective map, but its w is negative on the pitch -> all points would be NaN.
    assert np.isnan(noktalari_donustur(-H, uv[vis])).all()
    fixed = isareti_duzelt(-H, uv[vis])
    np.testing.assert_allclose(noktalari_donustur(fixed, uv[vis]), pitch.NOKTA_KOORD[vis], atol=1e-3)
