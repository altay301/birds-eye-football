"""Temporal filters of the video pipeline: homography filter, player smoothing, frame-rate scaling."""
import numpy as np
import pytest

import pitch
import sentetik
from homografi import HomografiSonuc, homografi_hesapla
from oyuncu import Tespit, kesik_ayaklari_tahmin_et
from takip import HomografiFiltresi, OyuncuTakipci, TakimAtayici, ema_olcekle

SHAPE = (720, 1280, 3)


# --------------------------------------------------------------------------- frame-rate scaling
@pytest.mark.parametrize("a", [0.05, 0.4, 0.5])
@pytest.mark.parametrize("k", [0.5, 2.0, 25 / 12])
def test_ema_scaling_forgets_at_the_same_rate_per_second(a, k):
    # After one second (12 frames at k=1, 12k frames at k) the old value must keep the same weight.
    assert (1 - ema_olcekle(a, k)) ** (12 * k) == pytest.approx((1 - a) ** 12)


def test_ema_scaling_is_identity_at_12_fps():
    assert ema_olcekle(0.37, 1.0) == pytest.approx(0.37)


def test_frame_counts_scale_with_frame_rate():
    f12, f25 = HomografiFiltresi(k=1.0), HomografiFiltresi(k=25 / 12)
    assert (f12.sabir, f12.tolerans) == (3, 6)
    assert (f25.sabir, f25.tolerans) == (6, 12)


# --------------------------------------------------------------------------- homography filter
def _camera_H(dx=0.0):
    """Homography (image -> pitch) of a fixed broadcast camera, optionally panned by dx metres."""
    rng = np.random.default_rng(7)
    while True:
        K, R, C = sentetik.rastgele_kamera(rng)
        if 30 < C[0] < 75:
            break
    C = C + np.array([dx, 0, 0])
    Hz = sentetik.zemin_homografisi(K, R, C)
    H = np.linalg.inv(Hz)
    return HomografiSonuc(H / H[2, 2], Hz, 0.1, 1.0, np.zeros(1))


def _centre(f):
    from homografi import noktalari_donustur
    return np.nanmedian(noktalari_donustur(f.kal.H, f.izgara), axis=0)


def test_filter_waits_for_two_consistent_homographies_before_drawing():
    f = HomografiFiltresi()
    assert f.guncelle(_camera_H(), SHAPE) is None
    assert f.guncelle(_camera_H(), SHAPE) is not None
    assert f.yeniden_kuruldu


def test_single_frame_jump_is_rejected_but_a_real_pan_is_accepted():
    f = HomografiFiltresi()
    for _ in range(3):
        f.guncelle(_camera_H(), SHAPE)
    before = _centre(f)
    f.guncelle(_camera_H(dx=20), SHAPE)                 # one wrong frame
    np.testing.assert_allclose(_centre(f), before, atol=1e-6)
    assert f.reddedilen == 1
    f.guncelle(_camera_H(), SHAPE)                      # back to normal: nothing changed
    np.testing.assert_allclose(_centre(f), before, atol=0.5)
    for _ in range(f.sabir):                            # the camera really moved: accepted after 'sabir' frames
        f.guncelle(_camera_H(dx=20), SHAPE)
    assert np.linalg.norm(_centre(f) - before) > 10


def test_filter_holds_the_last_homography_briefly_then_gives_up():
    f = HomografiFiltresi()
    for _ in range(3):
        f.guncelle(_camera_H(), SHAPE)
    for _ in range(f.tolerans):
        assert f.guncelle(None, SHAPE) is not None
    assert f.guncelle(None, SHAPE) is None


# --------------------------------------------------------------------------- player smoothing
def _det(tid, x, y, sinif="takim_A"):
    t = Tespit((0, 0, 10, 30), 0.9, sinif)
    t.saha, t.ek["id"] = (x, y), tid
    return t


def test_standing_player_noise_is_smoothed():
    rng = np.random.default_rng(0)
    tr = OyuncuTakipci()
    noisy, smooth = [], []
    for _ in range(60):
        x, y = 50 + rng.normal(0, 0.3), 30 + rng.normal(0, 0.3)
        noisy.append((x, y))
        smooth.append([(o["x"], o["y"]) for o in tr.guncelle([_det(1, x, y)])][0])
    # Speed-adaptive: 0.3 m jitter per axis already counts as some motion, so the reduction is moderate.
    assert np.std(np.array(smooth)[10:], axis=0).mean() < 0.85 * np.std(np.array(noisy)[10:], axis=0).mean()
    fixed = OyuncuTakipci(hiz_m=None)                   # constant beta: stronger smoothing, more lag
    fs = [[(o["x"], o["y"]) for o in fixed.guncelle([_det(1, x, y)])][0] for x, y in noisy]
    assert np.std(np.array(fs)[10:], axis=0).mean() < np.std(np.array(smooth)[10:], axis=0).mean()


def test_running_player_does_not_lag():
    tr = OyuncuTakipci()
    for i in range(24):                                 # 7 m/s at 12 fps
        o = tr.guncelle([_det(1, 20 + 7 / 12 * i, 30)])[0]
    assert abs(o["x"] - (20 + 7 / 12 * 23)) < 0.5


def test_one_frame_outlier_is_ignored_and_lost_tracks_expire():
    tr = OyuncuTakipci()
    for _ in range(5):
        tr.guncelle([_det(1, 50, 30)])
    o = tr.guncelle([_det(1, 80, 30)])[0]               # 30 m jump in 1/12 s: impossible
    assert o["x"] == pytest.approx(50)
    for _ in range(tr.bekle + 1):
        out = tr.guncelle([])
    assert out == []


# --------------------------------------------------------------------------- roles and feet
def test_referee_role_survives_occasional_player_votes():
    ta = TakimAtayici()
    t = None
    for i in range(30):
        t = Tespit((100, 100, 120, 160), 0.9, "hakem" if i % 3 else "oyuncu")
        t.ek["id"], t.saha = 5, (50.0, 30.0)
        ta.ata([t])
    assert t.sinif == "hakem"


def test_feet_of_players_cut_by_the_image_border_are_extrapolated():
    full = [Tespit((x, 450, x + 20, 510), 0.9, "oyuncu") for x in (100, 200, 300)]   # 60 px tall
    cut = Tespit((400, 500, 420, 540), 0.9, "oyuncu")    # bottom edge = image border, legs missing
    assert kesik_ayaklari_tahmin_et(full + [cut], goruntu_yuksekligi=540) == 1
    assert cut.ayak[1] == pytest.approx(500 + 60)        # extrapolated below the border
    assert full[0].ayak[1] == 510                        # complete boxes keep their bottom edge
    tall = Tespit((400, 452, 420, 540), 0.9, "oyuncu")   # visible part already taller than its peers
    kesik_ayaklari_tahmin_et(full + [tall], goruntu_yuksekligi=540)
    assert tall.ayak[1] == pytest.approx(540)
