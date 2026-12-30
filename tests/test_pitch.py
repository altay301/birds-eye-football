"""Pitch template: landmark geometry, horizontal-flip mapping and map rendering."""
import numpy as np
import pytest

import pitch


def test_template_has_35_unique_landmarks_inside_the_pitch():
    assert pitch.NOKTA_SAYISI == 35
    assert pitch.NOKTA_KOORD.shape == (35, 2)
    assert len({tuple(p) for p in pitch.NOKTA_KOORD.round(3)}) == 35
    x, y = pitch.NOKTA_KOORD.T
    assert x.min() >= 0 and x.max() <= pitch.SAHA_UZUNLUK
    assert y.min() >= 0 and y.max() <= pitch.SAHA_GENISLIK


def test_landmark_ids_are_consecutive():
    assert [k.id for k in pitch.ANAHTAR_NOKTALAR] == list(range(pitch.NOKTA_SAYISI))


def test_flip_index_is_an_involution_and_mirrors_x():
    flip = np.array(pitch.FLIP_IDX)
    assert sorted(flip) == list(range(pitch.NOKTA_SAYISI))       # a permutation
    np.testing.assert_array_equal(flip[flip], np.arange(pitch.NOKTA_SAYISI))   # flipping twice = identity
    p, q = pitch.NOKTA_KOORD, pitch.NOKTA_KOORD[flip]
    np.testing.assert_allclose(q[:, 0], pitch.SAHA_UZUNLUK - p[:, 0], atol=0.01)
    np.testing.assert_allclose(q[:, 1], p[:, 1], atol=0.01)


def test_penalty_arc_meets_the_box_edge_on_the_circle():
    # The arc/box intersection is derived with Pythagoras; check it lies on the 9.15 m circle.
    dx = pitch.CEZA_DERINLIK - pitch.PENALTI_MESAFE
    assert np.hypot(dx, pitch._YAY_DY) == pytest.approx(pitch.ORTA_YUVARLAK_R)


def test_metre_to_pixel_maps_corners_to_the_drawn_pitch():
    ayar = pitch.HaritaAyar()
    img = pitch.saha_ciz(ayar)
    assert pitch.metre_to_piksel(0, 0, ayar) == (ayar.kenar, ayar.kenar)
    x, y = pitch.metre_to_piksel(pitch.SAHA_UZUNLUK, pitch.SAHA_GENISLIK, ayar)
    assert img.shape[1] == x + ayar.kenar and img.shape[0] == y + ayar.kenar
    assert img.dtype == np.uint8 and img.shape[2] == 3


def test_referees_are_hidden_on_the_map():
    img = pitch.saha_ciz()
    out = pitch.oyunculari_ciz(img.copy(), [{"x": 52.5, "y": 34.0, "sinif": "hakem"}])
    np.testing.assert_array_equal(out, img)
    out = pitch.oyunculari_ciz(img.copy(), [{"x": 52.5, "y": 34.0, "sinif": "takim_A"}])
    assert (out != img).any()
