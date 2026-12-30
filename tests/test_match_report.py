"""
Match report (src/analiz.py): each test covers a way in which broadcast footage misleads a naive summary.
"""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

import analiz
import sentetik
from test_pipeline import H, W, look_at

RED, BLUE = (40, 40, 200), (200, 60, 30)        # BGR


def test_kits_are_matched_across_shots_even_if_names_swap():
    shots = {0: {"A": RED, "B": BLUE, "n": 100}, 1: {"A": BLUE, "B": RED, "n": 50}, 2: {"A": (50, 45, 180), "B": BLUE, "n": 30}}
    m = analiz.formalari_esle(shots)
    assert m[0]["takim_A"] == m[1]["takim_B"] == m[2]["takim_A"]
    assert m[0]["takim_A"] != m[1]["takim_A"]


def test_ambiguous_kit_colours_are_left_out():
    grey = (120, 120, 120)
    m = analiz.formalari_esle({0: {"A": RED, "B": BLUE, "n": 100}, 1: {"A": grey, "B": grey, "n": 40}})
    assert 0 in m and 1 not in m


def test_direction_changes_at_most_once_and_ignores_a_counter_attack():
    # Team 0 defends left in shots 0-3 (shot 2 is a misleading counter-attack), right in 4-6.
    d = {0: (-9, 50), 1: (-7, 50), 2: (4, 20), 3: (-8, 50), 4: (9, 50), 5: (6, 50), 6: (8, 50)}
    direction, agreement = analiz.yonleri_bul(d)
    assert [direction[i] for i in range(7)] == [1, 1, 1, 1, -1, -1, -1]
    assert agreement == pytest.approx(300 / 320)


def test_heat_map_measures_players_not_the_camera():
    # Same true density everywhere, but the left cell is watched ten times longer.
    seen = np.array([[1000.0, 100.0, 5.0]])
    heat = analiz.isi_haritasi(seen * 0.5, seen, dt=0.1)
    assert heat[0, 0] == heat[0, 1] == 0.5
    assert np.isnan(heat[0, 2])                      # seen for 0.5 s only


def test_block_needs_enough_players():
    p = np.array([[10, 5], [20, 15], [30, 25], [40, 35], [50, 45], [30, 55], [20, 60]], float)
    b = analiz.blok(p)
    assert b["en"] == 55 and b["boy"] == 40
    assert analiz.blok(p[:-1]) is None


def camera(target_x):
    K, R, C = look_at([52.5, 105, 25], np.array([target_x, 34, 0]), 900)
    Hz = sentetik.zemin_homografisi(K, R, C)
    return SimpleNamespace(H=np.linalg.inv(Hz), H_ters=Hz)


def record(seconds=12, fps=12):
    """Two shots, one per half: the teams change ends and the pipeline swaps the names A and B."""
    red = np.array([[20, 10], [20, 25], [20, 45], [20, 60], [40, 20], [40, 34], [40, 50], [55, 34]], float)
    blue = np.array([[85, 10], [85, 25], [85, 45], [85, 60], [70, 20], [70, 34], [70, 50], [60, 34]], float)
    out = []
    for shot in (0, 1):
        a, b = (red, blue) if shot == 0 else ([105, 68] - blue, [105, 68] - red)
        ca, cb = (RED, BLUE) if shot == 0 else (BLUE, RED)
        for i in range(seconds * fps):
            ps = [{"x": x, "y": y, "sinif": s, "renk": c, "id": n, "dolgu": i % 10 == 0}
                  for s, q, c, o in (("takim_A", a, ca, 0), ("takim_B", b, cb, 20)) for n, (x, y) in enumerate(q, o)]
            ps.append({"x": 50, "y": 30, "sinif": "hakem", "renk": None, "id": 99, "dolgu": False})
            out.append({"t": shot * seconds + i / fps, "cekim": shot, "kal": camera(52.5), "boyut": (H, W), "oyuncular": ps})
    return out


def test_report_end_to_end(tmp_path):
    s = analiz.raporu_yaz(record(), tmp_path, "Test <match>")
    red, blue = s["teams"] if s["teams"][0]["kit_bgr"][2] > 150 else s["teams"][::-1]
    # Both teams attack left to right after normalisation, so both sit in their own half in both shots.
    assert red["height_m"] == pytest.approx(31.9, abs=0.1) and blue["height_m"] == pytest.approx(105 - 76.25, abs=0.1)
    assert red["width_m"] == 50 and red["length_m"] == 35
    assert red["thirds"][2] == 0 and s["direction_agreement"] == 1
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Test &lt;match&gt;" in page and "nan" not in page.lower()
    json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    rows = list(csv.DictReader(open(tmp_path / "positions.csv", encoding="utf-8")))
    assert len(rows) == 16 * 288                     # the referee is not exported
    assert {r["team"] for r in rows if float(r["x_m"]) == 20 and r["shot"] == "1"} == {
        r["team"] for r in rows if float(r["x_m"]) == 85 and r["shot"] == "2"}


def test_highlights_are_flagged_as_such():
    s = analiz.analiz_et(record())
    assert "highlights" not in analiz.rapor_html(s, "t")             # both teams have players in the middle third
    for t in s["teams"]:
        t["thirds"] = [0.5, 0.1, 0.4]
    assert "highlights" in analiz.rapor_html(s, "t")


def test_no_play_gives_a_message_not_a_crash(tmp_path):
    empty = [{"t": i / 12, "cekim": 0, "kal": None, "boyut": (H, W), "oyuncular": []} for i in range(24)]
    assert "hata" in analiz.raporu_yaz(empty, tmp_path / "x", "t") and not (tmp_path / "x").exists()
    assert "hata" in analiz.analiz_et([])
