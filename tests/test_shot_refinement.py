"""Shot-level refinement (src/cekim.py): one colour per player, short drop-outs filled."""
import numpy as np
import pytest

from cekim import CekimKaydi, hiz_sinirla, viterbi
from oyuncu import Tespit

FPS = 12.0


def jersey(team, rng):
    v = np.zeros(40, np.float32)
    v[:10] = 1.0 if team == "A" else 0.0
    v[10:20] = 0.0 if team == "A" else 1.0
    return v + rng.normal(0, 0.05, 40).astype(np.float32)


def detection(tid, xy, team, rng, visible=1.0, cls="takim_A"):
    t = Tespit((0.0, 0.0, 20.0, 60.0), 0.9, cls, (200, 40, 40) if team == "A" else (40, 40, 200), tuple(xy))
    t.ek.update(id=tid, forma=jersey(team, rng), forma_gorunen=visible)
    return t


def players(n):
    """Six players per team, far apart, walking at 1 m/s. Returns {name: (team, position)}."""
    return {f"{team}{i}": (team, np.array([12.0 + 12 * i + n / FPS, 15.0 if team == "A" else 50.0]))
            for team in "AB" for i in range(6)}


def run(frames, **kw):
    """frames: list of detection lists (or None: no homography)."""
    rec = CekimKaydi(FPS, **kw)
    for f in frames:
        rec.ekle(False, None if f is None else object(), False, f or [], [])
    return rec.bitir()


def dot_at(dots, xy):
    d = [np.hypot(o["x"] - xy[0], o["y"] - xy[1]) for o in dots]
    return dots[int(np.argmin(d))] if d and min(d) < 1.0 else None


def test_viterbi_ignores_a_single_wrong_frame_but_follows_a_real_change():
    w = np.ones(20)
    one_wrong = np.ones(20)
    one_wrong[7] = -1
    assert (viterbi(one_wrong, w, 3.0) == 1).all()
    change = np.r_[np.ones(10), -np.ones(10)]
    assert (viterbi(change, w, 3.0) == change).all()


def test_identity_swap_never_changes_a_players_colour():
    """Two opponents cross and the tracker exchanges their ids. Seen from the map, nobody changes colour."""
    rng = np.random.default_rng(0)
    truth, frames = [], []
    for n in range(48):
        pos = players(n)
        pos["A0"] = ("A", np.array([20.0 + 0.4 * n, 33.0]))
        pos["B0"] = ("B", np.array([39.0 - 0.4 * n, 34.0]))
        ids = {name: i for i, name in enumerate(pos)}
        if n >= 24:
            ids["A0"], ids["B0"] = ids["B0"], ids["A0"]
        truth.append(pos)
        frames.append([detection(ids[k], xy, team, rng) for k, (team, xy) in pos.items()])
    out = run(frames)
    colours = {name: {dot_at(out[n], truth[n][name][1])["sinif"] for n in range(48) if abs(n - 24) > 3} for name in truth[0]}
    assert all(len(c) == 1 for c in colours.values())
    assert colours["A0"] == colours["A3"] != colours["B0"] == colours["B3"]


def test_short_dropout_is_filled_and_marked_even_if_the_id_changes():
    rng = np.random.default_rng(1)
    frames = []
    for n in range(48):
        frames.append([detection(i if not (name == "A2" and n >= 30) else 99, xy, team, rng)
                       for i, (name, (team, xy)) in enumerate(players(n).items()) if not (name == "A2" and 18 <= n < 30)])
    out = run(frames)
    ids = set()
    for n in range(48):
        dot = dot_at(out[n], players(n)["A2"][1])
        assert dot is not None and dot["dolgu"] == (18 <= n < 30)
        ids.add(dot["id"])
    assert len(ids) == 1


def test_long_absence_and_opponents_are_not_joined():
    rng = np.random.default_rng(2)
    frames = []
    for n in range(72):
        f = [detection(i, xy, team, rng) for i, (name, (team, xy)) in enumerate(players(n).items()) if name != "A2" or n < 12]
        if 16 <= n < 30:                                             # an opponent appears where A2 was lost
            f.append(detection(50, players(12)["A2"][1], "B", rng))
        frames.append(f)
    out = run(frames)
    team_b = dot_at(out[20], players(20)["B1"][1])["sinif"]
    assert dot_at(out[20], players(12)["A2"][1])["sinif"] == team_b
    assert dot_at(out[60], players(60)["A2"][1]) is None              # nobody is invented for seconds
    assert dot_at(out[5], players(5)["A2"][1])["sinif"] != team_b


def test_an_unreadable_jersey_does_not_bridge_two_opponents():
    """A player, then a short track without a readable jersey, then an opponent at the same spot."""
    rng = np.random.default_rng(5)
    spot, frames = (52.0, 33.0), []
    for n in range(48):
        f = [detection(i, xy, team, rng) for i, (team, xy) in enumerate(players(n).values())]
        team = "A" if n < 18 else "B" if n >= 28 else None
        if n not in (18, 19, 26, 27):
            f.append(detection({"A": 60, None: 61, "B": 62}[team], spot, team or "A", rng, visible=1.0 if team else 0.0))
        frames.append(f)
    out = run(frames)
    a, b = (dot_at(out[5], players(5)[p][1])["sinif"] for p in ("A3", "B3"))
    assert dot_at(out[10], spot)["sinif"] == a and dot_at(out[40], spot)["sinif"] == b


def test_one_frame_ghost_is_dropped_and_missing_homography_stays_empty():
    rng = np.random.default_rng(3)
    frames = [[detection(i, xy, team, rng) for i, (team, xy) in enumerate(players(n).values())] for n in range(40)]
    frames[10].append(detection(70, (52.0, 33.0), "A", rng))
    frames[25] = None
    out = run(frames)
    assert dot_at(out[10], (52.0, 33.0)) is None
    assert out[25] == [] and len(out[24]) == len(out[26]) == 12


@pytest.mark.parametrize("k", [1.0, 2.0])
def test_smoothing_has_no_lag(k):
    """A player running at 7 m/s: the mean error along the running direction is close to zero."""
    rng, fps = np.random.default_rng(4), 12.0 * k
    rec = CekimKaydi(fps, k)
    for n in range(int(3 * fps)):
        rec.ekle(False, object(), False, [detection(1, (20 + 7 * n / fps + rng.normal(0, 0.2), 30), "A", rng)], [])
    out = rec.bitir()
    lag = [out[n][0]["x"] - (20 + 7 * n / fps) for n in range(6, len(out) - 6)]
    assert abs(np.mean(lag)) < 0.1


def test_each_shot_is_finished_at_the_cut_and_its_memory_released():
    """A 90-minute video must not keep every jersey descriptor: only the open shot may hold them."""
    def feed(light):
        rng, rec = np.random.default_rng(6), CekimKaydi(FPS, hafif=light)
        for n in range(72):
            ts = [detection(i, xy, team, rng) for i, (team, xy) in enumerate(players(n % 24).values()) if (n + i) % 7]
            rec.ekle(n in (24, 48), object(), False, ts, [])
        held = [n for n, q in enumerate(rec.kareler) if any("forma" in t.ek for t in q["tes"])]
        return rec, held, rec.bitir()

    full, held, a = feed(False)
    light, _, b = feed(True)
    assert held == list(range(48, 72))
    assert not any(q["tes"] for q in light.kareler) and any(q["tes"] for q in full.kareler)
    strip = lambda out: [[{k: v for k, v in o.items() if k != "iz"} for o in f] for f in out]
    assert strip(a) == strip(b)                                      # the light mode changes memory, not results
    assert not {o["id"] for o in a[10]} & {o["id"] for o in a[30]}   # ids are never reused across shots


def test_fast_pan_neither_doubles_nor_drops_players():
    """Calibration slips by 2 m for all players at once (fast pan): each player stays one dot with one id."""
    rng = np.random.default_rng(7)
    slip = lambda n: np.array([2.0 * ((n >= 20) + (n >= 24) + (n >= 28)), 0.0])
    out = run([[detection(i, xy + slip(n), team, rng) for i, (team, xy) in enumerate(players(n).values())] for n in range(48)])
    assert all(len(f) == 12 for f in out)
    assert len({o["id"] for f in out for o in f}) == 12


def test_calibration_jitter_at_the_image_border_does_not_multiply_a_player():
    """One player's position flickers by up to 4 m (jitter far from the landmarks); everybody else is steady."""
    rng, frames = np.random.default_rng(9), []
    flicker = np.array([0, 0, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 1, 2, 2, 0]) * 2.0
    for n in range(60):
        pos = list(players(n).values())
        dx = flicker[n - 20] if 20 <= n < 36 else 0.0
        frames.append([detection(i, xy + (np.array([dx, dx / 3]) if i == 5 else 0.0), team, rng) for i, (team, xy) in enumerate(pos)])
    assert max(len(f) for f in run(frames)) == 12


def test_a_player_whose_track_jumps_is_not_also_held_at_the_old_place():
    rng, frames = np.random.default_rng(8), []
    for n in range(48):
        pos = list(players(n).values())
        pos[2] = (pos[2][0], pos[2][1] + (np.array([0.0, 14.0]) if n >= 24 else 0.0))    # id 2 moves to another player
        frames.append([detection(i, xy, team, rng) for i, (team, xy) in enumerate(pos)])
    assert max(len(f) for f in run(frames)) == 12


def test_common_calibration_jump_is_removed_and_nobody_outruns_a_human():
    """One frame of bad calibration moves the whole scene by 3 m: the map must not jump with it."""
    rng = np.random.default_rng(7)
    frames = [[detection(i, xy + (np.array([3.0, 0.0]) if n == 20 else 0.0), team, rng)
               for i, (team, xy) in enumerate(players(n).values())] for n in range(40)]
    out = run(frames)
    for a, b in zip(out, out[1:]):
        later = {o["id"]: o for o in b}
        assert all(np.hypot(o["x"] - later[o["id"]]["x"], o["y"] - later[o["id"]]["y"]) < 0.7 for o in a if o["id"] in later)
    assert all(dot_at(out[20], xy) for _, xy in players(20).values())


def test_speed_limit_keeps_every_step_short():
    p = np.array([[0.0, 0.0]] * 5 + [[6.0, 0.0]] * 5)
    assert np.linalg.norm(np.diff(hiz_sinirla(p, 1.0), axis=0), axis=1).max() <= 1.0 + 1e-9


def test_a_lone_player_does_not_change_team_for_a_few_frames():
    """Nobody else is near, so a brief change of the jersey reading cannot be an identity swap."""
    rng = np.random.default_rng(8)
    frames = [[detection(i, xy, ("B" if name == "A3" and 20 <= n < 26 else team), rng)
               for i, (name, (team, xy)) in enumerate(players(n).items())] for n in range(48)]
    out = run(frames)
    assert len({dot_at(out[n], players(n)["A3"][1])["sinif"] for n in range(48)}) == 1
