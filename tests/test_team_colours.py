"""
Team colour stability in a crowd (the "same player keeps changing colour" problem).

Simulation: 16 players from two teams packed around the penalty box, walking slowly. The person
tracker is imitated the way it fails in a crowd: identities are dropped and re-created (a player is
missed for a frame or two and comes back with a NEW id) and the measured jersey colour is sometimes
wrong (shadow, a team-mate in front). Everything downstream is the real code: KimlikEsleyici,
TakimAtayici, OyuncuTakipci. The flicker is counted the way a viewer sees it (takim_tutarlilik.
gorunen_degisim: dots matched by pitch position between consecutive frames), not per track id.
"""
import numpy as np
import pytest

from oyuncu import Tespit
from takim_tutarlilik import gorunen_degisim
from takip import KimlikEsleyici, OyuncuTakipci, TakimAtayici

RED, BLUE = (40, 40, 200), (200, 90, 30)        # BGR


def simulate(fix: bool, seed: int, frames: int = 240):
    rng = np.random.default_rng(seed)
    n = 16
    team = np.arange(n) % 2
    pos = np.column_stack([rng.uniform(5, 22, n), rng.uniform(20, 48, n)])
    vel = rng.normal(0, 1.5, (n, 2)) / 12                   # m per frame at 12 fps
    bt = np.arange(n) + 1
    next_id, missing = n + 1, np.zeros(n, int)
    esle = KimlikEsleyici() if fix else None
    takim = TakimAtayici(ilk_oy=3 if fix else 1)
    takip = OyuncuTakipci()
    prev, flips, pairs = None, 0, 0
    for _ in range(frames):
        pos = np.clip(pos + vel + rng.normal(0, 0.03, (n, 2)), [0, 0], [30, 68])
        dets = []
        for i in range(n):
            if missing[i] > 0:                               # lost by the tracker...
                missing[i] -= 1
                if missing[i] == 0:                          # ...and back with a new identity
                    bt[i], next_id = next_id, next_id + 1
                continue
            if rng.random() < 0.06:
                missing[i] = rng.integers(1, 4)
                continue
            colour = RED if team[i] == 0 else BLUE
            if rng.random() < 0.12:                          # wrong jersey measurement
                colour = BLUE if team[i] == 0 else RED
            colour = tuple(int(np.clip(c + rng.normal(0, 8), 0, 255)) for c in colour)
            x = 60 * i                                       # boxes side by side: no overlap flag
            t = Tespit((x, 300, x + 20, 360), 0.9, "oyuncu", renk_bgr=colour)
            t.saha, t.ek["id"] = (float(pos[i, 0]), float(pos[i, 1])), int(bt[i])
            dets.append(t)
        if esle:
            esle.guncelle(dets)
        takim.ata(dets)
        shown = takip.guncelle(dets)
        if prev is not None:
            f, p = gorunen_degisim(prev, shown)
            flips, pairs = flips + f, pairs + p
        prev = shown
    return 100 * flips / max(pairs, 1), (esle.devir if esle else 0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_identity_handover_reduces_visible_colour_flicker(seed):
    before, _ = simulate(fix=False, seed=seed)
    after, handovers = simulate(fix=True, seed=seed)
    assert handovers > 50
    assert before > 0.3                                     # the problem is reproduced...
    assert after < 0.5 * before                             # ...and at least halved


def test_handover_does_not_swap_two_lost_players():
    """Two players lost at the same time come back near their own last positions, not each other's."""
    esle = KimlikEsleyici()

    def det(bt, x, y):
        t = Tespit((0, 0, 1, 1), 0.9, "oyuncu")
        t.saha, t.ek["id"] = (x, y), bt
        return t

    esle.guncelle([det(1, 10, 10), det(2, 12, 10)])
    esle.guncelle([])                                       # both missed
    a, b = det(7, 12.2, 10), det(8, 10.1, 10)               # new ids, reversed order
    esle.guncelle([a, b])
    assert (a.ek["id"], b.ek["id"]) == (2, 1)
    c = det(9, 30, 30)                                      # far from anyone lost: a new player
    esle.guncelle([a, b, c])
    assert c.ek["id"] == 9


def test_handover_expires_and_resets():
    esle = KimlikEsleyici()

    def det(bt, x, y):
        t = Tespit((0, 0, 1, 1), 0.9, "oyuncu")
        t.saha, t.ek["id"] = (x, y), bt
        return t

    esle.guncelle([det(1, 10, 10)])
    for _ in range(esle.bekle + 1):
        esle.guncelle([])
    late = det(2, 10, 10)
    esle.guncelle([late])
    assert late.ek["id"] == 2                               # lost too long ago: not the same player
