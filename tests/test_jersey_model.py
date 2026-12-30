"""Jersey colour distributions and the team model (oyuncu.forma_tanimi, takip.FormaModeli)."""
import numpy as np
import pytest

from oyuncu import Tespit, forma_tanimi, onundekiler
from takip import TakimAtayici

GRASS = (60, 130, 70)
WHITE, RED, BLUE, YELLOW, BLACK = (235, 235, 235), (40, 40, 200), (170, 60, 30), (30, 210, 240), (25, 25, 25)
W, H = 30, 80


def draw(img, x, y, colours, rng):
    """A player as a box of vertical stripes in the given colours, with pixel noise."""
    x1, y1 = int(x), int(y)
    for c in range(W):
        img[y1:y1 + H, x1 + c] = colours[c // 5 % len(colours)]
    part = img[y1:y1 + H, x1:x1 + W].astype(int) + rng.integers(-12, 13, (H, W, 3))
    img[y1:y1 + H, x1:x1 + W] = np.clip(part, 0, 255)
    return (float(x1), float(y1), float(x1 + W), float(y1 + H))


def frame(kits, rng, roles=None, ids=None):
    """One detection per kit, side by side and not overlapping."""
    img = np.full((200, 90 * len(kits) + 60, 3), GRASS, np.uint8)
    out = []
    for i, kit in enumerate(kits):
        t = Tespit(draw(img, 40 + 90 * i, 60, kit, rng), 0.9, roles[i] if roles else "oyuncu")
        t.ek["id"], t.saha = (ids[i] if ids else i), (30.0 + 3 * i, 30.0)
        t.ek["forma"], t.ek["forma_gorunen"] = forma_tanimi(img, t.kutu)
        t.renk_bgr = tuple(int(v) for v in np.mean(kit, axis=0))
        out.append(t)
    return out


def teams(ts):
    return [t.sinif for t in ts]


@pytest.mark.parametrize("a,b", [((WHITE,), (RED, BLUE)), ((WHITE, RED), (BLUE, YELLOW)), ((RED,), (BLUE,))])
def test_two_teams_are_separated_even_with_multicoloured_kits(a, b):
    rng, ta = np.random.default_rng(0), TakimAtayici()
    for _ in range(5):
        ts = frame([a] * 5 + [b] * 5, rng)
        ta.ata(ts)
    assert len(set(teams(ts)[:5])) == 1 and len(set(teams(ts)[5:])) == 1
    assert teams(ts)[0] != teams(ts)[5]
    assert {teams(ts)[0], teams(ts)[5]} == {"takim_A", "takim_B"}


def test_identity_swap_is_corrected_in_the_same_frame():
    """The tracker swaps ids 0 and 5 (opposite teams): colours must follow the jersey, not the old votes."""
    rng, ta = np.random.default_rng(1), TakimAtayici()
    kits = [(WHITE,)] * 5 + [(BLUE,)] * 5
    for _ in range(40):
        ts = frame(kits, rng)
        ta.ata(ts)
    before = teams(ts)
    ts = frame(kits, rng, ids=[5, 1, 2, 3, 4, 0, 6, 7, 8, 9])
    ta.ata(ts)
    assert teams(ts) == before


def test_hidden_jersey_does_not_change_the_team():
    rng, ta = np.random.default_rng(2), TakimAtayici()
    kits = [(WHITE,)] * 5 + [(BLUE,)] * 5
    for _ in range(10):
        ts = frame(kits, rng)
        ta.ata(ts)
    before = teams(ts)
    ts = frame(kits, rng)
    ts[0].ek["forma"], ts[0].ek["forma_gorunen"] = ts[9].ek["forma"], 0.1       # almost fully covered
    ta.ata(ts)
    assert teams(ts) == before


def test_whole_team_called_referee_is_recovered_but_the_referee_is_not():
    """The role model takes yellow shirts for referees; there are never more than three on the pitch."""
    rng, ta = np.random.default_rng(3), TakimAtayici()
    kits = [(BLUE,)] * 6 + [(YELLOW,)] * 6 + [(BLACK,)]
    for _ in range(8):
        ts = frame(kits, rng, roles=["oyuncu"] * 6 + ["hakem"] * 7)
        ta.ata(ts)
    assert len(set(teams(ts)[6:12])) == 1 and teams(ts)[6].startswith("takim") and teams(ts)[6] != teams(ts)[0]
    assert teams(ts)[12] == "hakem"


def test_player_in_front_is_masked_but_a_duplicate_box_is_not():
    box = (100, 100, 130, 180)
    front, behind, duplicate = (115, 110, 145, 195), (90, 80, 120, 160), (100, 101, 130, 182)
    assert onundekiler(box, [front, behind, duplicate]) == [front]
    img = np.full((300, 300, 3), GRASS, np.uint8)
    img[100:180, 100:130] = WHITE
    clean, visible = forma_tanimi(img, box)
    assert visible == 1.0
    img[110:195, 115:145] = RED
    masked, visible = forma_tanimi(img, box, [front])
    mixed, _ = forma_tanimi(img, box)
    assert visible < 0.75
    assert np.linalg.norm(masked - clean) < 0.5 * np.linalg.norm(mixed - clean)
