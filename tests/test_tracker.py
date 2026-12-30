"""Own ByteTrack (izleyici.py) and the Faster R-CNN output rules (rcnn.py). No weights or videos needed."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from izleyici import ByteTrack

SRC = Path(__file__).resolve().parent.parent / "src"


def walk(frames=80, missing=(), weak=(), ghost_at=None):
    """Six people on straight lines. Returns {person: set of ids} after tracking noisy boxes."""
    rng, tracker, ids = np.random.default_rng(0), ByteTrack(), {}
    for n in range(frames):
        boxes, scores, who = [], [], []
        for i in range(6):
            if (i, n) in missing:
                continue
            x, y = 100 + 150 * i + 3 * n * (1 if i % 2 else -0.5), 300 + 20 * i
            boxes.append(np.array([x, y, x + 30, y + 80]) + rng.normal(0, 1, 4))
            scores.append(0.15 if (i, n) in weak else 0.8)
            who.append(i)
        if n == ghost_at:
            boxes.append([1500, 800, 1530, 880]); scores.append(0.6); who.append("ghost")
        for j, k, _ in tracker.guncelle(np.array(boxes), np.array(scores)):
            ids.setdefault(who[j], set()).add(k)
    return ids


def test_ids_are_constant_and_unique():
    ids = walk()
    assert all(len(v) == 1 for v in ids.values())
    assert len(set.union(*ids.values())) == 6


def test_a_short_absence_keeps_the_id():
    assert len(walk(missing={(3, n) for n in range(30, 40)})[3]) == 1


def test_a_weak_detection_continues_a_track():
    ids = walk(weak={(2, n) for n in range(50, 58)})
    assert len(ids[2]) == 1


def test_a_one_frame_ghost_gets_no_id():
    assert "ghost" not in walk(ghost_at=20)


def test_long_absence_gets_a_new_id_and_empty_frames_do_not_crash():
    tracker = ByteTrack(tampon=5)
    box, score = np.array([[10., 10, 40, 90]]), np.array([0.9])
    first = tracker.guncelle(box, score)[0][1]
    for _ in range(10):
        assert tracker.guncelle(np.empty((0, 4)), np.empty(0)) == []
    tracker.guncelle(box, score)
    assert tracker.guncelle(box, score)[0][1] != first


def test_one_person_gets_one_role():
    torch = pytest.importorskip("torch", reason="the CI environment has no PyTorch")
    pytest.importorskip("torchvision")
    from rcnn import coz
    out = {"boxes": torch.tensor([[10., 10, 40, 90], [11, 10, 41, 91], [12, 60, 22, 70]]),
           "scores": torch.tensor([0.6, 0.8, 0.7]), "labels": torch.tensor([1, 3, 4])}
    boxes, scores, classes = coz(out, 0.25)
    assert sorted(classes.tolist()) == [2, 3]                        # the referee box wins; the ball is not removed by it


def test_the_rcnn_path_does_not_import_ultralytics():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import sistem, analiz; "
            "sistem.VideoHatti(None, 'tespit_rcnn_v2.pt', fps=25); assert 'ultralytics' not in sys.modules")
    subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(SRC)], check=True)
