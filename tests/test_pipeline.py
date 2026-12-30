"""
End-to-end test of the video pipeline (sistem.video_isle) without trained weights.

A synthetic broadcast clip is rendered with the project's own virtual camera (src/sentetik.py): the
camera pans slowly, then cuts to a second camera. The landmark network is replaced by an oracle that
returns the true projections of visible landmarks with pixel noise, and the person detector by one
that returns boxes around players standing at known pitch positions. Everything in between (RANSAC,
homography filter, scene-cut detection, tracking, smoothing, team assignment, rendering, video
writing) is the real code.
"""
import cv2
import numpy as np
import pytest

import pitch
import sentetik
import sistem
from oyuncu import Tespit

W, H = sentetik.W, sentetik.H
PLAYERS = np.array([[30, 20], [40, 34], [45, 50], [55, 25], [60, 40], [35, 45]], float)   # metres


def look_at(C, target, f):
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    fwd = (target - C) / np.linalg.norm(target - C)
    right = np.cross([0, 0, 1.0], fwd)
    right /= np.linalg.norm(right)
    down = -np.cross(fwd, right)
    return K, np.stack([right, down, fwd]), np.asarray(C, float)


def render(K, R, C, seed):
    """Pitch texture seen by camera (K, R, C); same warping as sentetik.ornek_uret, no clutter."""
    rng = np.random.default_rng(seed)
    img = sentetik.arka_plan(rng)
    tex, T = sentetik.saha_dokusu(rng)
    M = sentetik.zemin_homografisi(K, R, C) @ T
    mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), M, (W, H))
    img[mask > 0] = cv2.warpPerspective(tex, M, (W, H))[mask > 0]
    return img


def camera(t):
    """Seconds 0-3: main camera panning right by 2 m/s. From second 3: a different camera."""
    if t < 3:
        return look_at([45 + 2 * t, 100, 22], np.array([45 + 2 * t, 34, 0]), 1400)
    return look_at([30, 95, 18], np.array([30, 30, 0]), 1100)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "synthetic.mp4"
    fps = 24
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    texture_seed = 11
    for i in range(int(4.5 * fps)):
        t = i / fps
        img = render(*camera(t), seed=texture_seed if t < 3 else 99)   # the cut also changes the look
        cv2.putText(img, f"{t:05.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        out.write(img)
    out.release()
    return path, fps


class OracleKeypoints:
    """Stands in for the U-Net: true landmark projections + 1.5 px noise + one wrong id per frame."""
    # The pipeline only calls .tahmin(img); time is set by the test before each call.

    def __init__(self):
        self.t, self.rng = 0.0, np.random.default_rng(0)

    def tahmin(self, img):
        K, R, C = camera(self.t)
        X = np.column_stack([pitch.NOKTA_KOORD, np.zeros(pitch.NOKTA_SAYISI)])
        uv, d = sentetik.izdusur(K, R, C, X)
        vis = np.where((d > 0) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H))[0]
        pts = [{"id": int(i), "px": uv[i] + self.rng.normal(0, 1.5, 2), "guven": 0.9} for i in vis]
        # A confident mistake RANSAC must reject: a landmark taken for its left/right mirror image
        # (the U-Net has one heatmap per landmark, so ids are never duplicated).
        ids = {p["id"] for p in pts}
        for p in pts:
            mirror = pitch.FLIP_IDX[p["id"]]
            if mirror not in ids:
                p["id"] = mirror
                break
        return pts


@pytest.fixture
def pipeline(monkeypatch, clip):
    path, fps = clip
    model = OracleKeypoints()
    frames = {"n": 0}
    step = round(fps / 12)

    def detect(img, *a, sifirla=False, **k):
        model.t = frames["n"] * step / fps
        frames["n"] += 1
        K, R, C = camera(model.t)
        out = []
        for tid, (x, y) in enumerate(PLAYERS):
            (u, v), = sentetik.izdusur(K, R, C, np.array([[x, y, 0]]))[0]
            (_, top), = sentetik.izdusur(K, R, C, np.array([[x, y, 1.8]]))[0]
            if 0 < u < W and 0 < top and v < H:
                tes = Tespit((u - 8, top, u + 8, v), 0.9, "oyuncu",
                             renk_bgr=(200, 40, 40) if tid % 2 else (40, 40, 200))
                tes.ek["id"] = tid + 1
                out.append(tes)
        return out

    # tahmin is called before detection in VideoHatti.isle -> advance time there instead
    orig = model.tahmin

    def tahmin(img):
        model.t = frames["n"] * step / fps
        return orig(img)

    model.tahmin = tahmin
    monkeypatch.setattr(sistem, "oyunculari_takip_et", detect)
    return model, path


def test_scene_cut_is_detected_once(clip):
    path, _ = clip
    cuts = [i for i, (_, cut, _) in enumerate(sistem.video_kareleri(path, hedef_fps=12)) if cut]
    assert cuts == [36]                                 # 3 s × 12 fps


def test_video_pipeline_end_to_end(pipeline, tmp_path, monkeypatch):
    model, path = pipeline
    seen = []
    real = sistem.VideoHatti.isle

    def spy(self, img, cut):
        kal, dets, players = real(self, img, cut)
        seen.append((kal is not None, cut, players))
        return kal, dets, players

    monkeypatch.setattr(sistem.VideoHatti, "isle", spy)
    out = tmp_path / "out.mp4"
    s = sistem.video_isle(model, path, out, hedef_fps=12, sadece_harita=True)

    assert s["kesme"] == 1 and s["islenen"] == 54
    assert out.exists() and out.stat().st_size > 10_000
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == s["haritalanan"]   # unmapped frames are cut out
    cap.release()
    # The map starts after two consistent homographies, both at the start and after the cut.
    assert not seen[0][0] and seen[2][0]
    assert not seen[36][0] and seen[38][0]
    # Players land where they stand (pitch metres), measured on frames that have a map.
    errors = []
    for ok, _, players in seen:
        for p in players if ok else []:
            errors.append(np.hypot(p["x"] - PLAYERS[p["id"] - 1, 0], p["y"] - PLAYERS[p["id"] - 1, 1]))
    assert len(errors) > 100
    assert np.median(errors) < 0.3
    assert np.max(errors) < 1.5


def test_readme_figure_window_and_gif(clip, pipeline, tmp_path):
    """src/readme_gorsel.py: picks a window without a scene cut and writes a looping GIF."""
    import readme_gorsel
    from PIL import Image

    path, fps = clip
    scan = OracleKeypoints()
    calls = {"n": 0}
    real = scan.tahmin

    def tahmin(img):
        scan.t = calls["n"] * round(fps / 2) / fps     # scanned at 2 fps
        calls["n"] += 1
        return real(img)

    scan.tahmin = tahmin
    start, info = readme_gorsel.pencere_sec(scan, path, sure=2.0)
    assert start + 2.0 <= 3.0 + 1e-6                   # the window must not straddle the cut at 3 s
    assert info["oran"] == 1.0

    model, _ = pipeline
    frames, out_fps = readme_gorsel.kareleri_uret(model, path, 0.0, 2.0, "unused.pt", yan_yana=False)
    assert out_fps == 12 and len(frames) >= 20
    gif = tmp_path / "demo.gif"
    readme_gorsel.gif_yaz(frames, gif, out_fps, genislik=360)
    im = Image.open(gif)
    assert im.size[0] == 360 and im.n_frames == len(frames) and im.info["loop"] == 0


def test_visible_area_prefers_wide_shots():
    """readme_gorsel.gorulen_alan: a zoomed-in camera sees less pitch; the result never exceeds the pitch."""
    import readme_gorsel
    from homografi import homografi_hesapla

    def H_of(f):
        K, R, C = look_at([52.5, 100, 22], np.array([52.5, 34, 0]), f)
        Hz = sentetik.zemin_homografisi(K, R, C)
        return np.linalg.inv(Hz)

    wide, tight = readme_gorsel.gorulen_alan(H_of(700), (H, W)), readme_gorsel.gorulen_alan(H_of(2500), (H, W))
    assert 0 < tight < wide <= 105 * 68 + 1e-6
    # Horizon in the image: the upper corners map behind the camera, the lower part still counts.
    K, R, C = look_at([52.5, 90, 8], np.array([52.5, 20, 0]), 900)
    assert readme_gorsel.gorulen_alan(np.linalg.inv(sentetik.zemin_homografisi(K, R, C)), (H, W)) > 0
