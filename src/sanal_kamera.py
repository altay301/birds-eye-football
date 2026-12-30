"""
sanal_kamera.py — Panoramik tam maç kaydından (SoccerTrack v2, CC BY 4.0) oyunu izleyen sanal yayın kamerası
==============================================================================================================

SoccerTrack v2 maçları sabit, bütün sahayı gören kamerayla çekilmiştir; sistemimiz ise dönen ana kamera içindir.
  1) Panorama bir silindir görüntüsü sayılır; 65 elle işaretli saha noktasından kameranın yeri, yönü ve odağı bulunur.
  2) Aynı noktada duran, yatayda oyunu izleyen iğne delikli bir kamera üretilir (yalnızca dönme → görüntü kesin geçerlidir).
  3) Her karenin GERÇEK homografisi bilinir → sistemin kalibrasyonu bütün karelerde metre cinsinden ölçülebilir.
Oyun yeri hareketten bulunur; oyuncu etiketleri kullanılmaz.

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\sanal_kamera.py <panorama.mp4> <keypoints.json> <cikti.mp4> [--sure 60]
Çıktı   :  <cikti.mp4> ve aynı adla .npz (kare başına H: piksel → saha, metre)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

EN, BOY = 1280, 720


def donme(v) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(v, float))[0]


def yon_piksel(p: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Kamera eksenlerinde yön (…, 3) → panorama pikseli. Silindir + dikiş/mercek kalıntısı için düşük dereceli düzeltme."""
    t, s = np.arctan2(X[..., 0], X[..., 2]), X[..., 1] / np.hypot(X[..., 0], X[..., 2])
    k = p[10:]
    return np.stack([p[2] + p[0] * (t + k[0] * t**2 + k[1] * t**3 + k[2] * t * s + k[3] * t * s**2),
                     p[3] + p[1] * (s + k[4] * t**2 + k[5] * t**4 + k[6] * s**2 + k[7] * s * t**2)], -1)


def panoramaya(p: np.ndarray, saha: np.ndarray) -> np.ndarray:
    """Saha noktaları (m) → panorama pikseli. p: [fx, fy, cx, cy, dönme(3), kamera yeri(3), düzeltme(8)]"""
    return yon_piksel(p, (np.c_[saha, np.zeros(len(saha))] - p[7:10]) @ donme(p[4:7]).T)


def kamerayi_coz(yol: str) -> tuple[np.ndarray, np.ndarray]:
    """Döner: (parametreler, noktaların piksel hatası). Saha: x sağa, y kameraya doğru, z aşağı (0..105, 0..68)."""
    d = json.loads(Path(yol).read_text(encoding="utf-8"))
    saha = np.array([[float(q) for q in k.strip("()").split(",")] for k in d])
    px = np.array(list(d.values()), float)
    en_iyi = None
    for yuk in (6.0, 12.0):                                 # kamera yakın taç çizgisinin gerisinde, yukarıda
        for f in (1300.0, 2000.0):
            bas = np.r_[f, f, 2048, 300, 0.0, 0.0, 0.0, 52.5, 80.0, -yuk, np.zeros(8)]
            # başlangıç yönü: kamera ekseni −y (uzak taç), görüntü aşağısı +z
            bas[4:7] = cv2.Rodrigues(np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]))[0].ravel()
            r = least_squares(lambda q: (panoramaya(q, saha) - px).ravel(), bas, x_scale=np.r_[100, 100, 100, 100, .1, .1, .1, 5, 5, 2, np.full(8, .05)],
                              loss="soft_l1", f_scale=3.0, max_nfev=2000)
            if en_iyi is None or r.cost < en_iyi.cost:
                en_iyi = r
    return en_iyi.x, np.linalg.norm(panoramaya(en_iyi.x, saha) - px, axis=1)


def sanal(p: np.ndarray, hedef_x: float, hedef_y: float, f: float) -> tuple[np.ndarray, np.ndarray]:
    """(hedef_x, hedef_y) saha noktasına bakan, ufku düz kamera. Döner: (R, K)"""
    z = np.array([hedef_x, hedef_y, 0.0]) - p[7:10]
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z]), np.array([[f, 0, EN / 2], [0, f, BOY / 2], [0, 0, 1.0]])


def homografi(p: np.ndarray, R: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Sanal kare pikseli → saha (m)."""
    t = -R @ p[7:10]
    H = np.linalg.inv(K @ np.c_[R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def harita(p: np.ndarray, R: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Dönüşüm çok düzgün → her 8 pikselde hesaplanıp arası doğrusal doldurulur (fark < 0.1 px, çok daha hızlı)
    u, v = np.meshgrid(np.arange(0, EN + 8, 8), np.arange(0, BOY + 8, 8))
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ R @ donme(p[4:7]).T
    q = yon_piksel(p, d).astype(np.float32)
    M = np.array([[1 / 8, 0, 0], [0, 1 / 8, 0]])
    return tuple(cv2.warpAffine(q[..., i], M, (EN, BOY), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for i in (0, 1))


def oyun_yeri(video: str, p: np.ndarray, kare: int, fps: float, adim_sn: float = 0.2) -> np.ndarray:
    """Kare başına oyunun x konumu (m): sahadaki hareketin ağırlık merkezi, ~2 sn'lik Gauss ile yumuşatılmış."""
    sx, sy = np.meshgrid(np.arange(1.5, 104, 1.0), np.arange(2, 67, 1.0))
    q = panoramaya(p, np.c_[sx.ravel(), sy.ravel()]) / 4
    cap, ort, xs, ns = cv2.VideoCapture(video), None, [], []
    adim = max(1, round(adim_sn * fps))
    for n in range(kare):
        if not cap.grab():
            break
        if n % adim:
            continue
        g = cap.retrieve()[1]
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        ort = g.copy() if ort is None else 0.95 * ort + 0.05 * g
        w = cv2.remap((np.abs(g - ort) > 18).astype(np.float32), q[:, 0].astype(np.float32), q[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel()
        xs.append(float(w @ sx.ravel() / w.sum()) if w.sum() > 3 else (xs[-1] if xs else 52.5))
        ns.append(n)
    x = np.interp(np.arange(kare), ns, xs)
    r = round(6 * fps)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / (2 * fps)) ** 2)
    return np.convolve(np.pad(x, r, "edge"), g / g.sum(), "valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("noktalar"); ap.add_argument("cikti")
    ap.add_argument("--bas", type=float, default=0)
    ap.add_argument("--sure", type=float, default=None)
    ap.add_argument("--odak", type=float, default=None, help="sanal odak (piksel); varsayılan: panoramanın kendi çözünürlüğü")
    a = ap.parse_args()
    p, hata = kamerayi_coz(a.noktalar)
    print(f"odak {p[0]:.0f}/{p[1]:.0f} px, kamera ({p[7]:.1f}, {p[8]:.1f}) m, yükseklik {-p[9]:.1f} m, nokta hatası medyan {np.median(hata):.1f} px, en çok {hata.max():.1f} px")
    cap = cv2.VideoCapture(a.video)
    fps, toplam = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    son = toplam if a.sure is None else min(toplam, round((a.bas + a.sure) * fps))
    x = oyun_yeri(a.video, p, son, fps)
    yaz = cv2.VideoWriter(a.cikti, cv2.VideoWriter_fourcc(*"mp4v"), fps, (EN, BOY))
    Hler = []
    for n in range(son):
        if not cap.grab():
            break
        if n < a.bas * fps:
            continue
        R, K = sanal(p, float(np.clip(x[n], 15, 90)), 30.0, a.odak or p[0])
        yaz.write(cv2.remap(cap.retrieve()[1], *harita(p, R, K), cv2.INTER_LINEAR))
        Hler.append(homografi(p, R, K))
    yaz.release()
    np.savez_compressed(Path(a.cikti).with_suffix(".npz"), H=np.array(Hler), fps=fps, x=x[-len(Hler):])
    print(f"{len(Hler)} kare → {a.cikti}")


if __name__ == "__main__":
    main()
