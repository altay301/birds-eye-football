"""
sanal_kamera_olc.py — Sanal kamera videosunda saha hizalamasını kare kare, GERÇEK homografiyle ölçer
=====================================================================================================

Her karede görüntüye 17x13'lük bir ızgara konur; sahaya düşen noktaların iki homografiye göre konum farkının
ortancası o karenin hatasıdır (m). Oyuncu konumu ve takım rengi burada ÖLÇÜLMEZ.

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\sanal_kamera_olc.py <sanal.mp4> [--cikti results/sanal_kamera.json]
           (<sanal.mp4> ve .npz, sanal_kamera.py'nin çıktısıdır)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import pitch
from homografi import isareti_duzelt, noktalari_donustur
from sanal_kamera import BOY, EN

_u, _v = np.meshgrid(np.linspace(0, EN - 1, 17), np.linspace(0, BOY - 1, 13))
IZGARA = np.c_[_u.ravel(), _v.ravel()]


def kare_hatasi(H_gercek: np.ndarray, H_tahmin: np.ndarray | None) -> tuple[float, float]:
    """Döner: (hata m — haritalanmadıysa NaN, kameranın baktığı x m)"""
    G = noktalari_donustur(isareti_duzelt(H_gercek, [[EN / 2, BOY - 20]]), IZGARA)
    ic = (G[:, 0] > 0) & (G[:, 0] < pitch.SAHA_UZUNLUK) & (G[:, 1] > 0) & (G[:, 1] < pitch.SAHA_GENISLIK)
    bakis = float(np.median(G[ic, 0]))
    if H_tahmin is None:
        return float("nan"), bakis
    return float(np.median(np.linalg.norm(noktalari_donustur(H_tahmin, IZGARA[ic]) - G[ic], axis=1))), bakis


def ozetle(e: np.ndarray, x: np.ndarray) -> dict:
    ok = np.isfinite(e)
    y = lambda m: [round(float(q), 2) for q in np.percentile(e[m], [50, 90, 99])] if m.any() else None
    return {"kare": len(e), "haritalanan": int(ok.sum()), "hata_m_p50_p90_p99": y(ok),
            "oran_1m_alti": round(float((e[ok] < 1).mean()), 3), "oran_2m_alti": round(float((e[ok] < 2).mean()), 3),
            "oran_5m_ustu": round(float((e[ok] > 5).mean()), 4),
            "bakis_x": {f"{a}-{b} m": {"kare": int(((x >= a) & (x < b)).sum()), "hata_m_p50_p90_p99": y(ok & (x >= a) & (x < b))}
                        for a, b in ((0, 35), (35, 70), (70, 105))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--cikti", default="results/sanal_kamera.json")
    ap.add_argument("--model", default="models/unet_kp_gercek_v1.pt"); ap.add_argument("--yolo", default="tespit_futbol_v3_1536.pt")
    a = ap.parse_args()
    from sistem import model_yukle, video_isle
    gercek = np.load(Path(a.video).with_suffix(".npz"))["H"]
    fps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS)
    kayit: list = []
    o = video_isle(model_yukle(a.model), a.video, None, yolo=a.yolo, kirp=False, kayit=kayit)
    e, x = map(np.array, zip(*[kare_hatasi(gercek[n], None if k["kal"] is None else k["kal"].H)
                               for k in kayit if (n := round(k["t"] * fps)) < len(gercek)]))
    s = {"video": Path(a.video).name, "video_sn": round(o["video_sn"], 1), "islem_sn": round(o["sure_sn"]),
         "sahne_kesmesi": o["kesme"], "reddedilen_sicrama": o["reddedilen_sicrama"], **ozetle(e, x)}
    print(json.dumps(s, indent=1, ensure_ascii=False))
    Path(a.cikti).write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
