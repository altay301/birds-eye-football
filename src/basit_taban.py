"""
basit_taban.py — "Neden sinir ağı? Daha basit bir yöntem yetmez miydi?" sorusunun ÖLÇÜLMÜŞ yanıtı
================================================================================================

İki alt görev için sinir ağı kullanmayan, makul basit yöntemler; bizimkiyle aynı test karelerinde:

  KALİBRASYON (görüntü → saha)
    ortalama : eğitim karelerindeki elle etiketli homografilerin "tipik" olanı (diğerlerine en yakın) hep kullanılır
    en_yakin : test karesine en çok benzeyen eğitim karesinin homografisi kullanılır (32×18 gri küçük resim, korelasyon)
    Ölçüt    : etiketli saha noktalarının ortalama hatası (m); başarı = < 1 m
  OYUNCU BULMA
    cim_maske: çim yeşili olmayan, insan boyunda bölgeler (HSV maskesi + bağlı bileşenler). Boyut sınırları ve yeşil
               aralığı eğitim karelerinde F1'e göre seçilir. Ölçüt: IoU ≥ 0.5 ile kesinlik ve bulma oranı.
    bizim    : ince ayarlı YOLOv8m (güven ≥ 0.25), aynı eşleştirme

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\basit_taban.py
Çıktı   :  results\\basit_taban.json
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import pitch
from homografi import homografi_hesapla, noktalari_donustur
from keypoint_tahmin import model_yukle, oku, ransac_homografi

PROJE = Path(__file__).resolve().parent.parent
NOKTA, KUTU, KARE = (PROJE / "data" / x for x in ("labels/noktalar", "labels/kutular", "frames"))
GENISLIK = 1280
KISI = {"oyuncu", "kaleci", "hakem"}


def kume(video: str, bolme: dict) -> str:
    if video.startswith("20"):
        return "mac20"
    return "test" if video[:2] in ("11", "12") else bolme[video] if bolme[video] != "test" else "atla"


def nokta_kareleri(bolme):
    for e in sorted(NOKTA.glob("*/*.json")):
        d = json.loads(e.read_text(encoding="utf-8"))
        if d.get("durum") != "etiketli" or len(d["noktalar"]) < 4:
            continue
        img = oku(KARE / e.parent.name / f"{e.stem}.jpg")
        f = GENISLIK / img.shape[1]
        px = np.array([n["px"] for n in d["noktalar"]], float) * f
        s = pitch.NOKTA_KOORD[[n["id"] for n in d["noktalar"]]].astype(float)
        yield {"kume": kume(e.parent.name, bolme), "img": img, "f": f, "px": px, "saha": s, "ad": e.stem}


def hata(H, k) -> float:
    e = np.linalg.norm(noktalari_donustur(H, k["px"]) - k["saha"], axis=1)
    return float(np.mean(e)) if np.isfinite(e).all() else np.inf


def kalibrasyon(bolme) -> dict:
    kk = list(nokta_kareleri(bolme))
    kucuk = lambda i: (lambda g: (g - g.mean()) / (g.std() + 1e-6))(
        cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA).astype(float)).ravel()
    egitim = []
    for k in kk:
        if k["kume"] == "train":
            try:
                egitim.append((homografi_hesapla(k["px"], k["saha"]).H, kucuk(k["img"])))
            except ValueError:
                pass
    # Tipik homografi: görüntünün alt yarısındaki 6 noktayı diğer karelerin homografilerine en yakın götüren
    ref = np.array([[x, y] for x in (200, 640, 1080) for y in (420, 640)], float)
    yer = np.nan_to_num(np.array([noktalari_donustur(H, ref) for H, _ in egitim]), nan=1e3)
    tipik = egitim[int(np.argmin([np.median(np.linalg.norm(yer - y, axis=2)) for y in yer]))][0]
    parmak = np.array([v for _, v in egitim])
    model = model_yukle(str(PROJE / "models" / "unet_kp_gercek_v1.pt"))
    out: dict = {}
    for k in kk:
        if k["kume"] not in ("test", "mac20"):
            continue
        kal = ransac_homografi(model.tahmin(k["img"]))
        bizim = hata(kal.H @ np.diag([1 / k["f"], 1 / k["f"], 1]), k) if kal is not None else np.inf
        yakin = egitim[int(np.argmax(parmak @ kucuk(k["img"])))][0]
        for ad, h in (("ortalama", hata(tipik, k)), ("en_yakin", hata(yakin, k)), ("bizim_unet", bizim)):
            out.setdefault(f"{ad}/{k['kume']}", []).append(h)
    return {a: {"kare": len(h), "medyan_m": float(np.median(h)), "basari_1m": float(np.mean(np.array(h) < 1)),
                "basari_5m": float(np.mean(np.array(h) < 5))} for a, h in out.items()}


def cim_maske(img, h1, h2, s1, en_kucuk):
    """Çimin içindeki yeşil olmayan, dik, insan boyunda bölgeler → kutular (1280 px genişlikte)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yesil = cv2.inRange(hsv, (h1, s1, 30), (h2, 255, 255))
    buyuk = cv2.morphologyEx(yesil, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))       # sahanın bütünü (oyuncular dahil)
    n, et, ist, _ = cv2.connectedComponentsWithStats(buyuk)
    saha = (et == 1 + int(np.argmax(ist[1:, 4]))).astype(np.uint8) * 255 if n > 1 else buyuk
    m = cv2.morphologyEx(cv2.bitwise_and(saha, cv2.bitwise_not(yesil)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((5, 3), np.uint8))
    _, _, ist, _ = cv2.connectedComponentsWithStats(m)
    k = [(x, y, x + w, y + h) for x, y, w, h, a in ist[1:] if en_kucuk <= h <= 200 and 1.0 <= h / w <= 5]
    return np.array(k, float).reshape(-1, 4)


def esle(a, b) -> int:
    if not len(a) or not len(b):
        return 0
    en = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    kes = np.clip(en, 0, None).prod(2)
    alan = lambda q: (q[:, 2:] - q[:, :2]).prod(1)
    i = kes / (alan(a)[:, None] + alan(b)[None] - kes)
    return int((i[linear_sum_assignment(-i)] >= 0.5).sum())


def oyuncu_bulma(bolme) -> dict:
    from ultralytics import YOLO
    kk: dict[str, list] = {}
    for e in sorted(KUTU.glob("*/*.json")):
        d = json.loads(e.read_text(encoding="utf-8"))
        if d.get("durum", "etiketli") != "etiketli":
            continue
        img = oku(KARE / e.parent.name / f"{e.stem}.jpg")
        f = GENISLIK / img.shape[1]
        g = np.array([b["xyxy"] for b in d["kutular"] if b["sinif"] in KISI], float).reshape(-1, 4) * f
        kucuk = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        kk.setdefault(kume(e.parent.name, bolme), []).append((img, f, kucuk, g))

    def skor(kareler, bul):
        t = np.array([(esle(p, g), len(p), len(g)) for p, g in ((bul(x), x[3]) for x in kareler)]).sum(0)
        return {"kare": len(kareler), "kesinlik": float(t[0] / max(t[1], 1)), "bulma": float(t[0] / t[2]),
                "f1": float(2 * t[0] / (t[1] + t[2]))}

    ayar = max(product((25, 32), (85, 95), (30, 60), (15, 22, 30)),
               key=lambda a: skor(kk["train"], lambda x: cim_maske(x[2], *a))["f1"])
    yolo = YOLO(str(PROJE / "models" / "tespit_futbol_v3_1536.pt"))

    def bizim(x):
        r = yolo.predict(x[0], imgsz=1536, conf=0.25, verbose=False)[0].boxes
        kisi = np.array([yolo.names[int(c)] not in ("top", "ball") for c in r.cls], bool)
        return r.xyxy.cpu().numpy().astype(float)[kisi] * x[1]

    return {"secilen_ayar": ayar, **{f"{ad}/{k}": skor(kk[k], f) for k in ("test", "mac20")
                                     for ad, f in (("cim_maske", lambda x: cim_maske(x[2], *ayar)), ("bizim", bizim))}}


def main():
    bolme = json.loads((PROJE / "data" / "bolme.json").read_text(encoding="utf-8"))
    s = {"kalibrasyon": kalibrasyon(bolme), "oyuncu": oyuncu_bulma(bolme)}
    for bolum in s.values():
        for a, v in bolum.items():
            print(a, v if not isinstance(v, dict) else {x: round(y, 3) for x, y in v.items()})
    (PROJE / "results" / "basit_taban.json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
