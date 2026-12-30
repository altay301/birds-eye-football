"""
takim_dogruluk.py — Videoda takım rengi DOĞRULUĞU (gerçek takım etiketlerine karşı, uçtan uca)
==============================================================================================

takim_tutarlilik.py yalnızca etiketin DEĞİŞİP değişmediğini ölçer; hep yanlış kalan renk orada kusursuz görünür.
Bu betik doğruluğu ölçer:
  * Kutuları etiketli her kareden 4 sn önce video başlatılır ve o kareye kadar gerçek hatla işlenir.
  * Gerçek: data/labels/takimlar.json, her oyuncu kutusunun takımı (A/B). Etiketler oyuncu kırpıntılarına
    bakılarak, sistemin tahmini görülmeden verildi; iki takımın iç içe geçtiği ya da seçilemeyen kutular '-'.
  * Son karede sistemin kutuları gerçek kutularla eşleştirilir (Macar algoritması, IoU ≥ 0.5).
  * Takım adı (A/B) keyfidir: kare başına iki eşlemeden iyisi alınır.
  * Aynı tespit ve kimlikler iki yönteme verilir: eski (tek ortalama renk + oylama) ve yeni (FormaModeli).
Homografisi kurulamayan kareler sayılmaz (haritada oyuncu yoktur).

Ölçütler
  doğruluk : takım rengiyle gösterilen oyunculardan doğru takımda olanlar
  renksiz  : bulunan oyunculardan takım rengi almayanlar (hakem/kaleci/diğer/kararsız). Doğruluğun oyuncuyu
             renksiz bırakarak şişirilmediğini gösterir.
  takım renginde hakem/kaleci : gerçek hakem ve kalecilerden yanlışlıkla takım rengi alanlar

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\takim_dogruluk.py                (test + maç 20)
           .venv\\Scripts\\python.exe -X utf8 src\\takim_dogruluk.py --gelistirme   (train + val; ayarlar burada seçildi)
Çıktı   :  results\\takim_dogruluk.json / takim_dogruluk_gelistirme.json
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from keypoint_tahmin import model_yukle, oku
from sistem import VideoHatti, olcek_k, video_kareleri
from takip import TakimAtayici

PROJE = Path(__file__).resolve().parent.parent
KUTU, VIDEO = PROJE / "data" / "labels" / "kutular", PROJE / "data" / "raw_videos"
YOLO, ISINMA_SN, TAKIM = "tespit_futbol_v3_1536.pt", 4.0, ("takim_A", "takim_B")


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    en = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    kes = np.clip(en, 0, None).prod(2)
    alan = lambda q: (q[:, 2:] - q[:, :2]).prod(1)
    return kes / (alan(a)[:, None] + alan(b)[None] - kes)


def skorla(tahmin: list[tuple], gercek: list[tuple]) -> dict:
    """tahmin: [(kutu, etiket)], gercek: [(kutu, 'A' | 'B' | 'hakem' | 'kaleci')]"""
    m = iou(np.array([k for k, _ in tahmin], float), np.array([k for k, _ in gercek], float))
    es = [(tahmin[i][1], gercek[j][1]) for i, j in zip(*linear_sum_assignment(-m)) if m[i, j] >= 0.5]
    oy = [(e, g) for e, g in es if g in "AB"]
    renkli = [(e == "takim_A") == (g == "A") for e, g in oy if e in TAKIM]
    say = lambda rol: [sum(g == rol and e in TAKIM for e, g in es), sum(g == rol for _, g in es)]
    return {"dogru": max(sum(renkli), len(renkli) - sum(renkli)), "renkli": len(renkli), "bulunan": len(oy),
            "gercek": sum(g in "AB" for _, g in gercek), "hakem": say("hakem"), "kaleci": say("kaleci")}


def kareyi_isle(model, e: Path, takimlar: list[dict]) -> dict | None:
    video = VIDEO / f"{e.parent.name}.mp4"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    adim = max(1, round(fps / 12))
    hedef = round(float(e.stem.rsplit("_t", 1)[1]) * fps)
    bas = max(0, hedef - adim * round(ISINMA_SN * fps / adim))
    n = (hedef - bas) // adim
    k = olcek_k(video, 12)
    hat, eski = VideoHatti(model, YOLO, fps=12.0 * k), TakimAtayici(k=k, forma=False)
    son: dict[str, list] = {}
    yeni_ata = hat.takim.ata

    def ikisini_ata(tespitler):                 # aynı tespit + kimlik iki yönteme de verilir
        kopya = [copy.copy(t) for t in tespitler]
        for t in kopya:
            t.ek = dict(t.ek)
        eski.ata(kopya)
        yeni_ata(tespitler)
        for ad, ts in (("eski", kopya), ("yeni", tespitler)):
            son[ad] = [(t.kutu, t.sinif) for t in ts if t.sinif != "top"]

    hat.takim.ata = ikisini_ata
    img = None
    for img, kesme, _ in video_kareleri(video, (bas + 0.01) / fps, (adim * n + 1.5) / fps, 12):
        if kesme:
            eski.sifirla()
        son.clear()
        hat.isle(img, kesme)
    ref = oku(PROJE / "data" / "frames" / e.parent.name / f"{e.stem}.jpg")
    kucuk = [cv2.resize(x, (320, 180)).astype(float) for x in (img, ref)]
    if not son.get("yeni") or np.abs(kucuk[0] - kucuk[1]).mean() > 20:      # homografi yok / kare hizalanmadı
        return None
    f = img.shape[1] / ref.shape[1]
    kutular = json.loads(e.read_text(encoding="utf-8"))["kutular"]
    gercek = [(np.array(x["xyxy"]) * f, x["takim"]) for x in takimlar if x["takim"] != "-"]
    gercek += [(np.array(b["xyxy"]) * f, b["sinif"]) for b in kutular if b["sinif"] in ("hakem", "kaleci")]
    return {ad: skorla(s, gercek) for ad, s in son.items()} if gercek else None


def wilson(d: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, q = d / n, z * z / n
    orta, yari = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return float(orta - yari), float(orta + yari)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gelistirme", action="store_true", help="train + val maçları")
    args = ap.parse_args()
    bolme = json.loads((PROJE / "data" / "bolme.json").read_text(encoding="utf-8"))
    takimlar = json.loads((PROJE / "data" / "labels" / "takimlar.json").read_text(encoding="utf-8"))["kareler"]
    model = model_yukle(str(PROJE / "models" / "unet_kp_gercek_v1.pt"))
    kareler, atlanan, toplam = {}, [], defaultdict(list)
    for e in sorted(KUTU.glob("*/*.json")):
        kume = "mac20" if e.parent.name == "20_deneme" else bolme[e.parent.name]
        if e.stem not in takimlar or (kume in ("train", "val")) != args.gelistirme:
            continue
        s = kareyi_isle(model, e, takimlar[e.stem])
        if s is None:
            atlanan.append(e.stem)
            continue
        kareler[e.stem] = s
        for ad, x in s.items():
            toplam[ad, kume].append(x)
            toplam[ad, "hepsi"].append(x)
        print(f"{e.stem:30s} eski {s['eski']['dogru']}/{s['eski']['renkli']}  yeni {s['yeni']['dogru']}/{s['yeni']['renkli']}"
              f"  bulunan {s['yeni']['bulunan']}", flush=True)
    ozet = {}
    print(f"\n{'yöntem':7s} {'küme':6s} {'kare':>4s} {'doğruluk':>9s} {'%95 GA':>15s} {'yanlış':>7s} {'renksiz':>8s} {'hakem':>7s} {'kaleci':>7s}")
    for (ad, kume), x in toplam.items():
        t = lambda a: sum(y[a] for y in x)
        d, r, b = t("dogru"), t("renkli"), t("bulunan")
        rol = {a: [sum(y[a][i] for y in x) for i in (0, 1)] for a in ("hakem", "kaleci")}
        ga = wilson(d, r)
        ozet[f"{ad}/{kume}"] = {"kare": len(x), "dogruluk": d / r, "wilson95": ga, "dogru": d, "renkli": r,
                                "renksiz": (b - r) / b, "bulunan": b, "gercek": t("gercek"),
                                "takim_renginde_hakem": rol["hakem"], "takim_renginde_kaleci": rol["kaleci"]}
        print(f"{ad:7s} {kume:6s} {len(x):4d} {d / r:9.1%} {ga[0]:7.1%}–{ga[1]:6.1%} {r - d:3d}/{r:<4d} {(b - r) / b:7.1%} "
              f"{rol['hakem'][0]:3d}/{rol['hakem'][1]:<3d} {rol['kaleci'][0]:3d}/{rol['kaleci'][1]:<3d}")
    print("sayılmayan kare:", len(atlanan))
    ad = "takim_dogruluk_gelistirme.json" if args.gelistirme else "takim_dogruluk.json"
    (PROJE / "results" / ad).write_text(json.dumps({"ozet": ozet, "kareler": kareler, "sayilmayan": atlanan},
                                                   indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
