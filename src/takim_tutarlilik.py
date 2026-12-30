"""
takim_tutarlilik.py — Videoda rol / takım etiketinin kareden kareye kararlılığını ölçer
=====================================================================================

Gözlem (kullanıcı): aynı oyuncu ardışık karelerde farklı takım renginde görünüyor; kaleci ve hakem
bazen sarı, bazen siyah ("diğer"); hakem haritaya giriyor.

Ölçütler (aynı kareler, aynı tespitler ve aynı takip kimlikleri; sadece TakimAtayici farklı):
    değişim / 100 iz-karesi : bir izin haritada gösterilen etiketi (takim_A, takim_B, kaleci, hakem, diger)
                              ardışık iki görünüşü arasında kaç kez değişiyor
    haritada takım dışı     : haritada GÖRÜNEN noktaların yüzde kaçı takım dışı (kaleci hariç):
                              "diger" (siyah) — önceki sürümde gizli değildi
    gizlenen iz-kare oranı  : hakem + diger olarak haritadan gizlenen iz-karelerinin oranı

    görünen değişim / 100   : İZLEYİCİNİN GÖRDÜĞÜ takım rengi değişimi: ardışık karelerde aynı yerdeki nokta
                              (saha konumuna göre eşleştirilir) renk değiştiriyor mu — kimlikten bağımsız,
                              kimlik değişiminden doğan renk değişimini de sayar (bkz. gorunen_degisim)

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\takim_tutarlilik.py
Çıktı   :  results\\takim_tutarlilik_devir.json (önceki ölçüm results\\takim_tutarlilik.json'da duruyor)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from keypoint_tahmin import model_yukle
from sistem import VideoHatti, video_kareleri

PROJE = Path(__file__).resolve().parent.parent
VIDEO = PROJE / "data" / "raw_videos"
KLIPLER = [("12_gxsTs2qtV8A", 60, 40), ("11_gsDyRUL4KX0", 90, 40), ("04_UDsByIrG9GE", 120, 40)]   # test maçları
YOLO = "tespit_futbol_v3_1536.pt"


RENKLI = ("takim_A", "takim_B")


def gorunen_degisim(onceki: list[dict], simdiki: list[dict], esik_m: float = 1.0) -> tuple[int, int]:
    """
    İZLEYİCİNİN GÖRDÜĞÜ takım rengi değişimi (kimlikten bağımsız). Ardışık iki karede haritada takım
    renginde çizilen noktalar saha konumuna göre bire bir eşleştirilir (Macar algoritması, en fazla
    'esik_m' metre); eşleşen çiftlerde takım farklıysa bir değişim sayılır.
    Kimlik başına ölçüm (degisim_100), izleyici oyuncuyu kaybedip YENİ kimlik verdiğinde oluşan renk
    değişimini göremez; bu ölçüt görür. Döner: (değişim, eşleşen çift).
    """
    a = [o for o in onceki if o["sinif"] in RENKLI]
    b = [o for o in simdiki if o["sinif"] in RENKLI]
    if not a or not b:
        return 0, 0
    d = np.linalg.norm(np.array([[o["x"], o["y"]] for o in a])[:, None]
                       - np.array([[o["x"], o["y"]] for o in b])[None], axis=2)
    r, c = linear_sum_assignment(d)
    ok = d[r, c] <= esik_m
    return int(sum(a[i]["sinif"] != b[j]["sinif"] for i, j in zip(r[ok], c[ok]))), int(ok.sum())


def olc(model, ad, bas, sure, kararli: bool, kimlik_esle: bool = True) -> dict:
    hat = VideoHatti(model, YOLO, yumusat=True, kararli_takim=kararli, kimlik_esle=kimlik_esle)
    son = {}                                     # iz → son gösterilen etiket
    degisim = goruntu = gizli = diger_gorunen = 0
    g_degisim = g_cift = 0
    onceki = None
    for img, kesme, _ in video_kareleri(VIDEO / f"{ad}.mp4", bas, sure):
        if kesme:
            son.clear()
            onceki = None
        kal, _, oyuncular = hat.isle(img, kesme)
        if kal is None:
            onceki = None
            continue
        if onceki is not None:
            dg, n = gorunen_degisim(onceki, oyuncular)
            g_degisim, g_cift = g_degisim + dg, g_cift + n
        onceki = oyuncular
        for o in oyuncular:
            if o["sinif"] == "top" or o.get("id") is None:
                continue
            goruntu += 1
            etiket = o["sinif"]
            if o["id"] in son and son[o["id"]] != etiket:
                degisim += 1
            son[o["id"]] = etiket
            if etiket in ("hakem", "diger") and kararli:
                gizli += 1
            elif etiket in ("hakem",):
                gizli += 1
            elif etiket == "diger":
                diger_gorunen += 1               # önceki sürümde "diger" haritada siyah görünüyordu
    return {"iz_kare": goruntu, "degisim_100": 100 * degisim / max(goruntu, 1),
            "gorunen_degisim_100": 100 * g_degisim / max(g_cift, 1), "gorunen_cift": g_cift,
            "kimlik_devri": hat.esleyici.devir if hat.esleyici else 0,
            "haritada_diger_orani": diger_gorunen / max(goruntu, 1), "gizlenen_orani": gizli / max(goruntu, 1)}


def main():
    model = model_yukle(str(PROJE / "models" / "unet_kp_gercek_v1.pt"))
    sonuc = {}
    print(f"{'klip':22s} {'yöntem':16s} {'iz-kare':>8s} {'değişim/100':>12s} {'görünen/100':>12s} "
          f"{'devir':>6s} {'haritada siyah':>15s} {'gizlenen':>9s}")
    # kare: kare başına karar · iz: iz düzeyinde oylama · iz+devir: + kimlik devri ve yeni ize gecikmeli renk
    for ad, bas, sure in KLIPLER:
        for kararli, esle, isim in ((False, False, "kare"), (True, False, "iz"), (True, True, "iz+devir")):
            s = olc(model, ad, bas, sure, kararli, esle)
            sonuc[f"{ad}@{bas}s/{isim}"] = s
            print(f"{ad:22s} {isim:16s} {s['iz_kare']:8d} {s['degisim_100']:12.2f} "
                  f"{s['gorunen_degisim_100']:12.2f} {s['kimlik_devri']:6d} "
                  f"{s['haritada_diger_orani']:14.1%} {s['gizlenen_orani']:9.1%}")
    (PROJE / "results" / "takim_tutarlilik_devir.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
