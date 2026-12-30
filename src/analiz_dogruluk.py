"""
analiz_dogruluk.py — Rapordaki takım ölçülerinin (merkez, en, boy) doğruluğu
============================================================================

Video, kutuları etiketli karenin 4 sn öncesinden 2 sn sonrasına kadar gerçek hatla (iki geçiş) işlenir; o karedeki takım
bloğu GERÇEK blokla karşılaştırılır. Gerçek: elle etiketli kutuların ayak noktası + elle etiketli saha noktalarından
homografi + takım etiketi (data/labels/takimlar.json). Takımı seçilemeyen ('-') oyuncunun 1.5 m yakınındaki tahminler ve
o oyuncu iki taraftan da çıkarılır. Blok yalnızca KADRAJDA görünen oyuncular içindir; kadraj dışı burada ölçülemez.

EN_AZ_OYUNCU baştan 7 seçildi; geliştirme maçlarında 6–8 arası benzer sonuç veriyor. Uç oyunculara daha az duyarlı
ölçüler (uçları atma, 4×std, p10–p90, ortalama mutlak sapma) orada denendi, büyük hataları azaltmadı: onlar ölçüden değil
eksik ya da yanlış takıma yazılmış oyunculardan geliyor.

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\analiz_dogruluk.py [--gelistirme] [--fps 12]
Çıktı   :  results\\analiz_dogruluk.json / analiz_dogruluk_gelistirme.json (fps ≠ 12 ise _fpsN ekli)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import analiz
import pitch
from homografi import homografi_hesapla, noktalari_donustur
from keypoint_tahmin import model_yukle
from sistem import video_isle

PROJE = Path(__file__).resolve().parent.parent
KUTU, NOKTA, VIDEO = PROJE / "data/labels/kutular", PROJE / "data/labels/noktalar", PROJE / "data/raw_videos"


def gercek_noktalar(e: Path, takimlar: list[dict]) -> dict | None:
    d = json.loads((NOKTA / e.parent.name / e.name).read_text(encoding="utf-8"))
    if d.get("durum", "etiketli") != "etiketli" or json.loads(e.read_text(encoding="utf-8")).get("durum", "etiketli") != "etiketli":
        return None
    try:
        H = homografi_hesapla(np.array([p["px"] for p in d["noktalar"]]), pitch.NOKTA_KOORD[[p["id"] for p in d["noktalar"]]]).H
    except (ValueError, IndexError):
        return None
    out = {}
    for ad in ("A", "B", "-"):
        k = np.array([x["xyxy"] for x in takimlar if x["takim"] == ad], float).reshape(-1, 4)
        p = noktalari_donustur(H, np.c_[(k[:, 0] + k[:, 2]) / 2, k[:, 3]]) if len(k) else np.empty((0, 2))
        ic = np.isfinite(p).all(1) & (p > -2).all(1) & (p[:, 0] < 107) & (p[:, 1] < 70)
        out[ad] = np.clip(p[ic], [0, 0], [105, 68])
    return out


def fark(a: dict, b: dict) -> dict:
    return {"merkez": float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])), "en": abs(a["en"] - b["en"]), "boy": abs(a["boy"] - b["boy"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gelistirme", action="store_true")
    ap.add_argument("--fps", type=float, default=12)
    a = ap.parse_args()
    bolme = json.loads((PROJE / "data/bolme.json").read_text(encoding="utf-8"))
    takimlar = json.loads((PROJE / "data/labels/takimlar.json").read_text(encoding="utf-8"))["kareler"]
    model = model_yukle(str(PROJE / "models/unet_kp_gercek_v1.pt"))
    en_az, analiz.EN_AZ_OYUNCU = analiz.EN_AZ_OYUNCU, 3         # hepsi hesaplanır, eşik özetlerken uygulanır
    kareler, haritasiz = [], 0
    for e in sorted(KUTU.glob("*/*.json")):
        if e.stem not in takimlar or (bolme[e.parent.name] in ("train", "val")) != a.gelistirme:
            continue
        g = gercek_noktalar(e, takimlar[e.stem])
        if g is None:
            continue
        t, video = float(e.stem.rsplit("_t", 1)[1]), VIDEO / f"{e.parent.name}.mp4"
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        adim = max(1, round(fps / a.fps))
        hedef = round(t * fps)
        n = min(hedef, round(4 * fps)) // adim
        kayit: list[dict] = []
        video_isle(model, video, None, (hedef - n * adim + 0.01) / fps, (n * adim + 2 * fps) / fps, a.fps,
                   yolo="tespit_futbol_v3_1536.pt", kayit=kayit)
        k = kayit[n]
        if k["kal"] is None:
            haritasiz += 1
            continue
        p = {s: np.array([[o["x"], o["y"]] for o in k["oyuncular"] if o["sinif"] == s]).reshape(-1, 2) for s in analiz.RENKLI}
        if len(g["-"]):
            p = {s: q[np.linalg.norm(q[:, None] - g["-"][None], axis=2).min(1) > 1.5] if len(q) else q for s, q in p.items()}
        p = {s: np.clip(q, [0, 0], [105, 68]) for s, q in p.items()}
        # A/B adı keyfîdir → merkezleri daha yakın olan eşleme
        def uzak(cift):
            return sum(np.linalg.norm(p[s].mean(0) - g[x].mean(0)) if len(p[s]) and len(g[x]) else 50 for s, x in cift)
        cift = min(([("takim_A", "A"), ("takim_B", "B")], [("takim_A", "B"), ("takim_B", "A")]), key=uzak)
        for s, x in cift:
            tb, gb = analiz.blok(p[s]), analiz.blok(g[x])
            if tb and gb:
                kareler.append({"kare": e.stem, "tahmin_n": len(p[s]), "gercek_n": len(g[x]), **fark(tb, gb),
                                "gercek_en": gb["en"], "gercek_boy": gb["boy"],
                                "tahmin": np.round(p[s], 2).tolist(), "gercek": np.round(g[x], 2).tolist()})
        print(f"{e.stem:30s} {len(p['takim_A'])}+{len(p['takim_B'])} / gerçek {len(g['A'])}+{len(g['B'])}", flush=True)
    ozet = {}
    print(f"\n{'en az':>5s} {'n':>4s} {'merkez':>7s} {'en':>6s} {'boy':>6s}   90. yüzdelik")
    for m in range(4, 10):
        s = [q for q in kareler if q["tahmin_n"] >= m]
        if s:
            v = {x: [float(np.median([q[x] for q in s])), float(np.percentile([q[x] for q in s], 90))] for x in ("merkez", "en", "boy")}
            ozet[m] = {"takim_kare": len(s), "kare": len({q["kare"] for q in s}), **v}
            print(f"{m:5d} {len(s):4d} " + " ".join(f"{v[x][0]:6.2f}" for x in v) + "   " + " ".join(f"{v[x][1]:6.2f}" for x in v))
    o = ozet[en_az]
    rapor = {"kare": o["kare"], "takim_kare": o["takim_kare"], "merkez": o["merkez"][0], "en": o["en"][0], "boy": o["boy"][0],
             "merkez_p90": o["merkez"][1], "en_p90": o["en"][1], "boy_p90": o["boy"][1]}
    ad = "analiz_dogruluk" + ("_gelistirme" if a.gelistirme else "") + ("" if a.fps == 12 else f"_fps{a.fps:g}")
    (PROJE / "results" / f"{ad}.json").write_text(json.dumps({"en_az_oyuncu": en_az, "rapor": rapor, "ozet": ozet,
        "haritasiz_kare": haritasiz, "kareler": kareler}, indent=1), encoding="utf-8")
    print("haritasız kare:", haritasiz)


if __name__ == "__main__":
    main()
