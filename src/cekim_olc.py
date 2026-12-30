"""
cekim_olc.py — Haritadaki noktaların SÜREKLİLİĞİ: renk değişimi, kaybolma, atlama (uçtan uca, gerçek hatla)
===========================================================================================================

Aynı video parçasında iki çıktı karşılaştırılır:
  tek geçiş : VideoHatti'nin anlık çıktısı (her kare yalnızca geçmişe bakar)
  iki geçiş : cekim.py'nin çekim düzeyinde düzeltilmiş çıktısı (video çıktısında kullanılan)
Her etiketli karenin 4 sn öncesi ve 3 sn sonrası işlenir.

SÜREKLİLİK (elle etiket gerekmez; ardışık kareler, homografi kesintisiz). Noktalar kimliğe bakılmadan yalnızca saha
konumuna göre eşleştirilir (Macar algoritması, en fazla 1.5 m):
  renk değişimi : eşleşen takım renkli noktalardan rengi farklı olanlar. Üst üste gelen iki rakip burada karışabilir;
                  bu yüzden "yalnız" sütunu 2 m yakınında başka nokta olmayan oyuncuları ayrıca sayar.
  kaybolma      : sonraki karede 1.5 m yakınında eşi olmayan, ama yeri kamerada hâlâ görünen takım renkli noktalar
  çift çizim    : TAHMİN noktalarından (dolgu / son yerinde bekletilen) 3 m yakınında aynı takımdan başka nokta olanlar.
                  Yan yana duran iki oyuncuyu da sayar → üst sınırdır, sürümleri karşılaştırmaya yarar
  sahne atlaması: art arda iki karede eşleşen bütün noktaların medyan kayması > 0.7 m (kamera kaymasının haritadaki izi)
  atlama        : aynı kimlikli noktanın bir karede 1.5 m'den fazla yer değiştirmesi (≥ 18 m/sn: gerçek olamaz)
  rol değişimi  : eşleşen noktalardan rolü (takım / kaleci / hakem / soluk) değişenler
  titreme       : aynı kimlikli noktanın art arda üç karedeki ikinci farkının ortalaması (m)
DOĞRULUK (etiketli karede): doldurulan noktaların uydurma olmadığını ve rengin doğru kaldığını denetler. Gerçek ayak
noktaları sahaya HATTIN KENDİ homografisiyle taşınır (homografi hatası burada ölçülmez, bkz. oyuncu_harita_olc.py):
"gerçek konum" sütunu aynı noktaları ELLE etiketli saha noktalarından kurulan homografiyle ölçer (oyuncu_harita_olc.py gibi).
  bulma, sahte nokta, görünen hakem (3 m içinde eşleşme); takım rengi (kutu IoU ≥ 0.5, data/labels/takimlar.json).

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\cekim_olc.py                (test + maç 20)
           .venv\\Scripts\\python.exe -X utf8 src\\cekim_olc.py --gelistirme   (train + val; ayarlar burada seçildi)
Çıktı   :  results\\cekim.json / cekim_gelistirme.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cekim import CekimKaydi
import pitch
from homografi import homografi_hesapla, noktalari_donustur
from keypoint_tahmin import model_yukle, oku
from sistem import VideoHatti, islenen_fps, olcek_k, video_kareleri
from takim_dogruluk import KUTU, PROJE, TAKIM, VIDEO, YOLO, iou

ONCE_SN, SONRA_SN, ES_M, KAPI_M = 4.0, 3.0, 1.5, 3.0


def _esle(D: np.ndarray, kapi: float) -> dict[int, int]:
    r, c = linear_sum_assignment(np.where(D > kapi, 1e3, D))
    return {i: j for i, j in zip(r, c) if D[i, j] <= kapi}


def _xy(noktalar) -> np.ndarray:
    return np.array([[o["x"], o["y"]] for o in noktalar], float).reshape(-1, 2)


def _gorunur(kare: dict, o: dict, pay: float = 0.03) -> bool:
    (u, v), = noktalari_donustur(np.linalg.inv(kare["H"]), [[o["x"], o["y"]]])
    h, w = kare["boyut"]
    return bool(np.isfinite([u, v]).all() and pay * w < u < (1 - pay) * w and pay * h < v < (1 - pay) * h)


def sureklilik(kareler: list[dict], noktalar: list[list[dict]]) -> dict:
    """kareler: {'kesme','H','yeni','boyut'}; noktalar: kare başına harita noktaları."""
    s: dict[str, int] = defaultdict(int)
    goster = [[o for o in ns if o["sinif"] not in ("hakem", "top")] for ns in noktalar]
    for n in range(len(kareler) - 1):
        sonraki = kareler[n + 1]
        if kareler[n]["H"] is None or sonraki["H"] is None or sonraki["kesme"] or sonraki["yeni"] or not goster[n]:
            continue
        u, v = ([o for o in noktalar[m] if o["sinif"] != "top"] for m in (n, n + 1))
        if u and v:
            for i, j in _esle(np.linalg.norm(_xy(u)[:, None] - _xy(v)[None], axis=2), ES_M).items():
                s["rol_cift"] += 1
                s["rol"] += u[i]["sinif"] != v[j]["sinif"] and not {u[i]["sinif"], v[j]["sinif"]} <= set(TAKIM)
        a, b = goster[n], goster[n + 1]
        kimlik = {o["id"]: o for o in b}
        for o in a:
            if o["id"] in kimlik:
                q = kimlik[o["id"]]
                s["atlama"] += np.hypot(o["x"] - q["x"], o["y"] - q["y"]) > ES_M
        D = np.linalg.norm(_xy(a)[:, None] - _xy(b)[None], axis=2)
        es = _esle(D, ES_M) if b else {}
        s["kare"] += 1
        genis = _esle(D, 5.0) if b else {}
        if len(genis) >= 6:
            s["sahne_atlama"] += np.linalg.norm(np.median([_xy(b)[j] - _xy(a)[i] for i, j in genis.items()], axis=0)) > 0.7
        ic = np.linalg.norm(_xy(a)[:, None] - _xy(a)[None], axis=2)
        for i, o in enumerate(a):
            s["cift_cizim"] += bool(o.get("dolgu")) and any(
                j != i and ic[i, j] < 3 and a[j]["sinif"] == o["sinif"] for j in range(len(a)))
        for i, o in enumerate(a):
            if o["sinif"] not in TAKIM:
                continue
            s["nokta"] += 1
            if i not in es:
                s["kaybolma"] += _gorunur(sonraki, o)
            elif b[es[i]]["sinif"] in TAKIM:
                farkli = b[es[i]]["sinif"] != o["sinif"]
                s["cift"] += 1
                s["renk"] += farkli
                if (D[i] < 2).sum() == 1 and (D[:, es[i]] < 2).sum() == 1:
                    s["yalniz_cift"] += 1
                    s["yalniz_renk"] += farkli
    s = {k: int(v) for k, v in s.items()}
    yer = [{o["id"]: np.array([o["x"], o["y"]]) for o in ns if o["sinif"] != "top"} for ns in noktalar]
    fark = [float(np.linalg.norm(a[i] - 2 * b[i] + c[i])) for a, b, c in zip(yer, yer[1:], yer[2:]) for i in a if i in b and i in c]
    return s | {"titreme_n": len(fark), "titreme_toplam": sum(fark)}


def etiket_homografisi(e: Path) -> np.ndarray | None:
    """Karenin elle etiketli saha noktalarından homografi (etiketli karenin piksellerinden sahaya); yoksa None."""
    yol = PROJE / "data" / "labels" / "noktalar" / e.parent.name / e.name
    d = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {"durum": "yok"}
    if d.get("durum", "etiketli") != "etiketli":
        return None
    try:
        return homografi_hesapla(np.array([p["px"] for p in d["noktalar"]]), pitch.NOKTA_KOORD[[p["id"] for p in d["noktalar"]]]).H
    except (ValueError, IndexError):
        return None


def dogruluk(kare: dict, noktalar: list[dict], kisiler: list[tuple], gercek: list[tuple]) -> dict:
    """kisiler: [(kutu, etiket)] sistemin kutuları; gercek: [(kutu, 'A'|'B'|'-'|'hakem'|'kaleci')]"""
    G = np.array([k for k, _ in gercek], float)
    p = noktalari_donustur(kare["H"], np.c_[(G[:, 0] + G[:, 2]) / 2, G[:, 3]])
    ic = np.isfinite(p).all(1) & (p[:, 0] > -2) & (p[:, 0] < 107) & (p[:, 1] > -2) & (p[:, 1] < 70)
    rol, p = [r for (_, r), i in zip(gercek, ic) if i], p[ic]
    a = [o for o in noktalar if o["sinif"] not in ("hakem", "top")]
    D = np.linalg.norm(_xy(a)[:, None] - p[None], axis=2)
    es = _esle(D, KAPI_M) if len(a) and len(p) else {}
    s = {"gercek": sum(r != "hakem" for r in rol), "hakem_n": sum(r == "hakem" for r in rol), "cizilen": len(a),
         "bulunan": sum(rol[j] != "hakem" for j in es.values()), "hakem": sum(rol[j] == "hakem" for j in es.values()),
         "sahte": len(a) - len(es), "hata": [float(D[i, j]) for i, j in es.items() if rol[j] != "hakem"], "renkli": 0, "dogru": 0}
    tk = [(k, r) for k, r in gercek if r in ("A", "B")]
    if kisiler and tk:
        M = iou(np.array([k for k, _ in kisiler], float), np.array([k for k, _ in tk], float))
        ok = [(kisiler[i][1] == "takim_A") == (tk[j][1] == "A") for i, j in zip(*linear_sum_assignment(-M))
              if M[i, j] >= 0.5 and kisiler[i][1] in TAKIM]
        s["renkli"], s["dogru"] = len(ok), max(sum(ok), len(ok) - sum(ok))
    return s


def parcayi_isle(model, e: Path, takimlar: list[dict], dedektor: str = YOLO, kendi_izleyici: bool | None = None) -> dict:
    video = VIDEO / f"{e.parent.name}.mp4"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    adim = max(1, round(fps / 12))
    hedef = round(float(e.stem.rsplit("_t", 1)[1]) * fps)
    bas = max(0, hedef - adim * round(ONCE_SN * fps / adim))
    K = (hedef - bas) // adim
    n = K + round(SONRA_SN * fps / adim)
    k = olcek_k(video, 12)
    hat, kayit = VideoHatti(model, dedektor, fps=12.0 * k, kendi_izleyici=kendi_izleyici), CekimKaydi(islenen_fps(video, 12), k)
    kareler, tek, kisi, hizali = [], [], {}, False
    ref = oku(PROJE / "data" / "frames" / e.parent.name / f"{e.stem}.jpg")
    for i, (img, kesme, _) in enumerate(video_kareleri(video, (bas + 0.01) / fps, (adim * n + 1.5) / fps, 12)):
        kal, tes, oyuncular = hat.isle(img, kesme)
        kareler.append({"kesme": kesme, "H": None if kal is None else kal.H, "yeni": hat.filtre.yeniden_kuruldu,
                        "boyut": img.shape[:2]})
        tek.append([{q: o[q] for q in ("x", "y", "sinif", "id")} for o in oyuncular])
        if i == K:
            kisi["tek"] = [(t.kutu, t.sinif) for t in tes if t.sinif != "top"]
            f = [cv2.resize(x, (320, 180)).astype(float) for x in (img, ref)]
            hizali = kal is not None and np.abs(f[0] - f[1]).mean() < 20
        kayit.ekle(kesme, kal, hat.filtre.yeniden_kuruldu, tes, oyuncular)
    iki = kayit.bitir()
    out = {"tek": sureklilik(kareler, tek), "iki": sureklilik(kareler, iki)}
    if hizali:
        kisi["iki"] = [(t.kutu, t.sinif) for t in kayit.kareler[K]["tes"] if t.sinif != "top"]
        o = kareler[K]["boyut"][1] / ref.shape[1]
        kutular = json.loads(e.read_text(encoding="utf-8"))["kutular"]
        gercek = [(np.array(x["xyxy"]) * o, x["takim"]) for x in takimlar]
        gercek += [(np.array(b["xyxy"]) * o, b["sinif"]) for b in kutular if b["sinif"] in ("hakem", "kaleci")]
        if gercek:
            for ad, ns in (("tek", tek[K]), ("iki", iki[K])):
                out[ad] |= dogruluk(kareler[K], ns, kisi[ad], gercek)
                if (H := etiket_homografisi(e)) is not None:
                    out[ad]["hata_gercek"] = dogruluk({"H": H}, ns, [], [(k / o, r) for k, r in gercek])["hata"]
    return out


def ozetle(satirlar: list[dict]) -> dict:
    t: dict[str, int] = defaultdict(int)
    for s in satirlar:
        for a, v in s.items():
            if not a.startswith("hata"):
                t[a] += v
    hata = [x for s in satirlar for x in s.get("hata", [])]
    hata_g = [x for s in satirlar for x in s.get("hata_gercek", [])]
    oran = lambda a, b: t[a] / max(t[b], 1)
    return {"sayilar": dict(t), "renk_100": 100 * oran("renk", "cift"), "yalniz_renk_100": 100 * oran("yalniz_renk", "yalniz_cift"),
            "kaybolma_100": 100 * oran("kaybolma", "nokta"), "atlama_100": 100 * oran("atlama", "nokta"),
            "cift_cizim_100": 100 * oran("cift_cizim", "nokta"),
            "bulma": oran("bulunan", "gercek"), "sahte": oran("sahte", "cizilen"), "hakem": oran("hakem", "hakem_n"),
            "takim_dogruluk": oran("dogru", "renkli"), "konum_medyan_m": float(np.median(hata)) if hata else None,
            "konum_p90_m": float(np.percentile(hata, 90)) if hata else None,
            "rol_100": 100 * oran("rol", "rol_cift"), "titreme_m": oran("titreme_toplam", "titreme_n"),
            "gercek_konum_medyan_m": float(np.median(hata_g)) if hata_g else None,
            "gercek_konum_p90_m": float(np.percentile(hata_g, 90)) if hata_g else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gelistirme", action="store_true", help="train + val maçları")
    ap.add_argument("--dedektor", default=YOLO, help="models\\ içindeki tespit modeli")
    ap.add_argument("--kendi-izleyici", action="store_true", help="YOLO ile de kendi ByteTrack'imiz (izleyici.py) kullanılsın")
    ap.add_argument("--ek", default="", help="çıktı dosyası adına ek")
    args = ap.parse_args()
    bolme = json.loads((PROJE / "data" / "bolme.json").read_text(encoding="utf-8"))
    takimlar = json.loads((PROJE / "data" / "labels" / "takimlar.json").read_text(encoding="utf-8"))["kareler"]
    model = model_yukle(str(PROJE / "models" / "unet_kp_gercek_v1.pt"))
    kareler, grup = {}, defaultdict(list)
    for e in sorted(KUTU.glob("*/*.json")):
        kume = "mac20" if e.parent.name == "20_deneme" else bolme[e.parent.name]
        if e.stem not in takimlar or (kume in ("train", "val")) != args.gelistirme:
            continue
        kareler[e.stem] = s = parcayi_isle(model, e, takimlar[e.stem], args.dedektor, args.kendi_izleyici or None)
        for ad, x in s.items():
            grup[ad, kume].append(x)
            grup[ad, "hepsi"].append(x)
        print(e.stem, {ad: [x.get(q, 0) for q in ("renk", "yalniz_renk", "kaybolma", "atlama")] for ad, x in s.items()}, flush=True)
    ozet = {}
    print(f"\n{'':4s}{'küme':6s} {'parça':>5s} {'renk/100':>9s} {'yalnız/100':>11s} {'kaybolma/100':>13s} {'atlama':>7s} {'çift/100':>8s} {'sahne':>6s} "
          f"{'bulma':>6s} {'sahte':>6s} {'hakem':>6s} {'takım rengi':>16s} {'konum med/p90':>14s} {'gerçek konum':>14s} {'rol/100':>8s} {'titreme':>8s}")
    for (ad, kume), x in sorted(grup.items(), key=lambda g: (g[0][1], g[0][0] == "iki")):
        ozet[f"{ad}/{kume}"] = o = {"parca": len(x), **ozetle(x)}
        t = defaultdict(int, o["sayilar"])
        print(f"{ad:4s}{kume:6s} {len(x):5d} {o['renk_100']:9.3f} {o['yalniz_renk_100']:11.3f} {o['kaybolma_100']:13.2f} {t['atlama']:7d} {o['cift_cizim_100']:8.2f} {t['sahne_atlama']:6d} "
              f"{o['bulma']:6.1%} {o['sahte']:6.1%} {t['hakem']:3d}/{t['hakem_n']:<2d} {o['takim_dogruluk']:7.1%} ({t['renkli'] - t['dogru']}/{t['renkli']}) "
              f"{o['konum_medyan_m'] or 0:6.2f} / {o['konum_p90_m'] or 0:.2f} "
              f"{o['gercek_konum_medyan_m'] or 0:6.2f} / {o['gercek_konum_p90_m'] or 0:.2f} {o['rol_100']:8.3f} {o['titreme_m']:8.3f}")
    ad = ("cekim_gelistirme" if args.gelistirme else "cekim") + args.ek + ".json"
    (PROJE / "results" / ad).write_text(json.dumps({"ozet": ozet, "parcalar": kareler}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
