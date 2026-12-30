"""
egit_rcnn.py — Faster R-CNN'i kendi kutularımızla eğitir (YOLO'nun yerine geçecek aday, bkz. rcnn.py)
====================================================================================================

Veri, bölme ve model seçme ölçütü YOLO eğitimiyle (egit_tespit.py) AYNIDIR:
  * train maçları eğitim; val maçları (02, 10, 19) model seçimi (0.1·mAP50 + 0.9·mAP50-95); test maçlarına dokunulmaz.
Farklar: 8 GB belleğe tam çözünürlükte tek kare sığar → iki karenin gradyanı biriktirilir. Tek kareyle toplu
normalleştirme (BatchNorm) istatistikleri güvenilmez olur → COCO'dan gelen istatistikler dondurulur.

FORMA BOYAMA (--boya): 13 eğitim maçında az sayıda forma vardır; model "sarı = hakem" gibi renkleri ezberler ve yeni bir
maçta o renkte oynayan takımı hakem sanar (val maçı 10'da görüldü). Eğitimde takımların formaları rastgele boyanır
(takım etiketleri: data/labels/takimlar.json); hakem ve kaleci boyanmaz. Böylece renk tek başına ipucu olmaktan çıkar.

Kullanım:  .venv\\Scripts\\python.exe -X utf8 src\\egit_rcnn.py --ad rcnn_v1
Çıktı   :  models\\tespit_<ad>.pt,  results\\logs\\<ad>.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from oyuncu import forma_rengi
from rcnn import SINIFLAR, ag_kur, coz, tensore
from tespit_degerlendir import ap, ap_50_95, gorev, test_kareleri

PROJE = Path(__file__).resolve().parent.parent
COCO = PROJE / "models" / "indirilen" / "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"


def oku(yol) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)


def formalari_boya(img: np.ndarray, takimlar: list[dict], rng: random.Random) -> np.ndarray:
    """
    Her takımı ayrı ayrı %50 olasılıkla rastgele bir renge boyar. Yalnızca takımın forma rengine yakın pikseller değişir
    (gövdelerin medyan rengi); ten, saç ve çim aynı kalır, yoksa model boyamanın izini "oyuncu işareti" diye öğrenir.
    """
    yeni = img.copy()
    for ad in ("A", "B"):
        if rng.random() < 0.5:
            continue
        kutular = [[max(0, int(v)) for v in t["xyxy"]] for t in takimlar if t["takim"] == ad]
        govde = [forma_rengi(img, k) for k in kutular]
        govde = [g for g in govde if g is not None]
        if len(govde) < 3:
            continue
        lab = lambda a: cv2.cvtColor(np.uint8(a), cv2.COLOR_BGR2LAB).astype(np.float32) * [0.5, 1, 1]
        forma = lab([[np.median(govde, 0)]])[0, 0]
        ton, doy, par = rng.uniform(0, 180), rng.choice([0, 60, 140, 200, 240]) + rng.uniform(0, 15), rng.uniform(0.4, 1.3)
        for x1, y1, x2, y2 in kutular:
            h = y2 - y1
            a, b = y1 + int(0.12 * h), y1 + int(0.72 * h)               # gövde ve şort
            p = img[a:b, x1:x2]
            if not p.size:
                continue
            maske = np.linalg.norm(lab(p) - forma, axis=2) < 28
            v = np.clip(cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32) * par + 25, 0, 255)      # gölgeler korunur
            hsv = np.stack([np.full_like(v, ton), np.full_like(v, doy), v], -1).astype(np.uint8)
            yeni[a:b, x1:x2][maske] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[maske]
    return yeni


def ornek(k: dict, rng: random.Random, takimlar: dict | None = None) -> tuple[torch.Tensor, dict]:
    """Kare + kutular, rastgele forma boyama / kırpma / ayna / renk değişimiyle."""
    img = oku(k["goruntu"])
    if takimlar:
        img = formalari_boya(img, takimlar.get(k["goruntu"].stem, []), rng)
    H, W = img.shape[:2]
    b = np.array([q["xyxy"] for q in k["kutular"]], np.float32).reshape(-1, 4)
    b = np.c_[np.minimum(b[:, 0], b[:, 2]), np.minimum(b[:, 1], b[:, 3]), np.maximum(b[:, 0], b[:, 2]), np.maximum(b[:, 1], b[:, 3])]
    s = np.array([SINIFLAR.index(q["sinif"]) + 1 for q in k["kutular"]], np.int64)
    if rng.random() < 0.6:                                              # aynı en-boy oranında kırp = yakınlaştır
        o = rng.uniform(0.55, 1.0)
        w, h = int(W * o), int(H * o)
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        alan = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        c = np.c_[np.clip(b[:, 0] - x, 0, w), np.clip(b[:, 1] - y, 0, h), np.clip(b[:, 2] - x, 0, w), np.clip(b[:, 3] - y, 0, h)]
        kalan = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]) > 0.4 * alan
        img, b, s, W = img[y:y + h, x:x + w], c[kalan], s[kalan], w
    if rng.random() < 0.5:
        img = img[:, ::-1]
        b = np.c_[W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]]
    hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180              # forma renkleri değişsin: rol renge ezberlenmesin
    hsv[..., 1] *= rng.uniform(0.6, 1.4)
    hsv[..., 2] *= rng.uniform(0.7, 1.3)
    img = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2BGR)
    iyi = (b[:, 2] - b[:, 0] >= 2) & (b[:, 3] - b[:, 1] >= 2)
    return tensore(img), {"boxes": torch.from_numpy(b[iyi].astype(np.float32)), "labels": torch.from_numpy(s[iyi])}


@torch.inference_mode()
def degerlendir(ag, kareler) -> dict:
    ag.eval()
    tah = []
    for k in kareler:
        with torch.autocast("cuda"):
            x, g, s = coz(ag([tensore(oku(k["goruntu"])).cuda()])[0], 0.001)
        tah.append([{"xyxy": a, "guven": float(c), "sinif": SINIFLAR[int(i)]} for a, c, i in zip(x, g, s)])
    r = {f"{c}_50": ap(gorev(kareler, tah, c), 0.5) for c in ["kisi"] + SINIFLAR}
    gn = [ap_50_95(gorev(kareler, tah, c)) for c in SINIFLAR]
    r["skor"] = float(0.1 * np.mean([r[f"{c}_50"] for c in SINIFLAR]) + 0.9 * np.mean(gn))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ad", default="rcnn_v1")
    p.add_argument("--epoch", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--biriktir", type=int, default=2)
    p.add_argument("--boya", action="store_true", help="takım formalarını rastgele boya")
    p.add_argument("--adim", type=int, help="yalnızca deneme: bu kadar kareden sonra dur")
    a = p.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    rng = random.Random(0)
    egitim, val = test_kareleri("train"), test_kareleri("val")
    print(f"train {len(egitim)} kare, val {len(val)} kare")
    takimlar = json.loads((PROJE / "data" / "labels" / "takimlar.json").read_text(encoding="utf-8"))["kareler"] if a.boya else None
    ag = ag_kur(COCO).cuda()
    par = [q for q in ag.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=1e-4)
    toplam = a.epoch * len(egitim) // a.biriktir
    cizelge = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / 60) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, i / toplam)))))
    olcek = torch.amp.GradScaler("cuda")
    gunluk, en_iyi, t0, n = [], -1.0, time.time(), 0
    for ep in range(a.epoch):
        ag.train()
        for m in ag.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        ag.transform.min_size, ag.transform.max_size = (864, 972, 1080, 1188), 2112      # rastgele ölçek
        kayip = []
        for k in rng.sample(egitim, len(egitim)):
            x, y = ornek(k, rng, takimlar)
            with torch.autocast("cuda"):
                l = sum(ag([x.cuda()], [{q: v.cuda() for q, v in y.items()}]).values())
            olcek.scale(l / a.biriktir).backward()
            kayip.append(l.item())
            n += 1
            if n % a.biriktir == 0:
                olcek.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(par, 5.0)
                olcek.step(opt); olcek.update(); opt.zero_grad(set_to_none=True); cizelge.step()
            if a.adim and n >= a.adim:
                print(f"{n} kare {time.time() - t0:.0f} sn, kayıp {np.mean(kayip):.3f}, bellek {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
                return
        if ep % 2 == 1 or ep == a.epoch - 1:
            ag.transform.min_size, ag.transform.max_size = (1080,), 1920
            r = degerlendir(ag, val)
            gunluk.append({"epoch": ep + 1, "kayip": float(np.mean(kayip)), **r})
            print(f"{ep + 1:3d} kayıp {np.mean(kayip):.3f} | " + " ".join(f"{q} {v:.3f}" for q, v in r.items())
                  + f" | {time.time() - t0:.0f} sn", flush=True)
            if r["skor"] > en_iyi:
                en_iyi = r["skor"]
                torch.save({"model": {q: v.half() if v.is_floating_point() else v for q, v in ag.state_dict().items()},
                            "siniflar": SINIFLAR, "min_size": 1080, "max_size": 1920, "epoch": ep + 1},
                           PROJE / "models" / f"tespit_{a.ad}.pt")
    (PROJE / "results" / "logs").mkdir(parents=True, exist_ok=True)
    (PROJE / "results" / "logs" / f"{a.ad}.json").write_text(json.dumps(gunluk, indent=1), encoding="utf-8")
    print("en iyi val skoru", round(en_iyi, 4))


if __name__ == "__main__":
    main()
