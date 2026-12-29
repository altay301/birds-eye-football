"""
readme_gorsel.py — README'deki demo görselini (GIF + PNG) üretir.

MAÇ SEÇİMİ: varsayılan maç 20 (Manchester United – Manchester City). Bu maç geliştirme bittikten sonra
eklendi, eğitimde ve ayar seçiminde HİÇ kullanılmadı; yani görsel, modelin görmediği bir maçtaki davranışı
gösterir. README'deki doğruluk sayıları zaten bütün test karelerinden ölçülüyor; görsel yalnızca örnek.

PENCERE SEÇİMİ (otomatik, --bas verilmezse): video saniyede 'tarama_fps' kare taranır; her karede saha
noktaları + RANSAC homografisi bulunabildi mi diye bakılır. Sahne kesmesi içermeyen 'sure' saniyelik
pencerelerden homografinin en sık bulunduğu seçilir (eşitlikte en erken olan). Seçim ÖLÇÜLEN DOĞRULUĞA
göre değil, yalnızca "ana kamera mı" ölçütüne göre yapılır.

TELİF: yayın görüntüsü varsayılan olarak görsele KONMAZ (README'de "kareler dağıtılmaz" diyoruz);
yalnızca kuş bakışı harita yazılır. --yan-yana yayın karesini de ekler (sadece kendi kullanımın için).

Kullanım (Windows, proje klasöründe):
    .venv\\Scripts\\python.exe -X utf8 src\\readme_gorsel.py
    .venv\\Scripts\\python.exe -X utf8 src\\readme_gorsel.py --bas 62 --sure 8
Çıktı: docs/images/demo.gif ve docs/images/demo.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import sistem
from keypoint_tahmin import model_yukle, ransac_homografi

PROJE = Path(__file__).resolve().parent.parent
CIKTI = PROJE / "docs" / "images"


def pencere_sec(model, video: Path, sure: float, tarama_fps: float = 2.0) -> tuple[float, dict]:
    """Ana kameranın 'sure' saniye kesintisiz göründüğü, sahne kesmesi olmayan pencerenin başlangıcı."""
    ornekler = []                                  # (saniye, homografi_var, sahne_kesmesi)
    for i, (img, kesme, bilgi) in enumerate(sistem.video_kareleri(video, 0, None, tarama_fps)):
        t = i * bilgi["adim"] / bilgi["fps"]
        ornekler.append((t, ransac_homografi(model.tahmin(img)) is not None, bool(kesme)))
        if i % 50 == 0:
            print(f"\rtaranıyor: {t:5.0f} sn", end="", flush=True)
    print()
    if not ornekler:
        raise ValueError(f"Video okunamadı: {video}")
    t = np.array([o[0] for o in ornekler])
    var = np.array([o[1] for o in ornekler], float)
    kesme = np.array([o[2] for o in ornekler])
    en_iyi, en_iyi_oran = None, -1.0
    for j, bas in enumerate(t):
        icinde = (t >= bas) & (t < bas + sure)
        if t[-1] < bas + sure - 1e-6:
            break
        if kesme[icinde][1:].any():                # pencere içinde kamera değişiyor
            continue
        oran = var[icinde].mean()
        if oran > en_iyi_oran + 1e-9:
            en_iyi, en_iyi_oran = float(bas), float(oran)
    if en_iyi is None:
        raise ValueError(f"Sahne kesmesi olmayan {sure:.0f} sn'lik bir pencere bulunamadı.")
    return en_iyi, {"oran": en_iyi_oran, "taranan_kare": len(ornekler), "video_sn": float(t[-1])}


def kareleri_uret(model, video: Path, bas: float, sure: float, yolo: str, yan_yana: bool,
                  hedef_fps: float = 12) -> tuple[list[np.ndarray], float]:
    """Pencereyi gerçek video hattından geçirir; harita (ya da görüntü + harita) karelerini döndürür."""
    hat = sistem.VideoHatti(model, yolo, fps=12.0 * sistem.olcek_k(video, hedef_fps))
    kareler = []
    for img, kesme, _ in sistem.video_kareleri(video, bas, sure, hedef_fps):
        kal, tespitler, oyuncular = hat.isle(img, kesme)
        if kal is None:
            continue
        birlesik = sistem.video_karesi_ciz(img, kal, tespitler, oyuncular)
        kareler.append(birlesik if yan_yana else birlesik[:, img.shape[1] + sistem.ARA:])
    return kareler, sistem.islenen_fps(video, hedef_fps)


def gif_yaz(kareler: list[np.ndarray], yol: Path, fps: float, genislik: int) -> None:
    olcek = genislik / kareler[0].shape[1]
    boyut = (genislik, int(round(kareler[0].shape[0] * olcek)))
    resimler = [Image.fromarray(cv2.cvtColor(cv2.resize(k, boyut, interpolation=cv2.INTER_AREA),
                                             cv2.COLOR_BGR2RGB)) for k in kareler]
    # Tek ortak palet: saha yeşili kareden kareye titremesin
    palet = resimler[len(resimler) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    resimler = [r.quantize(palette=palet, dither=Image.Dither.NONE) for r in resimler]
    resimler[0].save(yol, save_all=True, append_images=resimler[1:], duration=round(1000 / fps), loop=0,
                     optimize=True)


def main():
    ap = argparse.ArgumentParser(description="README demo görseli (kuş bakışı harita GIF + PNG)")
    ap.add_argument("--video", default=str(PROJE / "data" / "raw_videos" / "20_deneme.mp4"),
                    help="maç özeti (varsayılan: maç 20, eğitimde görülmemiş bağımsız test maçı)")
    ap.add_argument("--model", default=str(PROJE / "models" / "unet_kp_gercek_v1.pt"))
    ap.add_argument("--yolo", default=str(PROJE / "models" / "tespit_futbol_v3_1536.pt"))
    ap.add_argument("--bas", type=float, default=None, help="başlangıç saniyesi (verilmezse otomatik seçilir)")
    ap.add_argument("--sure", type=float, default=8.0, help="görsel kaç saniye olsun")
    ap.add_argument("--genislik", type=int, default=720, help="GIF genişliği (piksel)")
    ap.add_argument("--yan-yana", action="store_true",
                    help="yayın karesini de ekle (telif: README'ye koyma, sadece kendi kullanımın için)")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video yok: {video}")
    yolo = args.yolo if Path(args.yolo).exists() else "yolov8m.pt"
    if yolo != args.yolo:
        print(f"Uyarı: {args.yolo} yok, hazır COCO modeli kullanılıyor ({yolo}).")
    model = model_yukle(args.model)

    bilgi = {}
    bas = args.bas
    if bas is None:
        bas, bilgi = pencere_sec(model, video, args.sure)
        print(f"Seçilen pencere: {bas:.1f}–{bas + args.sure:.1f} sn (ana kamera oranı {bilgi['oran']:.0%})")

    kareler, fps = kareleri_uret(model, video, bas, args.sure, yolo, args.yan_yana)
    if not kareler:
        raise SystemExit("Bu pencerede harita çıkmadı; --bas ile başka bir başlangıç dene.")
    CIKTI.mkdir(parents=True, exist_ok=True)
    ek = "_yan_yana" if args.yan_yana else ""
    gif, png = CIKTI / f"demo{ek}.gif", CIKTI / f"demo{ek}.png"
    gif_yaz(kareler, gif, fps, args.genislik)
    cv2.imwrite(str(png), kareler[len(kareler) // 2])
    (CIKTI / f"demo{ek}.json").write_text(json.dumps({
        "video": video.name, "bas_sn": round(bas, 2), "sure_sn": args.sure, "kare": len(kareler),
        "fps": round(fps, 2), "saha_modeli": Path(args.model).name, "oyuncu_modeli": Path(yolo).name,
        "otomatik_secim": bilgi}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(kareler)} kare → {gif} ({gif.stat().st_size / 1e6:.1f} MB), {png}")


if __name__ == "__main__":
    main()
