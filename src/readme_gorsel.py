"""
readme_gorsel.py — README'deki demo görselini (GIF + PNG) üretir.

MAÇ SEÇİMİ: varsayılan maç 20 (Manchester United – Manchester City). Bu maç geliştirme bittikten sonra
eklendi, eğitimde ve ayar seçiminde HİÇ kullanılmadı; yani görsel, modelin görmediği bir maçtaki davranışı
gösterir. README'deki doğruluk sayıları zaten bütün test karelerinden ölçülüyor; görsel yalnızca örnek.

PENCERE SEÇİMİ (otomatik, --bas verilmezse): video saniyede 'tarama_fps' kare taranır; her karede saha
noktaları + RANSAC homografisi bulunabildi mi ve kamera sahanın ne kadarını görüyor (m², görüntünün
sahaya izdüşümü ile sahanın kesişimi) diye bakılır. Sahne kesmesi içermeyen 'sure' saniyelik pencerelerden
homografinin en sık bulunduğu seçilir (%90 ve üstü eşit sayılır); bunlar arasından kameranın ortalama en GENİŞ alanı gördüğü (yakın çekim
ceza sahası değil, oyunun yayıldığı geniş çekim). Seçim ÖLÇÜLEN DOĞRULUĞA göre değil, yalnızca
"ana kamera mı, ne kadar geniş" ölçütüne göre yapılır.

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

import pitch
import sistem
from homografi import noktalari_donustur
from keypoint_tahmin import model_yukle, ransac_homografi

PROJE = Path(__file__).resolve().parent.parent
CIKTI = PROJE / "docs" / "images"


def gorulen_alan(H: np.ndarray, shape) -> float:
    """Kameranın gördüğü saha alanı (m²): görüntü dörtgeninin sahaya izdüşümü ∩ saha dikdörtgeni."""
    h, w = shape[:2]
    p = noktalari_donustur(H, [[0, h], [w, h], [w, 0], [0, 0]])
    if not np.isfinite(p).all():
        # Ufuk görüntüdeyse üst köşeler sahaya düşmez: görüntünün alt %60'ını kullan
        p = noktalari_donustur(H, [[0, h], [w, h], [w, 0.4 * h], [0, 0.4 * h]])
        if not np.isfinite(p).all():
            return 0.0
    saha = np.float32([[0, 0], [pitch.SAHA_UZUNLUK, 0], [pitch.SAHA_UZUNLUK, pitch.SAHA_GENISLIK],
                       [0, pitch.SAHA_GENISLIK]])
    p = np.clip(p, -1e4, 1e4).astype(np.float32)
    if cv2.contourArea(p, oriented=True) > 0:          # köşe sırası ters dönmüşse düzelt
        p = p[::-1].copy()
    alan, _ = cv2.intersectConvexConvex(cv2.convexHull(p), saha)
    return float(alan)


def pencere_sec(model, video: Path, sure: float, tarama_fps: float = 2.0) -> tuple[float, dict]:
    """Ana kameranın 'sure' saniye kesintisiz göründüğü, sahne kesmesi olmayan pencerenin başlangıcı."""
    ornekler = []                                  # (saniye, homografi_var, sahne_kesmesi, görülen_m²)
    for i, (img, kesme, bilgi) in enumerate(sistem.video_kareleri(video, 0, None, tarama_fps)):
        t = i * bilgi["adim"] / bilgi["fps"]
        kal = ransac_homografi(model.tahmin(img))
        alan = gorulen_alan(kal.H, img.shape) if kal is not None else 0.0
        ornekler.append((t, kal is not None, bool(kesme), alan))
        if i % 50 == 0:
            print(f"\rtaranıyor: {t:5.0f} sn", end="", flush=True)
    print()
    if not ornekler:
        raise ValueError(f"Video okunamadı: {video}")
    t = np.array([o[0] for o in ornekler])
    var = np.array([o[1] for o in ornekler], float)
    kesme = np.array([o[2] for o in ornekler])
    alan = np.array([o[3] for o in ornekler])
    en_iyi, en_iyi_puan, en_iyi_oran, en_iyi_alan = None, (-1.0, -1.0), 0.0, 0.0
    for j, bas in enumerate(t):
        icinde = (t >= bas) & (t < bas + sure)
        if t[-1] < bas + sure - 1e-6:
            break
        if kesme[icinde][1:].any():                # pencere içinde kamera değişiyor
            continue
        oran = float(var[icinde].mean())
        ort_alan = float(alan[icinde].mean())
        # Önce ana kamera oranı; %90 ve üstü eşit sayılır (bir iki kaçan kare filtre tarafından
        # doldurulur), aralarından kameranın en geniş alanı gördüğü seçilir.
        puan = (round(min(oran, 0.9), 2), ort_alan)
        if puan > en_iyi_puan:
            en_iyi, en_iyi_puan, en_iyi_oran, en_iyi_alan = float(bas), puan, oran, ort_alan
    if en_iyi is None:
        raise ValueError(f"Sahne kesmesi olmayan {sure:.0f} sn'lik bir pencere bulunamadı.")
    return en_iyi, {"oran": en_iyi_oran, "gorulen_alan_m2": round(en_iyi_alan), "taranan_kare": len(ornekler),
                    "video_sn": float(t[-1])}


def kareleri_uret(model, video: Path, bas: float, sure: float, yolo: str, yan_yana: bool,
                  hedef_fps: float = 12) -> tuple[list[np.ndarray], float]:
    """Pencereyi gerçek video hattından geçirir; harita (ya da görüntü + harita) karelerini döndürür."""
    hat = sistem.VideoHatti(model, yolo, fps=12.0 * sistem.olcek_k(video, hedef_fps))
    fps = sistem.islenen_fps(video, hedef_fps)
    kayit, kaller = sistem.CekimKaydi(fps, hat.k), []
    for img, kesme, _ in sistem.video_kareleri(video, bas, sure, hedef_fps):          # 1. geçiş: analiz
        kal, tespitler, oyuncular = hat.isle(img, kesme)
        kayit.ekle(kesme, kal, hat.filtre.yeniden_kuruldu, tespitler, oyuncular)
        kaller.append(kal)
    kareler, noktalar = [], kayit.bitir()
    for i, (img, _, _) in enumerate(sistem.video_kareleri(video, bas, sure, hedef_fps)):   # 2. geçiş: çizim
        kal = kaller[i]
        if kal is None:
            continue
        birlesik = sistem.video_karesi_ciz(img, kal, kayit.kareler[i]["tes"], noktalar[i])
        kareler.append(birlesik if yan_yana else birlesik[:, img.shape[1] + sistem.ARA:])
    return kareler, fps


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
        print(f"Seçilen pencere: {bas:.1f}–{bas + args.sure:.1f} sn (ana kamera oranı {bilgi['oran']:.0%}, "
              f"kamera ortalama {bilgi['gorulen_alan_m2']} m² saha görüyor)")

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
