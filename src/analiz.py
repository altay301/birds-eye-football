"""
analiz.py — MAÇ RAPORU: oyuncu noktalarından takım düzeyinde bilgi
==================================================================

Kuş bakışı video izlenir ama sayı vermez. Bu modül video hattının ürettiği noktalardan bir antrenörün ya da analistin
kullanabileceği çıktıları üretir: rapor (HTML), konum tablosu (CSV) ve özet (JSON).

Yayın görüntüsünden analiz yapmanın dört tuzağı ve buradaki çözümleri:
  1) TAKIM ADI ÇEKİMDEN ÇEKİME DEĞİŞİR. 'takim_A' her çekimde yeniden, keyfî verilir; çekimler doğrudan toplanırsa iki
     takım karışır. Çözüm: çekimlerin forma renkleri bütün videoda eşleştirilir (formalari_esle). Rengi iki eşlemeye de
     benzer uzaklıkta olan çekim toplamlara KATILMAZ.
  2) TAKIMLAR DEVRE ARASINDA YER DEĞİŞTİRİR. Toplanan ısı haritası anlamsızlaşır. Çözüm: hücum yönü (yonleri_bul), sonra
     her takım SOLDAN SAĞA hücum edecek şekilde çevrilir.
  3) KAMERA HER YERİ EŞİT GÖSTERMEZ. Ham sayım, oyuncuların değil kameranın haritasıdır. Çözüm: her hücre, kameranın o
     hücreyi gördüğü süreye bölünür (isi_haritasi); az görülen hücreler boş bırakılır.
  4) KADRAJ DIŞINDAKİ OYUNCU BİLİNMEZ. Takım eni/boyu ancak yeterince oyuncu görünürken ölçülür (EN_AZ_OYUNCU) ve
     'görünen blok' olarak adlandırılır.
Hız ve koşu mesafesi BİLEREK verilmez: doğrulayacak gerçek ölçümümüz (GPS vb.) yok (docs/product.md).

Kullanım:
    .venv\\Scripts\\python.exe -X utf8 src\\analiz.py --video data\\raw_videos\\20_deneme.mp4 [--bas 60 --sure 30]
Çıktı: results\\rapor\\<video>_<bas>s\\  →  report.html, positions.csv, summary.json
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import time
from pathlib import Path

import cv2
import numpy as np

import pitch
from homografi import noktalari_donustur

PROJE = Path(__file__).resolve().parent.parent
RAPOR = PROJE / "results" / "rapor"
L, W = pitch.SAHA_UZUNLUK, pitch.SAHA_GENISLIK
NX, NY = 21, 14                      # ısı haritası hücreleri (5 × ~4.9 m)
EN_AZ_OYUNCU = 7                     # takım eni/boyu için karede en az bu kadar saha oyuncusu görünmeli (6–8 benzer sonuç verir)
EN_AZ_GORUS_SN = 5.0                 # bu süreden az görülen hücre haritada boş kalır
EN_AZ_ORTA = 0.25                    # oyuncuların bundan azı orta bölgedeyse video ceza sahası anlarından oluşuyordur (özet)
RENK_FARKI = 12.0                    # Lab: iki forma eşlemesi arasındaki en az fark; altı → çekim belirsiz
RENKLI = ("takim_A", "takim_B")


# --- 1) Çekimler arası takım kimliği ---------------------------------------------------------------------------------
def _lab(bgr) -> np.ndarray:
    q = cv2.cvtColor(np.float32([[bgr]]) / 255, cv2.COLOR_BGR2LAB)[0, 0]
    return q * [0.5, 1, 1]           # parlaklık yarı ağırlıkta: gölge/güneş aynı formayı farklı takım yapmasın


def formalari_esle(cekimler: dict[int, dict]) -> dict[int, dict]:
    """
    cekimler: {çekim: {'A': bgr, 'B': bgr, 'n': kare sayısı}}.
    Döner: {çekim: {'takim_A': 0|1, 'takim_B': 1|0}}; belirsiz çekim sözlükte yoktur. Takım 0/1 bütün videoda aynıdır.
    """
    c = {k: (_lab(v["A"]), _lab(v["B"]), v["n"]) for k, v in cekimler.items() if v.get("A") and v.get("B")}
    if not c:
        return {}
    en_uzun = max(c, key=lambda k: c[k][2])
    merkez = [c[en_uzun][0], c[en_uzun][1]]
    for _ in range(10):
        fark = {k: sum(np.linalg.norm(q - m) for q, m in zip((b, a), merkez))
                - sum(np.linalg.norm(q - m) for q, m in zip((a, b), merkez)) for k, (a, b, _) in c.items()}
        sirali = {k: (a, b, n) if fark[k] >= 0 else (b, a, n) for k, (a, b, n) in c.items()}
        yeni = [np.average([v[i] for v in sirali.values()], axis=0, weights=[v[2] for v in sirali.values()]) for i in (0, 1)]
        if np.allclose(yeni, merkez):
            break
        merkez = yeni
    return {k: {"takim_A": int(f < 0), "takim_B": int(f >= 0)} for k, f in fark.items() if abs(f) >= RENK_FARKI}


# --- 2) Hücum yönü ---------------------------------------------------------------------------------------------------
def yonleri_bul(fark: dict[int, tuple[float, float]]) -> tuple[dict[int, int], float]:
    """
    fark: {çekim: (takım0 ortalama x − takım1 ortalama x (m), ağırlık)}. Savunan takım kendi kalesine daha yakındır →
    fark < 0 ise takım 0 sol kaleyi savunur (+1: soldan sağa hücum). Tek bir çekim yanıltabilir (ör. kontra atak); bu
    yüzden bütün videoya en çok BİR yön değişimi (devre arası) içeren en uyumlu dizi seçilir.
    Döner: ({çekim: takım 0'ın yönü ±1}, tek başına bakılınca bu diziyle aynı yönü veren ağırlığın oranı)
    """
    k = sorted(fark)
    if not k:
        return {}, 0.0
    oy = np.array([-np.clip(fark[i][0], -10, 10) * fark[i][1] for i in k])
    aday = []
    for s in range(len(k)):                                     # s: yönün değiştiği çekim (0 → hiç değişmez)
        d = np.where(np.arange(len(k)) < s, -1, 1)
        for isaret in (1, -1):
            aday.append((float((oy * d * isaret).sum()) - (1e-9 if s else 0), isaret * d))
    en_iyi = max(aday, key=lambda a: a[0])[1]
    ag = np.array([fark[i][1] for i in k])
    uyum = float(ag[np.sign(oy) == en_iyi].sum() / max(ag.sum(), 1e-9))
    return dict(zip(k, map(int, en_iyi))), uyum


# --- 3) Kamera kapsamı ve ısı haritası -------------------------------------------------------------------------------
HUCRE = np.stack(np.meshgrid((np.arange(NX) + 0.5) * L / NX, (np.arange(NY) + 0.5) * W / NY), -1)   # (NY, NX, 2)


def gorunen_hucreler(H_ters: np.ndarray, boyut: tuple[int, int]) -> np.ndarray:
    """Merkezi görüntünün içine düşen hücreler (NY, NX) bool."""
    p = noktalari_donustur(H_ters, HUCRE.reshape(-1, 2)).reshape(NY, NX, 2)
    with np.errstate(invalid="ignore"):
        return (p[..., 0] >= 0) & (p[..., 0] < boyut[1]) & (p[..., 1] >= 0) & (p[..., 1] < boyut[0])


def isi_haritasi(sayim: np.ndarray, gorus: np.ndarray, dt: float) -> np.ndarray:
    """Hücre görünürken orada bulunan ortalama oyuncu sayısı; EN_AZ_GORUS_SN'den az görülen hücre NaN."""
    return np.where(gorus * dt >= EN_AZ_GORUS_SN, sayim / np.maximum(gorus, 1), np.nan)


# --- 4) Takım bloğu --------------------------------------------------------------------------------------------------
def blok(p: np.ndarray) -> dict | None:
    """Görünen saha oyuncularından takım bloğu (m): merkez, en (y), boy (x). Yeterli oyuncu yoksa None."""
    if len(p) < EN_AZ_OYUNCU:
        return None
    return {"x": float(p[:, 0].mean()), "y": float(p[:, 1].mean()), "en": float(np.ptp(p[:, 1])), "boy": float(np.ptp(p[:, 0]))}


def analiz_et(kayit: list[dict]) -> dict:
    """kayit: sistem.video_isle(..., kayit=[]) çıktısı. Döner: rapor için özet + satırlar (positions.csv)."""
    if len(kayit) < 2:
        return {"hata": "The video is too short."}
    dt = float(np.median(np.diff([k["t"] for k in kayit])))
    harita = [k for k in kayit if k["kal"] is not None]
    # Çekim başına forma renkleri (cekim.py çekim başına sabit renk verir)
    renkler: dict[int, dict] = {}
    for k in harita:
        r = renkler.setdefault(k["cekim"], {"n": 0})
        r["n"] += 1
        for o in k["oyuncular"]:
            if o["sinif"] in RENKLI and o.get("renk"):
                r.setdefault(o["sinif"][-1], tuple(o["renk"]))
    esleme = formalari_esle(renkler)
    if not esleme:
        return {"hata": "No main-camera play with two recognisable teams in this interval."}

    def takimlar(k, yalniz_gorulen=False):
        e = esleme[k["cekim"]]
        q = [np.array([[o["x"], o["y"]] for o in k["oyuncular"] if o["sinif"] in RENKLI and e[o["sinif"]] == i
                       and not (yalniz_gorulen and o.get("dolgu"))]).reshape(-1, 2)
             for i in (0, 1)]
        return [np.clip(a, [0, 0], [L, W]) for a in q]

    kullanilan = [k for k in harita if k["cekim"] in esleme]
    fark: dict[int, list] = {}
    for k in kullanilan:
        a, b = takimlar(k)
        if len(a) >= 4 and len(b) >= 4:
            fark.setdefault(k["cekim"], []).append(a[:, 0].mean() - b[:, 0].mean())
    yon, uyum = yonleri_bul({c: (float(np.mean(v)), len(v)) for c, v in fark.items()})

    sayim, gorus = np.zeros((2, NY, NX)), np.zeros((2, NY, NX))
    ucte, oyuncu_kare = np.zeros((2, 3)), np.zeros(2)
    bloklar: list[list[dict]] = [[], []]
    kesin: list[list[dict]] = [[], []]                  # yalnızca o karede gerçekten görülen oyunculardan
    gor_oran, n_toplam_kare, tahmin, nokta = [], 0, 0, 0
    satirlar = []
    for k in kullanilan:
        g = gorunen_hucreler(k["kal"].H_ters, k["boyut"])
        gor_oran.append(g.mean())
        for o in k["oyuncular"]:
            if o["sinif"] in ("hakem", "top"):
                continue
            e = esleme[k["cekim"]].get(o["sinif"])
            satirlar.append([round(k["t"], 2), k["cekim"] + 1, o["id"], "" if e is None else e + 1,
                             {"kaleci": "goalkeeper"}.get(o["sinif"], "player" if e is not None else "unknown"),
                             round(o["x"], 2), round(o["y"], 2), int(o.get("dolgu", False))])
            nokta += 1
            tahmin += bool(o.get("dolgu"))
        if k["cekim"] not in yon:
            continue
        n_toplam_kare += 1
        for i, p in enumerate(takimlar(k, True)):           # uç değer aranırken tahmin noktaları kullanılmaz
            b = blok(p)
            if b:
                kesin[i].append({**b, "t": k["t"], "cekim": k["cekim"]})
        for i, p in enumerate(takimlar(k)):
            sola = yon[k["cekim"]] * (1 if i == 0 else -1) < 0      # sola hücum → sahayı 180° çevir
            q = [L, W] - p if sola else p
            gorus[i] += g[::-1, ::-1] if sola else g
            oyuncu_kare[i] += len(q)
            if len(q):
                ix = np.minimum((q[:, 0] / L * NX).astype(int), NX - 1)
                iy = np.minimum((q[:, 1] / W * NY).astype(int), NY - 1)
                np.add.at(sayim[i], (iy, ix), 1)
                ucte[i] += np.bincount(np.minimum((q[:, 0] / L * 3).astype(int), 2), minlength=3)
            b = blok(q)
            if b:
                bloklar[i].append({**b, "t": k["t"], "cekim": k["cekim"]})

    takim_ozet = []
    for i in (0, 1):
        rr = [np.array(renkler[c][("A" if e["takim_A"] == i else "B")], float) for c, e in esleme.items()]
        ag = [renkler[c]["n"] for c in esleme]
        b = bloklar[i]
        ort = lambda a: float(np.median([x[a] for x in b])) if b else None
        takim_ozet.append({"kit_bgr": [int(v) for v in np.average(rr, axis=0, weights=ag)],
                           "players_visible": float(oyuncu_kare[i] / max(n_toplam_kare, 1)),
                           "thirds": (ucte[i] / max(ucte[i].sum(), 1)).round(4).tolist(),
                           "block_frames": len(b), "block_seconds": len(b) * dt,
                           "height_m": ort("x"), "width_m": ort("en"), "length_m": ort("boy"),
                           "heat": isi_haritasi(sayim[i], gorus[i], dt).tolist(), "moments": anlar(kesin[i], dt)})
    cek = []
    for c in sorted({k["cekim"] for k in kayit}):
        t = [k["t"] for k in kayit if k["cekim"] == c]
        cek.append({"shot": c + 1, "start": t[0], "end": t[-1] + dt, "mapped": sum(k["cekim"] == c for k in harita) * dt,
                    "used": c in esleme and c in yon, "team1_attacks": {1: "right", -1: "left"}.get(yon.get(c))})
    return {"input_s": len(kayit) * dt, "mapped_s": len(harita) * dt, "used_s": n_toplam_kare * dt, "dt": dt,
            "pitch_seen": float(np.mean(gor_oran)) if gor_oran else 0.0, "estimated_share": tahmin / max(nokta, 1),
            "direction_agreement": uyum, "teams": takim_ozet, "shots": cek, "rows": satirlar}


def anlar(bloklar: list[dict], dt: float, en_az_sn: float = 1.0) -> list[dict]:
    """İzlenmeye değer anlar: ~1 sn boyunca en geniş, en dar, en uzun (hatlar açık) ve en kısa blok."""
    n = max(1, round(en_az_sn / dt))
    pencere = []
    for i in range(len(bloklar) - n + 1):
        u = bloklar[i:i + n]
        if u[-1]["cekim"] == u[0]["cekim"] and u[-1]["t"] - u[0]["t"] <= n * dt * 1.2:
            pencere.append({"t": u[0]["t"], "en": float(np.median([x["en"] for x in u])),
                            "boy": float(np.median([x["boy"] for x in u]))})
    if not pencere:
        return []
    sec = [("Widest", max, "en"), ("Narrowest", min, "en"), ("Longest", max, "boy"), ("Shortest", min, "boy")]
    out = []
    for ad, f, a in sec:
        p = f(pencere, key=lambda x: x[a])
        out.append({"what": ad, "t": p["t"], "value_m": p[a], "of": "width" if a == "en" else "length"})
    return out


# --- 5) Rapor --------------------------------------------------------------------------------------------------------
def dk(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _saha_svg() -> str:
    """Saha çizgileri (metre biriminde)."""
    c, r = pitch, pitch.ORTA_YUVARLAK_R
    ceza_y, alti_y = (W - c.CEZA_GENISLIK) / 2, (W - c.ALTILIK_GENISLIK) / 2
    kutu = lambda x, y, w, h: f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"/>'
    return ('<g class="lines">' + kutu(0, 0, L, W) + f'<path d="M{L / 2} 0V{W}"/><circle cx="{L / 2}" cy="{W / 2}" r="{r}"/>'
            + "".join(kutu(0 if s else L - d, y, d, W - 2 * y) for s in (1, 0)
                      for d, y in ((c.CEZA_DERINLIK, ceza_y), (c.ALTILIK_DERINLIK, alti_y))) + "</g>")


def _isi_svg(heat: list, tepe: float) -> str:
    gx, gy = L / NX, W / NY
    h = []
    for j, satir in enumerate(heat):
        for i, v in enumerate(satir):
            yer = f'x="{i * gx:.2f}" y="{j * gy:.2f}" width="{gx + .05:.2f}" height="{gy + .05:.2f}"'
            if v is None or not np.isfinite(v):
                h.append(f'<rect {yer} fill="url(#bos)"><title>Seen for less than {EN_AZ_GORUS_SN:.0f} s</title></rect>')
            else:
                h.append(f'<rect {yer} fill="#446394" fill-opacity="{min(1, v / tepe):.3f}">'
                         f'<title>{v:.2f} players on average while in view</title></rect>')
    return (f'<svg viewBox="-1 -1 {L + 2} {W + 2}" role="img" aria-label="Heat map, attacking left to right">'
            '<defs><pattern id="bos" width="2" height="2" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<path d="M0 0V2" stroke="#c9c2a6" stroke-width=".5"/></pattern></defs>' + "".join(h) + _saha_svg() + "</svg>")


def rapor_html(s: dict, baslik: str, dogruluk: dict | None = None) -> str:
    e = html.escape
    tepe = max([v for t in s["teams"] for r in t["heat"] for v in r if v is not None and np.isfinite(v)] or [1]) or 1
    m = lambda v: "–" if v is None else f"{v:.0f} m"
    ad = [f'<span class="kit" style="background:rgb({t["kit_bgr"][2]},{t["kit_bgr"][1]},{t["kit_bgr"][0]})"></span>Team {i + 1}'
          for i, t in enumerate(s["teams"])]
    satir = lambda bas, f: f"<tr><th>{bas}</th>" + "".join(f"<td>{f(t)}</td>" for t in s["teams"]) + "</tr>"
    uyari = []
    if s["used_s"] < 60:
        uyari.append(f"Only {s['used_s']:.0f} s of play were usable. Read this as a description of these seconds, "
                     "not of how the team plays.")
    orta = np.mean([t["thirds"][1] for t in s["teams"]])
    if orta < EN_AZ_ORTA:
        uyari.append(f"Only {orta:.0%} of the players seen were in the middle third. This looks like highlights or set pieces, "
                     "so do not read the figures as the teams' usual shape. Use a recording of continuous play for that.")
    if s["direction_agreement"] < 0.75:
        uyari.append("The attacking direction is uncertain in this video, so the heat maps and thirds may be mirrored.")
    for i, t in enumerate(s["teams"]):
        if t["block_seconds"] < 10:
            uyari.append(f"Team {i + 1}: width and length rest on only {t['block_seconds']:.0f} s with "
                         f"{EN_AZ_OYUNCU}+ outfield players in view.")
    anlar_h = "".join(f"<tr><td>{dk(a['t'])}</td><td>{ad[i]}</td><td>{a['what']} block</td><td>{a['value_m']:.0f} m {a['of']}</td></tr>"
                      for i, t in enumerate(s["teams"]) for a in t["moments"])
    cek_h = "".join(f"<tr><td>{c['shot']}</td><td>{dk(c['start'])}–{dk(c['end'])}</td><td>{c['mapped']:.0f} s</td>"
                    f"<td>{'yes' if c['used'] else 'no'}</td><td>{c['team1_attacks'] or '–'}</td></tr>" for c in s["shots"] if c["mapped"] > 0)
    dog = ""
    if dogruluk:
        dog = (f"<p>Measured on {dogruluk['kare']} hand-annotated frames of matches never used for training, against the players "
               f"visible in the same frame. Typical (median) error: team centre {dogruluk['merkez']:.1f} m, width "
               f"{dogruluk['en']:.1f} m, length {dogruluk['boy']:.1f} m. One frame in ten is off by more than "
               f"{dogruluk['en_p90']:.0f} m in width or {dogruluk['boy_p90']:.0f} m in length.</p>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(baslik)}</title><style>
body{{margin:0;background:#EEE9D6;color:#2b2b2b;font:15px/1.6 'JetBrains Mono','Cascadia Mono',Consolas,monospace}}
main{{max-width:1040px;margin:0 auto;padding:32px 20px}} h1{{font-size:20px;color:#A61C5C;margin:0}} h2{{font-size:15px;color:#A61C5C;margin:36px 0 8px}}
p{{max-width:78ch;margin:6px 0}} .sub{{color:#5c6638}} .maps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px}}
svg{{width:100%;height:auto;display:block}} .lines *{{fill:none;stroke:#2b2b2b;stroke-width:.25}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;font-variant-numeric:tabular-nums}} th,td{{text-align:left;padding:4px 24px 4px 0;border-bottom:1px dashed #d3ccb0;font-weight:400;white-space:nowrap}}
th{{color:#446394}} .kit{{display:inline-block;width:12px;height:12px;border:1px solid #2b2b2b;margin-right:8px;vertical-align:-1px}}
.warn{{color:#A61C5C}} @media print{{body{{background:#fff}} rect{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style></head><body><main>
<h1>{e(baslik)}</h1>
<p class="sub">{s['input_s']:.0f} s of video, {s['mapped_s']:.0f} s from the main camera, {s['used_s']:.0f} s used for team figures</p>
{''.join(f'<p class="warn">{u}</p>' for u in uyari)}
<h2>Where each team was</h2>
<p>Both teams attack left to right. Darker means more players there while the camera was looking; camera bias is removed. Hatched areas were hardly ever in view.</p>
<div class="maps">{''.join(f'<div><p>{ad[i]}</p>{_isi_svg(t["heat"], tepe)}</div>' for i, t in enumerate(s['teams']))}</div>
<h2>Team shape</h2>
<div class="scroll"><table><tr><th></th><td>{ad[0]}</td><td>{ad[1]}</td></tr>
{satir('Visible players in own third', lambda t: f"{t['thirds'][0]:.0%}")}
{satir('Visible players in middle third', lambda t: f"{t['thirds'][1]:.0%}")}
{satir('Visible players in final third', lambda t: f"{t['thirds'][2]:.0%}")}
{satir('Team centre, from own goal line', lambda t: m(t['height_m']))}
{satir('Width of visible block', lambda t: m(t['width_m']))}
{satir('Length of visible block', lambda t: m(t['length_m']))}
{satir('Outfield players in view (average)', lambda t: f"{t['players_visible']:.1f}")}
{satir('Seconds behind width and length', lambda t: f"{t['block_seconds']:.0f} s")}</table></div>
<p>Medians over the moments with at least {EN_AZ_OYUNCU} outfield players of the team in view. Goalkeepers are excluded. Players outside the picture are unknown, so the true block can be larger.</p>
<h2>Moments to watch</h2>
{f'<div class="scroll"><table><tr><th>Video time</th><th>Team</th><th>What</th><th>Size</th></tr>{anlar_h}</table></div>' if anlar_h else '<p>No moment had enough players in view.</p>'}
<h2>How far to trust this</h2>
{dog}<p>The camera showed {s['pitch_seen']:.0%} of the pitch on average. {s['estimated_share']:.0%} of the positions were filled in between detections; they are marked in the CSV.
Each shot's own evidence for the attacking direction agrees with the direction used here {s['direction_agreement']:.0%} of the time.
Speed and distance covered are not reported because we could not verify them.</p>
<h2>Shots</h2>
<div class="scroll"><table><tr><th>Shot</th><th>Video time</th><th>Mapped</th><th>Used</th><th>Team 1 attacks</th></tr>{cek_h}</table></div>
</main></body></html>"""


def dogruluk_oku() -> dict | None:
    yol = PROJE / "results" / "analiz_dogruluk.json"
    return json.loads(yol.read_text(encoding="utf-8"))["rapor"] if yol.exists() else None


def raporu_yaz(kayit: list[dict], klasor: Path, baslik: str) -> dict:
    """report.html + positions.csv + summary.json. Döner: özet ('hata' varsa dosya yazılmaz)."""
    s = analiz_et(kayit)
    if "hata" in s:
        return s
    klasor.mkdir(parents=True, exist_ok=True)
    satirlar = s.pop("rows")
    with open(klasor / "positions.csv", "w", newline="", encoding="utf-8") as f:
        y = csv.writer(f)
        y.writerow(["time_s", "shot", "track_id", "team", "role", "x_m", "y_m", "estimated"])
        y.writerows(satirlar)
    (klasor / "report.html").write_text(rapor_html(s, baslik, dogruluk_oku()), encoding="utf-8")
    temiz = json.loads(json.dumps(s), parse_constant=lambda _: None)       # NaN geçerli JSON değildir → null
    (klasor / "summary.json").write_text(json.dumps(temiz, indent=1), encoding="utf-8")
    return s


def main():
    from keypoint_tahmin import model_yukle
    from sistem import video_isle
    ap = argparse.ArgumentParser(description="Maç raporu (HTML + CSV + JSON)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--bas", type=float, default=0)
    ap.add_argument("--sure", type=float, help="saniye; verilmezse videonun sonuna kadar")
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--model", default=str(PROJE / "models" / "unet_kp_gercek_v1.pt"))
    ap.add_argument("--yolo", default="tespit_futbol_v3_1536.pt")
    ap.add_argument("--baslik", default="Match report")
    a = ap.parse_args()
    kayit: list[dict] = []
    t0 = time.time()
    video_isle(model_yukle(a.model), a.video, None, a.bas, a.sure, a.fps, yolo=a.yolo, kayit=kayit,
               ilerleme=lambda o, m: print(f"\r{m}   ", end="", flush=True))
    klasor = RAPOR / f"{Path(a.video).stem}_{int(a.bas)}s"
    s = raporu_yaz(kayit, klasor, a.baslik)
    print("\n" + (s.get("hata") or f"{s['used_s']:.0f} sn kullanıldı, yön uyumu {s['direction_agreement']:.0%}, "
                  f"{time.time() - t0:.0f} sn sürdü → {klasor / 'report.html'}"))


if __name__ == "__main__":
    main()
