"""
cekim.py — ÇEKİM DÜZEYİNDE SON İŞLEME: bir oyuncu = tek renk, kısa kaybolmalar doldurulur
========================================================================================

VideoHatti kareleri sırayla işler ve yalnızca GEÇMİŞİ görür. Bu yüzden iki kusur kalır:
  * RENK DALGALANMASI: ByteTrack yan yana geçen iki oyuncunun kimliğini karıştırınca (ya da ilk karelerde takım
    modeli henüz oturmamışken) nokta önce yanlış, sonra doğru renkte görünür.
  * KAYBOLMA: dedektör oyuncuyu birkaç kare göremezse nokta söner, sonra yeni kimlikle geri gelir.
Video önceden kaydedilmiş olduğundan çekimin TAMAMINA bakıp karar verilebilir (canlı yayında bu yöntem kullanılamaz):
  0) SAHNE  : kamera hızla dönerken kalibrasyon titrer, bütün oyuncular birlikte sıçrar → ortak sıçrama çıkarılır.
  1) KANIT  : her tespitin forma kanıtı çekimin SON takım modeliyle yeniden hesaplanır (−1 … +1).
  2) BÖLME  : her iz boyunca en olası takım dizisi bulunur (Viterbi, takım değiştirmek cezalı). Aynı kişinin takımı
              değişemez; takım değişiyorsa takipçi başka oyuncuya atlamıştır → iz orada ikiye bölünür. Bir insanın
              koşamayacağı sıçramalarda da bölünür (aynı takımdan iki oyuncunun kimliği karışınca renk değişmez).
              Yakında başka oyuncu yokken görülen KISA takım değişimi forma ölçümünün hatasıdır, bölünmez.
  3) BAĞLAMA: biten parça, az sonra yakınında başlayan ve takımı çelişmeyen parçaya bağlanır (bire bir, en ucuz çift
              önce). Oyuncu o sürede oraya koşabilmeli.
  4) DOLDURMA: bağlanan parçaların arası SAHA koordinatında doğrusal ara değerle doldurulur (kamera hareketi etkilemez).
              Bu noktalar ölçüm değil TAHMİNDİR ('dolgu': True).
  5) KONUM  : hıza duyarlı yumuşatma ileri ve geri yönde uygulanıp ortalanır (gecikmeler birbirini götürür).
              Hiçbir nokta bir insandan hızlı (12 m/sn) gidemez.
Ayarlar eğitim ve doğrulama maçlarında seçildi (docs/results.md §8.7).
"""
from __future__ import annotations

import cv2
import numpy as np

import pitch
from takip import FormaModeli, ema_olcekle

RENKLI = ("takim_A", "takim_B")


def viterbi(l: np.ndarray, w: np.ndarray, ceza: float) -> np.ndarray:
    """l: kare başına kanıt (+ → A), w: ağırlığı. Döner: en olası +1/−1 dizisi; her değişimin bedeli 'ceza'."""
    n = len(l)
    if not n:
        return np.zeros(0, int)
    odul = np.stack([w * l, -w * l], 1)
    puan, geri = odul[0].copy(), np.zeros((n, 2), int)
    for i in range(1, n):
        oteki = puan[::-1] - ceza
        geri[i] = np.where(oteki > puan, [1, 0], [0, 1])
        puan = np.maximum(puan, oteki) + odul[i]
    s = np.zeros(n, int)
    s[-1] = int(puan[1] > puan[0])
    for i in range(n - 1, 0, -1):
        s[i - 1] = geri[i][s[i]]
    return 1 - 2 * s


class Parca:
    """Tek oyuncuya ait iz parçası: kare numaraları, saha konumları, tür (takim/hakem/kaleci/diger/oyuncu), kanıt."""

    def __init__(self, gozlem: list[tuple]):
        self.iz = gozlem[0][1].ek.get("id")
        self.kare = [n for n, _ in gozlem]
        self.tes = [t for _, t in gozlem]
        self.p = [np.array(t.ek.get("yer", t.saha), float) for t in self.tes]
        self.kanit = float(sum(t.ek["l"] * t.ek["w"] for t in self.tes))
        say: dict[str, int] = {}
        for t in self.tes:
            ad = "takim" if t.sinif in RENKLI else t.sinif
            say[ad] = say.get(ad, 0) + 1
        say.pop("oyuncu", None)                             # henüz karar verilmemiş kareler rol sayılmaz
        self.tur = max(say, key=say.get) if say else "oyuncu"


def kanitla(kareler: list[list], k: float) -> FormaModeli:
    """Çekimin bütün karelerinden takım modelini öğrenir, SON modelle her tespite ek['l'] (kanıt), ek['w'] yazar."""
    m = FormaModeli(k)
    for ts in kareler:
        if ts:
            m.ogren([t.ek["forma"].astype(np.float32) for t in ts if "forma" in t.ek and t.sinif in (*RENKLI, "oyuncu")
                     and t.ek["forma_gorunen"] > 0.8 and t.guven > 0.4])
    for t in (t for ts in kareler for t in ts):
        t.ek["l"] = t.ek["w"] = 0.0
        if "forma" in t.ek and m.merkez is not None:
            if t.ek["forma_gorunen"] >= m.kismi:
                d = np.linalg.norm(m.merkez - t.ek["forma"].astype(np.float32), axis=1)
                ara = float(np.linalg.norm(m.merkez[0] - m.merkez[1])) + 1e-6
                t.ek["l"] = float(np.clip((d[1] - d[0]) / (0.5 * ara), -1, 1))
                t.ek["w"] = float(t.ek["forma_gorunen"])
        elif t.sinif in RENKLI:                             # forma tanımı yok: karenin kendi kararı kanıttır
            t.ek["l"], t.ek["w"] = (1.0 if t.sinif == "takim_A" else -1.0), 1.0
        if t.sinif == "oyuncu" and t.ek["l"]:               # takımlar henüz öğrenilmemişken geçen kareler
            t.sinif = "takim_A" if t.ek["l"] > 0 else "takim_B"
    return m


def sahneyi_sabitle(kareler: list[list], pencere: float, pay_m: float = 0.6) -> None:
    """
    Kamera hızla dönerken kalibrasyon titrer ve BÜTÜN oyuncular birlikte sıçrar. Her karede oyuncuların ortak (medyan)
    adımı bulunur; bu adımların toplamının yavaş kısmı oyunun gerçek akışı, hızlı kısmı titremedir ve konumlardan çıkarılır.
    pencere: yavaş kısmı ayıran Gauss süzgecinin genişliği (kare). Sonuç ek['yer']'e yazılır, t.saha değişmez.
    """
    son, adim = {}, np.zeros((len(kareler), 2))
    for n, ts in enumerate(kareler):
        simdi = {t.ek["id"]: np.array(t.saha, float) for t in ts if t.ek.get("id") is not None and t.saha is not None}
        v = [q - son[i] for i, q in simdi.items() if i in son]
        if len(v) >= 6:
            adim[n] = np.median(v, axis=0)
        son = simdi
    titreme = np.zeros_like(adim)
    if pencere > 0 and len(kareler) > 2:
        yol, r = np.cumsum(adim, 0), int(np.ceil(3 * pencere))
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / pencere) ** 2)
        uzun = np.pad(yol, ((r, r), (0, 0)), "reflect" if len(yol) > r else "edge", **({"reflect_type": "odd"} if len(yol) > r else {}))
        titreme = yol - np.stack([np.convolve(uzun[:, e], g / g.sum(), "valid") for e in (0, 1)], 1)
        boy = np.linalg.norm(titreme, axis=1, keepdims=True)                # pay_m/2 altına dokunulmaz, pay_m üstü tümüyle
        titreme *= np.clip(2 * boy / pay_m - 1, 0, 1)
    for n, ts in enumerate(kareler):
        for t in ts:
            if t.saha is not None:
                t.ek["yer"] = np.array(t.saha, float) - titreme[n]


def hiz_sinirla(p: np.ndarray, adim_m: float) -> np.ndarray:
    """Ardışık noktalar arası en çok adim_m; ileri ve geri yönde uygulanıp ortalanır (gecikme birbirini götürür)."""
    def git(q):
        r = q.copy()
        for i in range(1, len(q)):
            v = q[i] - r[i - 1]
            r[i] = r[i - 1] + v * min(1.0, adim_m / max(float(np.linalg.norm(v)), 1e-9))
        return r
    return (git(p) + git(p[::-1])[::-1]) / 2


def parcalara_ayir(kareler: list[list], ceza: float, fps: float = 12.0, atla_m: float = 0.6, komsu_m: float = 3.0,
                   sapma_sn: float = 0.75) -> list[Parca]:
    """İzleri takım değişiminde ve bir insanın koşamayacağı sıçramalarda (> atla_m + 8 m/sn) böler."""
    izler: dict[int, list] = {}
    for n, ts in enumerate(kareler):
        for t in ts:
            if t.ek.get("id") is not None and t.saha is not None:
                izler.setdefault(t.ek["id"], []).append((n, t))
    # Kamera hızla dönerken kalibrasyon bir an kayar ve BÜTÜN oyuncular birlikte atlar; bu, kimlik karışması değildir →
    # sıçrama, sahnenin o karedeki ortak (medyan) kaymasına göre ölçülür.
    adimlar: dict[int, list] = {}
    for u in izler.values():
        for (a, ta), (b, tb) in zip(u, u[1:]):
            if b == a + 1:
                adimlar.setdefault(b, []).append(np.subtract(tb.ek.get("yer", tb.saha), ta.ek.get("yer", ta.saha)))
    ortak = np.zeros((len(kareler), 2))
    for b, v in adimlar.items():
        if len(v) >= 6:
            ortak[b] = np.median(v, axis=0)
    yer = [[(t.ek["id"], t.ek.get("yer", t.saha)) for t in ts if t.ek.get("id") is not None and t.saha is not None] for ts in kareler]
    pay = max(1, round(0.25 * fps))

    def komsu_var(n: int, kimlik, q) -> bool:
        """Kimlik karışması için yakında BAŞKA bir oyuncu olmalı; yoksa takım değişimi forma ölçümünün hatasıdır."""
        return any(i != kimlik and np.hypot(r[0] - q[0], r[1] - q[1]) < komsu_m
                   for ts in yer[max(0, n - pay):n + pay + 1] for i, r in ts)
    out = []
    for kimlik, u in izler.items():
        s = viterbi(np.array([t.ek["l"] for _, t in u]), np.array([t.ek["w"] for _, t in u]), ceza)
        kare, p = np.array([n for n, _ in u]), np.array([t.ek.get("yer", t.saha) for _, t in u])
        kayma = np.where((np.diff(kare) == 1)[:, None], ortak[kare[1:]], 0.0)
        sicradi = np.linalg.norm(np.diff(p, axis=0) - kayma, axis=1) > atla_m + 8.0 * np.diff(kare) / fps
        takim = np.diff(s) != 0
        uc = np.array([0, *(np.flatnonzero(takim) + 1), len(s)])            # aynı takımda kalınan sürelerin sınırları
        for j, i in enumerate(uc[1:-1] - 1):                # uzun süren değişim (≥ sapma_sn) her durumda gerçek sayılır
            kisa = min(uc[j + 1] - uc[j], uc[j + 2] - uc[j + 1]) < sapma_sn * fps
            takim[i] = not kisa or komsu_m <= 0 or komsu_var(int(kare[i + 1]), kimlik, p[i + 1])
        sinir = [0, *(np.flatnonzero(takim | sicradi) + 1), len(u)]
        out += [Parca(u[a:b]) for a, b in zip(sinir, sinir[1:])]
    return out


def uyumlu(a: Parca, b: Parca) -> bool:
    turler = {a.tur, b.tur}
    if turler == {"hakem", "kaleci"} or ("takim" in turler and turler & {"hakem", "kaleci"}):
        return False
    if turler == {"takim"}:                                 # zıt takımlar bağlanmaz (kanıt yoksa bağlanabilir)
        return a.kanit * b.kanit > 0 or min(abs(a.kanit), abs(b.kanit)) < 0.5
    return True


def _hiz(p: Parca, son: bool, fps: float) -> np.ndarray:
    """Parçanın ucundaki hız (m/sn), son/ilk ~0.5 sn'den; en çok 8 m/sn."""
    m = max(3, round(0.5 * fps))
    k, q = (p.kare[-m:], p.p[-m:]) if son else (p.kare[:m], p.p[:m])
    if len(k) < 3:
        return np.zeros(2)
    v = (q[-1] - q[0]) / (k[-1] - k[0]) * fps
    return v * min(1.0, 8.0 / max(float(np.linalg.norm(v)), 1e-6))


def bagla(parcalar: list[Parca], fps: float, bekle_sn: float, esik_m: float, hiz_ms: float, en_cok_m: float) -> list[list[Parca]]:
    """Bire bir, en ucuz çift önce. Döner: her biri tek oyuncu olan parça zincirleri."""
    ciftler = []
    for i, a in enumerate(parcalar):
        for j, b in enumerate(parcalar):
            sn = (b.kare[0] - a.kare[-1]) / fps
            if i == j or not 0 < sn <= bekle_sn or not uyumlu(a, b):
                continue
            q = b.p[0] - a.p[-1]
            d = float(np.linalg.norm(q))
            if d > min(en_cok_m, esik_m + hiz_ms * sn):
                continue
            v = (_hiz(a, True, fps) + _hiz(b, False, fps)) / 2          # koşmaya devam etseydi nerede olurdu?
            ciftler.append((min(d, float(np.linalg.norm(q - v * sn))) + sn, i, j))
    zincir = {i: [i] for i in range(len(parcalar))}         # zincirin ilk parçası → zincir
    bas_of = list(range(len(parcalar)))                     # parça → zincirinin ilk parçası
    for _, i, j in sorted(ciftler):
        if zincir[bas_of[i]][-1] != i or bas_of[j] != j:    # i zincir sonu, j zincir başı değilse ucu doludur
            continue
        # Uyum ZİNCİRİN BÜTÜNÜNDE aranır: forması belirsiz kısa bir parça iki rakip arasında köprü olmasın
        sol, sag = ([parcalar[n] for n in zincir[b]] for b in (bas_of[i], j))
        if not all(uyumlu(a, b) for a in sol for b in sag):
            continue
        ekle = zincir.pop(j)
        zincir[bas_of[i]] += ekle
        for n in ekle:
            bas_of[n] = bas_of[i]
    return [[parcalar[n] for n in z] for _, z in sorted(zincir.items())]


def ikizleri_at(zincirler: list[list[Parca]], yakin_m: float = 4.0) -> list[list[Parca]]:
    """
    Ayakları bir an kapanan oyuncunun kutusu kısalır, noktası metrelerce kayar ve geri gelir. Bölme bu kısa sapmayı
    ayrı parça yapar, bağlama da önünü ve arkasını birleştirir → sapma, aynı izin aynı yerdeki ikinci noktasıdır, atılır.
    """
    out = []
    for z in zincirler:
        ikiz = False
        if len(z) == 1:
            q = z[0]
            for y in zincirler:
                for a, b in zip(y, y[1:]) if y is not z else ():
                    if a.iz == q.iz == b.iz and a.kare[-1] < q.kare[0] and q.kare[-1] < b.kare[0]:
                        ikiz |= min(np.linalg.norm(q.p[0] - a.p[-1]), np.linalg.norm(q.p[-1] - b.p[0])) < yakin_m
        if not ikiz:
            out.append(z)
    return out


def orulu_birlestir(zincirler: list[list[Parca]], yakin_m: float = 4.0) -> list[list[Parca]]:
    """
    Kamera hızla dönerken kalibrasyon titrer, tek oyuncunun izi çok parçaya bölünür ve parçalar İÇ İÇE geçen birkaç zincire
    dağılabilir; her zincir arasını doldurunca aynı oyuncu haritada birkaç kez görünür. Ayırt edici özellik: bu zincirler
    aynı sürede ve yakın yerdedir ama HİÇBİR karede birlikte tespit edilmemiştir → tek oyuncudur, birleştirilir.
    """
    def oz(z):
        kare = np.array([n for q in z for n in q.kare])
        s = np.argsort(kare)
        return kare[s], np.array([x for q in z for x in q.p])[s]
    z, o = list(zincirler), [oz(y) for y in zincirler]
    i = 0
    while i < len(z):
        for j in range(i + 1, len(z)):
            (ka, pa), (kb, pb) = o[i], o[j]
            bas, son = max(ka[0], kb[0]), min(ka[-1], kb[-1])
            if bas > son or np.intersect1d(ka, kb).size or not all(uyumlu(a, b) for a in z[i] for b in z[j]):
                continue
            t = np.arange(bas, son + 1)
            fark = np.stack([np.interp(t, ka, pa[:, e]) - np.interp(t, kb, pb[:, e]) for e in (0, 1)], 1)
            if np.median(np.linalg.norm(fark, axis=1)) < yakin_m:
                z[i] = z[i] + z.pop(j)
                o.pop(j)
                o[i] = oz(z[i])
                break
        else:
            i += 1
    return z


def iki_yonlu_yumusat(p: np.ndarray, beta: float, hiz_m: float) -> np.ndarray:
    """OyuncuTakipci'deki hıza duyarlı EMA, ileri ve geri yönde; ikisinin ortalaması."""
    def ema(q):
        r = q.copy()
        for i in range(1, len(q)):
            a = beta + (1 - beta) * min(1.0, float(np.linalg.norm(q[i] - r[i - 1])) / hiz_m)
            r[i] = a * q[i] + (1 - a) * r[i - 1]
        return r
    return (ema(p) + ema(p[::-1])[::-1]) / 2


def _tek_kaleci(zincirler: list[dict]) -> None:
    """Her yarı sahada en fazla bir kaleci: daha geride kalan aday, çakıştığı karelerin çoğunda kaybediyorsa 'diger'."""
    kl = [z for z in zincirler if z["sinif"] == "kaleci"]
    yer = [{n: q for n, q in zip(z["kare"], z["p"])} for z in kl]
    cizgi = lambda x: min(x, pitch.SAHA_UZUNLUK - x)
    sol = lambda x: x < pitch.SAHA_UZUNLUK / 2
    for i, z in enumerate(kl):
        kayip = sum(any(j != i and n in yer[j] and sol(yer[j][n][0]) == sol(q[0]) and cizgi(yer[j][n][0]) < cizgi(q[0])
                        for j in range(len(kl))) for n, q in yer[i].items())
        if kayip > 0.5 * len(yer[i]):
            z["sinif"] = "diger"


def parcayi_duzelt(kareler: list[list], fps: float, k: float, ceza: float = 0.9, bekle_sn: float = 2.0,
                   esik_m: float = 2.0, hiz_ms: float = 6.0, en_cok_m: float = 8.0, tut_sn: float = 0.75,
                   en_kisa: int = 2, hakem_oran: float = 0.25, beta: float = 0.45, hiz_m: float = 1.0,
                   atla_m: float = 0.6, sahne_sn: float = 0.4, pay_m: float = 0.6,
                   en_hizli: float = 12.0, komsu_m: float = 3.0, sapma_sn: float = 0.75, kirinti: int = 5) -> list[dict]:
    """
    kareler: homografisi kesintisiz ardışık kareler; her biri kanitla()'dan geçmiş Tespit listesi.
    Döner: oyuncu başına {'sinif', 'kare', 'p', 'dolgu'}. Tespitlerin sinif'i de oyuncunun kararıyla değiştirilir.
    """
    out = []
    sahneyi_sabitle(kareler, sahne_sn * fps, pay_m)
    parcalar = parcalara_ayir(kareler, ceza * k, fps, atla_m, komsu_m, sapma_sn)
    gorulen: dict[int, list[int]] = {}                      # takipçi kimliği → görüldüğü kareler
    for q in parcalar:
        gorulen.setdefault(q.iz, []).extend(q.kare)
    for z in orulu_birlestir(ikizleri_at(bagla(parcalar, fps, bekle_sn, esik_m, hiz_ms, en_cok_m))):
        kare = np.array([n for q in z for n in q.kare])
        sira = np.argsort(kare)
        kare, p = kare[sira], np.array([x for q in z for x in q.p])[sira]
        say: dict[str, int] = {}
        for q in z:
            say[q.tur] = say.get(q.tur, 0) + len(q.kare)
        tur = max((t for t in say if t != "oyuncu"), key=say.get, default="oyuncu")
        if say.get("hakem", 0) >= hakem_oran * len(kare):
            tur = "hakem"
        kanit = sum(q.kanit for q in z)
        sinif = tur if tur != "takim" else "takim_A" if kanit > 0 else "takim_B"
        for t in (t for q in z for t in q.tes):
            t.sinif = sinif
        if len(kare) < en_kisa * k and len(kareler) > 2 * en_kisa * k:
            continue                                        # bir iki karelik, hiçbir yere bağlanmayan nokta: yanıp söner
        if len(kare) < kirinti * k and any(len(gorulen[q.iz]) > len(kare) for q in z):
            continue                                        # başka yerde süren bir izin kırıntısı: yeni oyuncu değildir
        tum = np.arange(kare[0], kare[-1] + 1)
        q = np.stack([np.interp(tum, kare, p[:, e]) for e in (0, 1)], 1)
        q = hiz_sinirla(q, en_hizli / fps)                  # sıçrama yumuşatmadan önce yayılır; sonra kesin sınır
        q = iki_yonlu_yumusat(q, ema_olcekle(beta, k), hiz_m / k)
        q = hiz_sinirla(q, en_hizli / fps)
        son = min(len(kareler) - 1, int(tum[-1]) + round(tut_sn * fps))     # geri gelmeyen: kısa süre son yerinde
        # İzi başka yerde süren oyuncu eski yerinde BEKLETİLMEZ: aynı kişi haritada iki kez görünürdü
        son = min([son, *(n - 1 for n in gorulen[max(z, key=lambda q: q.kare[-1]).iz] if n > tum[-1])])
        ek = son - int(tum[-1])
        q = np.vstack([q, np.repeat(q[-1:], ek, 0)])
        tum = np.arange(kare[0], son + 1)
        out.append({"sinif": sinif, "kare": tum, "p": q, "dolgu": ~np.isin(tum, kare)})
    _tek_kaleci(out)
    return out


def _takim_renkleri(tespitler) -> dict:
    """Çekim boyunca takımların haritadaki rengi: önü açık ölçümlerin medyanı (Lab)."""
    renk = {"diger": (40, 40, 40)}
    for ad in RENKLI:
        bgr = [t.renk_bgr for t in tespitler if t.sinif == ad and t.renk_bgr is not None and t.ek.get("forma_gorunen", 1) > 0.8]
        if bgr:
            lab = cv2.cvtColor(np.uint8([bgr]), cv2.COLOR_BGR2LAB)[0]
            m = np.median(lab, 0).astype(np.uint8).reshape(1, 1, 3)
            renk[ad] = tuple(int(c) for c in cv2.cvtColor(m, cv2.COLOR_LAB2BGR).reshape(3))
    return renk


class CekimKaydi:
    """
    VideoHatti çıktısını kare kare biriktirir (görüntü saklanmaz); bitir() bütün videonun düzeltilmiş
    harita noktalarını döndürür. Kullanım: her karede ekle(...), sonunda bitir().
    """

    def __init__(self, fps: float, k: float = 1.0, hafif: bool = False, **ayar):
        # hafif: yalnızca noktalar gerekiyorsa (rapor) biten çekimin tespitleri ve hareket izleri saklanmaz
        self.fps, self.k, self.hafif, self.ayar = fps, k, hafif, ayar
        self.kareler: list[dict] = []
        self.out: list[list[dict]] = []
        self.acik: list[int] = []                   # henüz bitmemiş çekimin kare numaraları
        self.no = 0

    def ekle(self, kesme: bool, kal, yeniden_kuruldu: bool, tespitler: list, oyuncular: list[dict]) -> None:
        if kesme:
            self._kapat()
        for t in tespitler:
            if "forma" in t.ek:
                t.ek["forma"] = t.ek["forma"].astype(np.float16)            # bellek: dakikada ~40 MB
        self.acik.append(len(self.kareler))
        self.kareler.append({"var": kal is not None, "yeni": yeniden_kuruldu, "tes": tespitler})
        self.out.append([o for o in oyuncular if o["sinif"] == "top"])

    def bitir(self) -> list[list[dict]]:
        """Kare başına haritada çizilecek [{'x','y','sinif','renk','id','iz','dolgu'}]; tespitler yerinde güncellenir."""
        self._kapat()
        return self.out

    def _kapat(self) -> None:
        """Biten çekimi hemen işler ve forma tanımlarını bırakır → bellek videonun değil en uzun çekimin boyuna bağlıdır."""
        if self.acik:
            self.no = self._cekim(self.acik, self.out, self.no)
        for n in self.acik:
            for t in self.kareler[n]["tes"]:
                t.ek.pop("forma", None)
            if self.hafif:
                self.kareler[n]["tes"] = []
        self.acik = []

    def _cekim(self, idx: list[int], out: list, no: int) -> int:
        kisi = {n: [t for t in self.kareler[n]["tes"] if t.sinif != "top"] for n in idx}
        kanitla([kisi[n] for n in idx], self.k)
        # Homografi kesilir ya da yeniden kurulursa saha konumları süreksizdir → ayrı işlenir (takım modeli ortak)
        bolumler, b = [], []
        for n in idx:
            q = self.kareler[n]
            if b and (not q["var"] or q["yeni"]):
                bolumler.append(b)
                b = []
            if q["var"]:
                b.append(n)
        bolumler += [b] if b else []
        zincirler = [(b, z) for b in bolumler for z in parcayi_duzelt([kisi[n] for n in b], self.fps, self.k, **self.ayar)]
        renk = _takim_renkleri([t for n in idx for t in kisi[n]])
        for n in idx:
            for t in kisi[n]:
                t.ek.pop("takim_renk", None)
                if t.sinif in renk:
                    t.ek["takim_renk"] = renk[t.sinif]
        iz_n = max(2, round(18 * self.k))
        for b, z in zincirler:
            no += 1
            iz = [(float(x), float(y)) for x, y in z["p"]]
            for i, n in enumerate(z["kare"]):
                out[b[n]].append({"x": iz[i][0], "y": iz[i][1], "sinif": z["sinif"], "renk": renk.get(z["sinif"]),
                                  "id": no, "iz": [] if self.hafif else iz[max(0, i + 1 - iz_n):i + 1],
                                  "dolgu": bool(z["dolgu"][i])})
        return no
