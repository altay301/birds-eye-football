"""
takip.py — Videoda zamansal tutarlılık: homografi filtresi, oyuncu takibi, kalıcı takım ataması
==============================================================================================

Tek kare yöntemi her kareyi bağımsız işler → videoda üç tür titreme oluşur:
  1) HOMOGRAFİ SIÇRAMASI: bir karede noktalar kötü bulunursa H birden kayar, bütün harita zıplar.
  2) OYUNCU TİTREMESİ   : kutular kareden kareye birkaç piksel oynar; uzakta 1 px = birkaç metre.
  3) TAKIM RENGİ        : K-means her karede yeniden çalışır; renk ve hakem ataması kareden kareye değişir.

Çözümler:
  1) HomografiFiltresi
     * H'ler matris olarak ortalanmaz (ölçek/işaret belirsiz, geometrik anlamı yok). Bunun yerine
       görüntüdeki sabit bir NOKTA IZGARASININ sahadaki karşılıkları ortalanır ve H bu ortalanmış
       eşleşmelerden yeniden kurulur → geometrik olarak anlamlı yumuşatma.
     * SIÇRAMA REDDİ: yeni H ızgarayı öncekine göre medyan 'sicrama_m' metreden fazla kaydırıyorsa
       kullanılmaz (önceki H ile devam). Aynı yönde 'sabir' kare üst üste ısrar ederse bu gerçek bir
       kamera hareketidir → kabul edilir.
  2) OyuncuTakipci (ByteTrack kimlikleri üzerine)
     * Her kimliğin saha konumu üstel ortalama ile yumuşatılır.
     * Tek karede 'kapi_m' metreden büyük sıçrama → ölçüm yok sayılır (kimlik karışması / kötü kutu).
     * Birkaç kare görünmeyen oyuncu son konumunda tutulur (kısa kapanmalar).
  3) TakimAtayici
     * Sahnenin ilk karesinde K-means ile 2 takım merkezi (Lab) bulunur; sonraki karelerde her oyuncu
       en yakın merkeze atanır, merkezler yavaşça güncellenir → renkler kareden kareye sabit.
     * Her iki merkeze de uzak renk → "diger" (hakem vb.). Kimlik başına çoğunluk oyu.
     * ilk_oy > 1 ise yeni bir izin takımı ancak o kadar oy birikince gösterilir (varsayılan 1: hemen).
  4) KimlikEsleyici (ByteTrack'ten sonra; varsayılan KAPALI, bkz. docs/results.md §8.1)
     * Kalabalıkta ByteTrack oyuncuyu kaybedip ona YENİ kimlik verir. Yeni kimliğin oy geçmişi olmadığından
       rengi tek karenin forma ölçümüyle belirlenir ve aynı yerdeki nokta takım rengi değiştirir; eski
       kimlik de birkaç kare son konumunda tutulduğu için aynı yerde iki nokta görünür. Çözüm: az önce
       kaybolan bir kimliğin son SAHA konumunun yakınında beliren yeni kimlik onun devamı sayılır.
"""
from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

import pitch
from homografi import HomografiSonuc, isareti_duzelt, noktalari_donustur


def ema_olcekle(a: float, k: float) -> float:
    """
    FPS ÖLÇEKLEME. Bütün ayarlar 12 fps'de seçildi ve 'kare başına' tanımlı. İşlenen fps 12·k ise:
      * yeni değerin ağırlığı a olan EMA → kare başına 1 − (1 − a)^(1/k)  (aynı SÜREDE aynı unutma)
      * kare sayıları (bekleme, pencere, sabır) → round(n·k)               (aynı SÜRE)
      * kare başına hız eşiği (m/kare) → m / k                             (aynı m/sn)
    k = 1 → değerler değişmez (12 fps'deki ölçümlerle birebir aynı davranış).
    """
    return 1.0 - (1.0 - a) ** (1.0 / k)


def _n(n: int, k: float, en_az: int = 1) -> int:
    return max(en_az, round(n * k))


def _izgara(h: int, w: int) -> np.ndarray:
    """Görüntünün alt %70'ine yayılmış 6×4 nokta (saha genelde burada; ufuk üstte olabilir)."""
    xs = np.linspace(0.08 * w, 0.92 * w, 6)
    ys = np.linspace(0.35 * h, 0.95 * h, 4)
    return np.array([(x, y) for y in ys for x in xs], dtype=np.float64)


def _gecerli(p: np.ndarray) -> np.ndarray:
    return np.isfinite(p).all(1) & (np.abs(p[:, 0] - 52.5) < 150) & (np.abs(p[:, 1] - 34) < 120)


class KimlikEsleyici:
    """
    Saha konumuna göre KİMLİK DEVRİ (yeniden tanıma). ByteTrack kimliği (t.ek['id']) bu sınıfın kalıcı
    kimliğine çevrilir; sonraki sınıflar (TakimAtayici, OyuncuTakipci) yalnızca kalıcı kimliği görür.
      * Yeni bir ByteTrack kimliği belirdiğinde, BU KAREDE GÖRÜNMEYEN ve en fazla 'bekle' kare önce
        kaybolmuş kalıcı kimliklerden son konumu en yakın olan (en fazla 'esik_m' + kayıp süresince
        'hiz_ms' ile gidilebilecek yol, en çok 'en_cok_m') devralınır.
      * Eşleştirme açgözlü ve bire bir: en yakın çift önce.
      * Devralınmayan yeni kimlik yeni bir kalıcı kimlik olur (ByteTrack numarası aynen kullanılır).
    k = işlenen fps / 12 (bkz. ema_olcekle).
    """

    def __init__(self, bekle: int = 6, esik_m: float = 1.0, hiz_ms: float = 7.0, en_cok_m: float = 2.5,
                 k: float = 1.0):
        self.bekle = _n(bekle, k)
        self.esik_m, self.hiz_kare, self.en_cok_m = esik_m, hiz_ms / (12.0 * k), en_cok_m
        self.devir = 0              # toplam devralınan kimlik (sıfırlanmaz)
        self.sifirla()

    def sifirla(self):
        self.takma: dict[int, int] = {}                 # ByteTrack kimliği → kalıcı kimlik
        self.son: dict[int, tuple[np.ndarray, int]] = {}  # kalıcı kimlik → (son saha konumu, kare)
        self.kare = 0

    def konumlari_unut(self):
        """Homografi yeniden kurulduğunda: eski saha konumları geçersiz, kimlik eşlemeleri geçerli."""
        self.son.clear()

    def guncelle(self, tespitler) -> None:
        """t.ek['id'] yerinde kalıcı kimlikle değiştirilir (orijinali t.ek['bt_id'])."""
        self.kare += 1
        yeni, simdi = [], set()
        for t in tespitler:
            bt = t.ek.get("id")
            if bt is None or t.saha is None:
                continue
            t.ek["bt_id"] = bt
            if bt in self.takma and self.takma[bt] not in simdi:
                t.ek["id"] = self.takma[bt]
                simdi.add(t.ek["id"])
            elif bt in self.takma:
                # İki ByteTrack kimliği aynı kalıcı kimliğe düştü (eski iz geri geldi, devralan da duruyor):
                # ikincisi kendi numarasıyla ayrı bir kalıcı kimlik olur.
                self.takma[bt] = bt
                t.ek["id"] = bt
                simdi.add(bt)
            else:
                yeni.append(t)
        kayip = {kid: (p, f) for kid, (p, f) in self.son.items()
                 if kid not in simdi and 0 < self.kare - f <= self.bekle}
        ciftler = []
        for i, t in enumerate(yeni):
            p = np.array(t.saha)
            for kid, (q, f) in kayip.items():
                d = float(np.linalg.norm(p - q))
                if d <= min(self.en_cok_m, self.esik_m + self.hiz_kare * (self.kare - f)):
                    ciftler.append((d, i, kid))
        alinan_t, alinan_k = set(), set()
        for d, i, kid in sorted(ciftler):
            if i in alinan_t or kid in alinan_k:
                continue
            alinan_t.add(i), alinan_k.add(kid)
            self.takma[yeni[i].ek["bt_id"]] = kid
            yeni[i].ek["id"] = kid
            self.devir += 1
        for i, t in enumerate(yeni):
            if i not in alinan_t:
                self.takma[t.ek["bt_id"]] = t.ek["bt_id"]
        for t in tespitler:
            if t.ek.get("id") is not None and t.saha is not None:
                self.son[t.ek["id"]] = (np.array(t.saha, float), self.kare)
        for kid in [k for k, (_, f) in self.son.items() if self.kare - f > self.bekle]:
            del self.son[kid]


class HomografiFiltresi:
    def __init__(self, alfa: float = 0.5, sicrama_m: float = 3.0, sabir: int = 3, tolerans: int = 6,
                 sabir_ilk: int = 2, k: float = 1.0):
        # k = işlenen fps / 12 (bkz. ema_olcekle). sicrama_m bir HATA ölçüsüdür (tek karelik yanlış H'nin
        # ızgarayı kaydırdığı mesafe), hareket hızı değil → ölçeklenmez.
        self.alfa, self.sicrama_m = ema_olcekle(alfa, k), sicrama_m
        self.sabir, self.tolerans, self.sabir_ilk = _n(sabir, k), _n(tolerans, k), _n(sabir_ilk, k, 2)
        self.yeniden_kuruldu = False
        self.makulsuz = 0        # makullük kontrolüyle reddedilen homografi sayısı (sıfırlanmaz)
        self.reddedilen = 0      # toplam reddedilen sıçrama (sahne kesmesinde sıfırlanmaz)
        self.sifirla()

    def sifirla(self):
        self.kal = None          # şu an kullanılan (yumuşatılmış) homografi
        self.saha = None         # ızgaranın sahadaki yeri (yumuşatılmış)
        self.aday = []           # art arda reddedilen ama birbiriyle tutarlı yeni H'ler
        self.kayip = 0

    def _kur(self, saha: np.ndarray, kaynak: HomografiSonuc) -> HomografiSonuc | None:
        ok = _gecerli(saha)
        if ok.sum() < 4:
            return None
        H, _ = cv2.findHomography(self.izgara[ok], saha[ok], 0)
        if H is None:
            return None
        # findHomography ölçeği H[2,2] = 1 yapar ve bu işareti ters çevirebilir (H ile −H aynı dönüşüm,
        # ama noktalari_donustur işarete bakarak "kameranın arkası"nı eler → tüm noktalar NaN olur,
        # harita boş kalır). Ufuk görüntüdeki karelerde yaşadığımız sorunun aynısı → işareti düzelt.
        H = isareti_duzelt(H, self.izgara[ok])
        return HomografiSonuc(H, np.linalg.inv(H), kaynak.hata_metre, kaynak.hata_piksel,
                              kaynak.nokta_hatalari, kaynak.icerdeki)

    def guncelle(self, kal: HomografiSonuc | None, shape) -> HomografiSonuc | None:
        """
        Döner: bu karede kullanılacak homografi (None → harita çizme).
        self.yeniden_kuruldu: bu karede H sıfırdan kuruldu ya da büyük bir sıçrama kabul edildi →
        oyuncu konumlarının zamansal yumuşatması da sıfırlanmalı (eski konumlar artık geçersiz).
        """
        self.yeniden_kuruldu = False
        self.izgara = _izgara(*shape[:2])
        if kal is not None:
            # MAKULLÜK: yayın kamerası sahaya bakar → görüntünün alt kısmındaki ızgaranın ortası sahanın
            # içine ya da hemen yanına düşmeli. Saha dışına > 10 m düşüren H (ör. ayna simetrisi, yanlış
            # nokta numaraları) geçersiz sayılır.
            p = noktalari_donustur(kal.H, self.izgara)
            p = p[_gecerli(p)]
            if len(p) < 0.75 * len(self.izgara):          # ızgaranın dörtte birinden fazlası anlamsız yerde
                kal = None
                self.makulsuz += 1
            else:
                mx, my = np.median(p, axis=0)
                if not (-10 < mx < pitch.SAHA_UZUNLUK + 10 and -10 < my < pitch.SAHA_GENISLIK + 10):
                    kal = None
                    self.makulsuz += 1
        if kal is None:                                   # bu karede H yok → kısa süre öncekiyle devam
            self.kayip += 1
            if self.kayip > self.tolerans:
                self.sifirla()
            return self.kal
        self.kayip = 0
        yeni = noktalari_donustur(kal.H, self.izgara)
        if self.kal is None:
            # BAŞLANGIÇTA DA ISRAR: sahne kesmesinden sonraki ilk homografi sık sık yanlıştır (ölçüldü:
            # bir çekimin ilk H'si ızgarayı 46 m yanlış yere koydu ve filtre ona kilitlendi). Filtre ancak
            # 'sabir_ilk' ardışık homografi birbirini tutarsa başlar; o zamana kadar harita çizilmez.
            if _gecerli(yeni).sum() < 4:
                return None
            if self.aday:
                ok = _gecerli(yeni) & _gecerli(self.aday[-1])
                if ok.sum() < 4 or np.median(np.linalg.norm(yeni[ok] - self.aday[-1][ok], axis=1)) > self.sicrama_m:
                    self.aday = []
            self.aday.append(yeni)
            if len(self.aday) >= self.sabir_ilk:
                self.saha, self.kal, self.aday = yeni, self._kur(yeni, kal), []
                self.yeniden_kuruldu = True
            return self.kal
        ok = _gecerli(yeni) & _gecerli(self.saha)
        if ok.sum() < 4:
            return self.kal
        kayma = float(np.median(np.linalg.norm(yeni[ok] - self.saha[ok], axis=1)))
        if kayma > self.sicrama_m:
            # Sıçrama: tek kare hatası mı, gerçek kamera hareketi mi? Adaylar birbirini tutuyorsa gerçek.
            if self.aday and np.median(np.linalg.norm(yeni[ok] - self.aday[-1][ok], axis=1)) > self.sicrama_m:
                self.aday = []
            self.aday.append(yeni)
            if len(self.aday) >= self.sabir:
                self.saha, self.kal, self.aday = yeni, self._kur(yeni, kal), []
                self.yeniden_kuruldu = True             # gerçek kamera hareketi kabul edildi
            else:
                self.reddedilen += 1
            return self.kal
        self.aday = []
        self.saha = np.where(ok[:, None], self.alfa * yeni + (1 - self.alfa) * self.saha, yeni)
        self.kal = self._kur(self.saha, kal) or self.kal
        return self.kal


def _kapali(kutular: np.ndarray, oran: float = 0.2) -> np.ndarray:
    """Her kutu için: alanının 'oran'dan fazlası başka bir kutuyla örtüşüyor mu? (renk karışır)"""
    n = len(kutular)
    if n < 2:
        return np.zeros(n, bool)
    x1 = np.maximum(kutular[:, None, 0], kutular[None, :, 0]); y1 = np.maximum(kutular[:, None, 1], kutular[None, :, 1])
    x2 = np.minimum(kutular[:, None, 2], kutular[None, :, 2]); y2 = np.minimum(kutular[:, None, 3], kutular[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    np.fill_diagonal(kes, 0)
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    return kes.max(1) > oran * np.maximum(alan, 1e-9)


class FormaModeli:
    """
    İki takımın forma modeli ve iz başına GÜNCEL KANIT birikimi (oyuncu.forma_tanimi histogramlarıyla).
      1) ÖĞRENME: çekim boyunca, önü kapalı olmayan oyuncuların tanımları birikir; K-means (k=2) ile iki takım
         merkezi bulunur ve yeni örneklerle tazelenir (merkezlerin adı A/B korunur).
      2) KANIT: l = (B'ye uzaklık − A'ya uzaklık) / (merkezler arası uzaklığın yarısı), [−1, 1]. + → A, − → B.
      3) KARAR: takipçi yan yana geçen iki oyuncunun kimliğini karıştırabilir; o zaman eski oylar yanlıştır.
         Bu yüzden net ve önü açık bir karşı kanıt kararı HEMEN çevirir, zayıf kanıt yavaş birikir,
         belirsiz ya da kapalı kare kararı değiştirmez.
      4) AYKIRI: formasının iki takıma da uzaklığı takım içi tipik uzaklığın 'aykiri' katını geçen iz → "diger"
         (hakem, kaleci, top toplayıcı).
    Ayarlar eğitim ve doğrulama maçlarında seçildi (docs/results.md §8.6).
    """

    def __init__(self, k: float = 1.0, unut: float = 0.75, guclu: float = 0.6, zayif: float = 0.3,
                 acik: float = 0.6, kismi: float = 0.35, esik: float = 0.35, aykiri: float = 1.9, depo: int = 700):
        self.unut, self.uz_a = unut ** (1 / k), ema_olcekle(0.2, k)
        self.guclu, self.zayif, self.acik, self.kismi = guclu, zayif, acik, kismi
        self.esik, self.aykiri, self.depo = esik, aykiri, depo
        self.ilk, self.aralik = _n(12, k), _n(6, k)
        self.sifirla()

    def sifirla(self):
        self.ornek: deque = deque(maxlen=self.depo)
        self.merkez = None                      # (2, n) takım merkezleri
        self.ici = 1.0                          # takım içi tipik uzaklık
        self.kanit: dict[int, float] = {}       # iz → birikmiş kanıt
        self.karar: dict[int, int] = {}         # iz → +1 (A) / −1 (B)
        self.uzak: dict[int, float] = {}        # iz → en yakın merkeze ortalama uzaklık
        self.kare = 0

    def ogren(self, tanimlar) -> None:
        """tanimlar: bu karede önü açık, rolü oyuncu olan kişilerin forma tanımları."""
        self.ornek.extend(tanimlar)
        self.kare += 1
        if (self.kare > self.ilk and self.kare % self.aralik) or len(self.ornek) < 8:
            return
        X = np.array(self.ornek)
        C = self.merkez
        if C is None:
            cv2.setRNGSeed(0)
            C = cv2.kmeans(X, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4), 10,
                           cv2.KMEANS_PP_CENTERS)[2]
        for _ in range(8):
            d = np.linalg.norm(X[:, None] - C[None], axis=2)
            e = d.argmin(1)
            say = np.bincount(e, minlength=2)
            if say.min() < 3:
                return
            C = np.array([X[e == i].mean(0) for i in (0, 1)])
        if self.merkez is None and say.min() < 0.2 * len(X):
            return                              # görüntüde tek takım baskın: sonraki kareyi bekle
        ara = float(np.linalg.norm(C[0] - C[1]))
        if self.merkez is not None and np.linalg.norm(C - self.merkez, axis=1).max() > 0.3 * ara:
            self.kanit.clear(), self.karar.clear(), self.uzak.clear()   # takımlar yeniden tanımlandı: eski kanıt geçersiz
        self.merkez = C
        self.ici = max(float(np.median(d.min(1))), 0.1 * ara)   # taban: çok benzer ölçümlerde eşik aşırı daralmasın

    def etiket(self, tid, tanim, gorunen: float) -> str:
        d = np.linalg.norm(self.merkez - tanim, axis=1)
        ara = float(np.linalg.norm(self.merkez[0] - self.merkez[1])) + 1e-6
        l = float(np.clip((d[1] - d[0]) / (0.5 * ara), -1, 1)) if gorunen > 0 else 0.0
        if tid is None:
            return "takim_A" if l > 0 else "takim_B"
        s = self.kanit.get(tid, 0.0)
        if gorunen >= self.acik and abs(l) >= self.guclu:
            s = l if s * l < 0 else float(np.clip(s * self.unut + l, -3, 3))
        elif gorunen >= self.kismi and abs(l) >= self.zayif:
            s = s * self.unut + 0.5 * gorunen * l
        self.kanit[tid] = s
        if gorunen >= self.acik:
            self.uzak[tid] = (1 - self.uz_a) * self.uzak.get(tid, d.min()) + self.uz_a * d.min()
        m = self.karar.get(tid)
        if m is None or (s * m < 0 and abs(s) > self.esik):
            self.karar[tid] = m = 1 if (s or l) > 0 else -1
        if self.uzak.get(tid, 0.0) > self.aykiri * self.ici:
            return "diger"
        return "takim_A" if m > 0 else "takim_B"


class TakimAtayici:
    """
    kararli=True (varsayılan) — kararları KARE değil İZ (takip kimliği) düzeyinde verir:
      1) ROL KARARI: tespit modeli rolü (oyuncu/kaleci/hakem) her karede yeniden tahmin eder ve
         arada yanılır. Rol, izin son ~5 saniyesindeki tahminlerden asimetrik bir eşikle belirlenir
         (bkz. _rol): hakem birkaç karede "oyuncu" dense bile hakem kalır (haritada gizli).
      2) KAPANMA KONTROLÜ: kutusu başka kutuyla belirgin örtüşen oyuncunun o karedeki forma rengi
         (iki formanın karışımı) takım oylamasına KATILMAZ.
      3) Uzun takım oylaması (son 'oy' kare) + HİSTEREZİS: etiket ancak yeni aday mevcut etiketi
         'fark' oy geçerse değişir.
    kararli=False — önceki davranış (karşılaştırma için).
    forma=True (varsayılan) — takım kararı FormaModeli ile verilir (2 ve 3'ün yerine); rol kuralları aynı kalır.
    Tespitlerde forma tanımı (t.ek['forma']) yoksa eski tek renk + oylama yöntemi kullanılır.
    """

    EN_COK_HAKEM = 3            # orta hakem + 2 yardımcı

    def __init__(self, guncelleme: float = 0.05, diger_carpan: float = 3.5, oy: int = 30,
                 kararli: bool = True, fark: int = 4, rol_esik: float = 0.25, kaleci_m: float = 25.0,
                 hakem_renk_m: float = 15.0, rol_pencere: int = 60, ilk_oy: int = 1, k: float = 1.0,
                 forma: bool = True):
        # k = işlenen fps / 12 (bkz. ema_olcekle): EMA'lar ve kare sayıları aynı SÜREYE denk gelsin.
        self.guncelleme, self.diger_carpan, self.kararli = ema_olcekle(guncelleme, k), diger_carpan, kararli
        self.fark = _n(fark, k)
        # Yeni iz: takım ancak 'ilk_oy' (kapanmasız) oy birikince gösterilir; tek karelik ölçüm
        # (kapanma, gölge) yeni bir noktayı öbür takımın rengine boyamasın. kararli=False → 1.
        self.ilk_oy = _n(ilk_oy, k) if kararli else 1
        self.rol_esik, self.kaleci_m, self.hakem_renk_m = rol_esik, kaleci_m, hakem_renk_m
        # Rol, izin son 'rol_pencere' karesinden (~5 sn) belirlenir: tüm geçmiş kullanılırsa
        # takipçinin hakem↔oyuncu kimlik karışmasından sonra oyuncu izin sonuna kadar "hakem" kalırdı.
        self.rol_pencere, self.rol_en_az = _n(rol_pencere, k), _n(3, k)
        self.renk_a = ema_olcekle(0.1, k)          # iz rengi ve hakem rengi ortalamalarının ağırlığı
        self.kaleci_reddi = Counter()   # hangi kural kaç iz-karede "kaleci"yi düzeltti (sıfırlanmaz)
        self.hakem_rengi = None         # hakem forması rengi (Lab); aynı maçta sahne kesmesinde de geçerli
        self.oy = _n(oy if kararli else 15, k)
        self.forma = FormaModeli(k) if forma and kararli else None
        self.sifirla()

    def sifirla(self):
        # Takım renkleri her çekimde yeniden öğrenilir: ışık ve kamera değişince aynı forma farklı görünür
        # (kalıcı tutmak denendi: ikinci çekimde beyaz formalar "diğer"e düştü). Kötü başlangıç
        # (iki merkezin aynı takıma oturması) ayrıklık kontrolüyle engellenir (bkz. ata).
        self.merkez = None       # (2, 3) Lab
        self.yayilim = None      # takım içi tipik renk uzaklığı
        self.oylar: dict[int, deque] = {}
        self.rol_gecmis: dict[int, deque] = {}
        self.renk_ort: dict[int, np.ndarray] = {}   # iz → ortalama forma rengi (Lab, kapanmasız kareler)
        self.secili: dict[tuple, str] = {}       # (tür, iz) → şu an gösterilen etiket (histerezis için)
        self.renk_goster: dict[str, np.ndarray] = {}   # takım → haritadaki renk (Lab ortalaması)
        if self.forma:
            self.forma.sifirla()

    def _rol(self, say: Counter) -> str:
        """
        ASİMETRİK ROL KURALI. Val karelerinde (v3 modeli): gerçek oyuncuya %6 "hakem", %7 "kaleci"
        deniyor; gerçek hakeme %74 "hakem", kaleciye %57 "kaleci". Model rolü KAÇIRMAYA yatkın ama
        nadiren UYDURUYOR → çoğunluk oyu hakemleri oyuncu sayar. Kural: izin son penceresinde en az
        'rol_esik' oranında (ve en az 3 kez) hakem denmişse hakem; kaleci için aynı. Oyuncunun yanlış
        tahmin oranı (%6–7) bu eşiğin çok altında → 30 karelik bir oyuncu izinin eşiği tesadüfen
        aşma olasılığı çok küçük (binom).
        """
        n = sum(say.values())
        for rol in ("hakem", "kaleci"):
            if say[rol] >= max(self.rol_en_az, self.rol_esik * n):
                return rol
        return "oyuncu"

    def _karar(self, tur: str, tid: int, oylar: deque) -> str:
        """
        HİSTEREZİS: etiket ancak yeni aday, mevcut etiketi oy sayısında 'fark' kadar geçerse değişir.
        (Oy sayısı azken başa baş çoğunluğun kareden kareye dönüp durmasını engeller.)
        """
        say = Counter(oylar)
        aday, n = say.most_common(1)[0]
        mevcut = self.secili.get((tur, tid))
        if mevcut is None or not self.kararli or n >= say.get(mevcut, 0) + self.fark:
            self.secili[(tur, tid)] = mevcut = aday
        return mevcut

    @staticmethod
    def _lab(bgr) -> np.ndarray:
        return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)

    def _hakem_kaleci_ayir(self, kisiler) -> None:
        """
        Hakem ve kaleci ikisi de takımlardan farklı renk giyer; model ikisini karıştırabilir.
        Üç futbol bilgisi kullanılır (sırayla):
          a) KONUM: kaleci kendi ceza sahası çevresindedir. Kaleye 'kaleci_m' metreden uzakta
             "kaleci" denen kişi → hakem (gizli).
          b) HAKEM RENGİ: güvenle hakem denen izlerin forma renginden bir "hakem rengi" öğrenilir
             (sahne boyunca). Rengi buna 'hakem_renk_m' (Lab) mesafeden yakın "kaleci" → hakem.
          c) BENZERSİZLİK: her yarı sahada en fazla bir kaleci olur. Birden fazla aday varsa
             kale çizgisine EN YAKIN olan kaleci kalır, diğerleri → diger (soluk gösterilir).
        """
        hakem_renk = [self.renk_ort[t.ek["id"]] for t in kisiler
                      if t.sinif == "hakem" and t.ek.get("id") in self.renk_ort]
        if hakem_renk:                                                      # (b) referans rengi güncelle
            m = np.mean(hakem_renk, axis=0)
            a = self.renk_a
            self.hakem_rengi = m if self.hakem_rengi is None else (1 - a) * self.hakem_rengi + a * m
        for t in kisiler:
            if t.sinif != "kaleci" or t.saha is None:
                continue
            if self.kaleci_m < t.saha[0] < pitch.SAHA_UZUNLUK - self.kaleci_m:               # (a)
                t.sinif = "hakem"           # orta sahadaki "kaleci" neredeyse her zaman hakemdir → gizli
                self.kaleci_reddi["konum"] += 1
                continue
            renk = self.renk_ort.get(t.ek.get("id"))
            if self.hakem_rengi is not None and renk is not None and \
                    np.linalg.norm(renk - self.hakem_rengi) < self.hakem_renk_m:              # (b)
                t.sinif = "hakem"
                self.kaleci_reddi["renk"] += 1
        for sol in (True, False):                                           # (c) yarı saha başına bir kaleci
            adaylar = [t for t in kisiler if t.sinif == "kaleci" and t.saha is not None
                       and (t.saha[0] < pitch.SAHA_UZUNLUK / 2) == sol]
            if len(adaylar) > 1:
                cizgiye = (lambda t: t.saha[0]) if sol else (lambda t: pitch.SAHA_UZUNLUK - t.saha[0])
                for t in sorted(adaylar, key=cizgiye)[1:]:
                    t.sinif = "diger"
                    self.kaleci_reddi["benzersizlik"] += 1

    def ata(self, tespitler) -> None:
        """
        Kişiler için t.sinif = takim_A / takim_B / diger / kaleci / hakem, oyunculara t.ek['takim_renk'].
        """
        kisiler = [t for t in tespitler if t.sinif != "top"]
        ham_oyuncu = {id(t) for t in kisiler if t.sinif == "oyuncu"}        # modelin bu karedeki kendi kararı
        if self.kararli:
            kap = _kapali(np.array([t.kutu for t in kisiler], float).reshape(-1, 4))
            for t, kp in zip(kisiler, kap):                                 # 1) rol kararı (izin tüm geçmişi)
                tid = t.ek.get("id")
                if tid is not None:
                    gecmis = self.rol_gecmis.setdefault(tid, deque(maxlen=self.rol_pencere))
                    gecmis.append(t.sinif)
                    t.sinif = self._rol(Counter(gecmis))
                    if t.renk_bgr is not None and not kp:                   # izin ortalama forma rengi
                        lab = self._lab(t.renk_bgr)
                        m = self.renk_ort.get(tid)
                        self.renk_ort[tid] = lab if m is None else (1 - self.renk_a) * m + self.renk_a * lab
            self._hakem_kaleci_ayir(kisiler)
        oyuncular = [t for t in kisiler if t.sinif == "oyuncu" and t.renk_bgr is not None]
        for t in kisiler:                       # kaleci/hakem/diger takım rengi almaz (sınıf rengiyle çizilir)
            if t.sinif not in ("oyuncu",) and not t.sinif.startswith("takim"):
                t.ek.pop("takim_renk", None)
        if self.forma and any("forma" in t.ek for t in kisiler):
            self._forma_ile_ata([t for t in kisiler if "forma" in t.ek], ham_oyuncu)
            return
        if not oyuncular:
            return
        kapali = (_kapali(np.array([t.kutu for t in oyuncular], float)) if self.kararli
                  else np.zeros(len(oyuncular), bool))                      # 2) kapanma
        lab = np.array([self._lab(t.renk_bgr) for t in oyuncular])
        if self.merkez is None:
            temiz = lab[~kapali] if (~kapali).sum() >= 6 else lab
            if len(temiz) < 6:
                return
            cv2.setRNGSeed(0)
            kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
            _, e, m = cv2.kmeans(temiz, 2, None, kriter, 10, cv2.KMEANS_PP_CENTERS)
            d = np.linalg.norm(temiz - m[e.ravel()], axis=1)
            yayilim = max(8.0, float(np.median(d)))
            # Merkezleri ancak iki küme gerçekten ayrıksa kur: aradaki mesafe takım içi yayılımın en az
            # 2 katı ve her kümede en az 3 oyuncu. Değilse (ör. karede tek takım baskın) sonraki kareyi bekle.
            if self.kararli and (np.linalg.norm(m[0] - m[1]) < 2 * yayilim or np.bincount(e.ravel(), minlength=2).min() < 3):
                return
            self.merkez, self.yayilim = m, yayilim
        d = np.linalg.norm(lab[:, None, :] - self.merkez[None], axis=2)      # (n, 2)
        en_yakin = d.argmin(1)
        diger = d.min(1) > self.diger_carpan * self.yayilim
        for k in (0, 1):                                                    # merkezleri yavaşça güncelle
            sec = (en_yakin == k) & ~diger & ~kapali
            if sec.any():
                self.merkez[k] = (1 - self.guncelleme) * self.merkez[k] + self.guncelleme * lab[sec].mean(0)
        for t, k, dg, kp in zip(oyuncular, en_yakin, diger, kapali):
            etiket = "diger" if dg else ("takim_A" if k == 0 else "takim_B")
            tid = t.ek.get("id")
            if tid is not None:                                             # 3) iz başına çoğunluk oyu
                oylar = self.oylar.setdefault(tid, deque(maxlen=self.oy))
                if not kp or not oylar:                                     # kapalı karenin rengi oy değil
                    oylar.append(etiket)
                if len(oylar) < self.ilk_oy and ("takim", tid) not in self.secili:
                    etiket = "oyuncu"                                       # henüz karar yok: soluk çizilir
                else:
                    etiket = self._karar("takim", tid, oylar)
            t.sinif = etiket
        renk = {}
        for k, ad in ((0, "takim_A"), (1, "takim_B")):
            lab_m = np.clip(self.merkez[k], 0, 255).astype(np.uint8).reshape(1, 1, 3)
            renk[ad] = tuple(int(c) for c in cv2.cvtColor(lab_m, cv2.COLOR_LAB2BGR).reshape(3))
        renk["diger"] = (40, 40, 40)
        for t in oyuncular:
            if t.sinif in renk:
                t.ek["takim_renk"] = renk[t.sinif]
            else:
                t.ek.pop("takim_renk", None)

    def _forma_ile_ata(self, kisiler, ham_oyuncu) -> None:
        """
        Takım kararını FormaModeli verir; takımlar öğrenilene kadar oyuncu "oyuncu" (soluk) kalır.
        HAKEM SAYISI: rol modeli bazı formaları (ör. sarı) hakem sanıp bütün takımı gizleyebilir. Sahada en fazla
        EN_COK_HAKEM hakem olur; daha fazlası varsa "hakem" denenlerden forması bir takıma uyanlar oyuncudur.
        """
        hakemler = [t for t in kisiler if t.sinif == "hakem"]
        supheli = {id(t) for t in hakemler} if len(hakemler) > self.EN_COK_HAKEM else set()
        oyuncular = [t for t in kisiler if t.sinif in ("oyuncu", "diger") or id(t) in supheli]
        self.forma.ogren([t.ek["forma"] for t in oyuncular if (id(t) in ham_oyuncu or id(t) in supheli)
                          and t.ek["forma_gorunen"] > 0.8 and t.guven > 0.4])
        for t in oyuncular:
            t.ek.pop("takim_renk", None)
            if self.forma.merkez is not None:
                e = self.forma.etiket(t.ek.get("id"), t.ek["forma"], t.ek["forma_gorunen"])
                if not (id(t) in supheli and e == "diger"):                 # takıma uymayan "hakem" hakem kalır
                    t.sinif = e
        for ad in ("takim_A", "takim_B"):                                   # haritadaki renk: takımın forma rengi
            lab = [self._lab(t.renk_bgr) for t in oyuncular
                   if t.sinif == ad and t.renk_bgr is not None and t.ek["forma_gorunen"] > 0.8]
            if lab:
                m, y = self.renk_goster.get(ad), np.median(lab, axis=0)
                self.renk_goster[ad] = y if m is None else (1 - self.guncelleme) * m + self.guncelleme * y
        renk = {ad: tuple(int(c) for c in cv2.cvtColor(np.clip(m, 0, 255).astype(np.uint8).reshape(1, 1, 3),
                                                      cv2.COLOR_LAB2BGR).reshape(3))
                for ad, m in self.renk_goster.items()} | {"diger": (40, 40, 40)}
        for t in oyuncular:
            if t.sinif in renk:
                t.ek["takim_renk"] = renk[t.sinif]


class OyuncuTakipci:
    """
    HIZA DUYARLI YUMUŞATMA ("One-Euro" filtresi fikri): sabit katsayılı EMA ya titrer (β büyük) ya geç
    kalır (β küçük). Çözüm: katsayıyı harekete göre ayarlamak. Yeni ölçüm mevcut konumdan d metre
    uzaksa  β_etkin = β + (1 − β) · min(1, d / hiz_m).  Duran/yavaş oyuncu (d ≈ gürültü, ~0.2 m) → güçlü
    yumuşatma; koşan oyuncu (12 fps'de ~0.7 m/kare) → zayıf yumuşatma, az gecikme.
    hiz_m = None → sabit β (önceki davranış).
    """

    def __init__(self, beta: float = 0.4, kapi_m: float = 4.0, bekle: int = 6, iz: int = 18,
                 hiz_m: float | None = 1.0, k: float = 1.0):
        # k = işlenen fps / 12 (bkz. ema_olcekle). hiz_m kare başına mesafe → m/k (aynı m/sn eşiği);
        # kapi_m tek karelik HATA eşiği (yanlış eşleşme), hareket değil → ölçeklenmez.
        self.beta, self.kapi_m = ema_olcekle(beta, k), kapi_m
        self.bekle, self.iz_uzunluk, self.atla = _n(bekle, k), _n(iz, k), _n(2, k)
        self.hiz_m = hiz_m / k if hiz_m else hiz_m
        self.sifirla()

    def sifirla(self):
        self.izler: dict[int, dict] = {}
        self.kare = 0

    def guncelle(self, tespitler) -> list[dict]:
        """
        tespitler: saha konumu (t.saha) ve kimliği (t.ek['id']) dolu Tespit'ler.
        Döner: haritada çizilecek [{'x','y','sinif','renk','id','iz'}] (yumuşatılmış).
        """
        self.kare += 1
        for t in tespitler:
            tid = t.ek.get("id")
            if tid is None or t.saha is None:
                continue
            p = np.array(t.saha)
            iz = self.izler.get(tid)
            if iz is None:
                self.izler[tid] = {"p": p, "son": self.kare, "atlanan": 0, "t": t,
                                   "gecmis": deque([p.copy()], maxlen=self.iz_uzunluk)}
                continue
            sicradi = np.linalg.norm(p - iz["p"]) > self.kapi_m
            if sicradi and iz["atlanan"] < self.atla:
                iz["atlanan"] += 1                         # tek karelik saçma sıçrama → yok say
                iz["son"] = self.kare
                continue
            # Sıçrama ısrar ettiyse gerçektir (ör. kimlik düzeldi): ortalamayla yavaşça kaydırma, doğrudan atla.
            a = 1.0 if (t.sinif == "top" or sicradi) else self.beta   # top hızlı: yumuşatma yok
            if a < 1.0 and self.hiz_m:
                a = self.beta + (1 - self.beta) * min(1.0, float(np.linalg.norm(p - iz["p"])) / self.hiz_m)
            if sicradi:
                iz["gecmis"].clear()
            iz["p"] = a * p + (1 - a) * iz["p"]
            iz["son"], iz["atlanan"], iz["t"] = self.kare, 0, t
            iz["gecmis"].append(iz["p"].copy())
        for tid in [k for k, v in self.izler.items() if self.kare - v["son"] > self.bekle]:
            del self.izler[tid]
        return [{"x": float(v["p"][0]), "y": float(v["p"][1]), "sinif": v["t"].sinif, "id": tid,
                 "renk": v["t"].ek.get("takim_renk"), "iz": list(v["gecmis"])}
                for tid, v in self.izler.items()]
