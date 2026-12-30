"""
izleyici.py — ByteTrack takibi, kendi uygulamamız (Ultralytics'e bağımlı değil)
===============================================================================

Zhang ve diğ. (2022), "ByteTrack: Multi-Object Tracking by Associating Every Detection Box". Makaledeki yöntem:
  1) Her izin yeni karedeki yeri KALMAN FİLTRESİYLE tahmin edilir (sabit hız varsayımı).
  2) Güveni yüksek tespitler izlerle örtüşmeye (IoU) göre eşleştirilir (Macar algoritması: toplam maliyet en az).
  3) Eşleşmeyen izler bu kez DÜŞÜK güvenli tespitlerle denenir: kısmen kapanan oyuncunun güveni düşer ama yok olmaz.
  4) Yine eşleşmeyen iz 'tampon' kare boyunca bekler; sonra silinir. Eşleşmeyen yüksek güvenli tespit yeni iz olur
     (ilk kare dışında iki kare üst üste görülünce kimlik alır: tek karelik hatalar iz olmasın).
Eşikler, YOLO hattında kullanılan ByteTrack ayarıyla aynıdır; ikisi aynı tespitlerle karşılaştırılabilsin.

Durum vektörü: [merkez x, merkez y, en/boy, boy] ve hızları. Gürültü, kutunun boyuyla orantılıdır (büyük = yakın oyuncu).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

KONUM_G, HIZ_G = 1 / 20, 1 / 160                    # makalenin kullandığı gürültü katsayıları (boya oranla)


def _olcum(kutu) -> np.ndarray:
    x1, y1, x2, y2 = kutu
    h = max(y2 - y1, 1e-3)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / h, h])


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ust, alt = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    kes = np.clip(alt - ust, 0, None).prod(2)
    alan = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    return kes / (alan(a)[:, None] + alan(b)[None] - kes + 1e-9)


class _Iz:
    F = np.eye(8) + np.eye(8, k=4)                  # konum += hız

    def __init__(self, kutu, guven: float, kare: int):
        z = _olcum(kutu)
        h = z[3]
        self.m = np.r_[z, np.zeros(4)]
        self.P = np.diag(np.square([2 * KONUM_G * h, 2 * KONUM_G * h, 1e-2, 2 * KONUM_G * h,
                                    10 * HIZ_G * h, 10 * HIZ_G * h, 1e-5, 10 * HIZ_G * h]))
        self.guven, self.son, self.id, self.kayip = guven, kare, None, False

    def ilerlet(self):
        if self.kayip:
            self.m[7] = 0.0                         # kayıp izin boyu büyüyüp küçülmesin
        h = self.m[3]
        Q = np.diag(np.square([KONUM_G * h, KONUM_G * h, 1e-2, KONUM_G * h, HIZ_G * h, HIZ_G * h, 1e-5, HIZ_G * h]))
        self.m = self.F @ self.m
        self.P = self.F @ self.P @ self.F.T + Q

    def guncelle(self, kutu, guven: float, kare: int):
        h = self.m[3]
        S = self.P[:4, :4] + np.diag(np.square([KONUM_G * h, KONUM_G * h, 1e-1, KONUM_G * h]))
        K = np.linalg.solve(S, self.P[:4]).T
        self.m = self.m + K @ (_olcum(kutu) - self.m[:4])
        self.P = self.P - K @ S @ K.T
        self.guven, self.son, self.kayip = guven, kare, False

    @property
    def kutu(self) -> np.ndarray:
        x, y, o, h = self.m[:4]
        return np.array([x - o * h / 2, y - h / 2, x + o * h / 2, y + h / 2])


class ByteTrack:
    def __init__(self, yuksek=0.25, dusuk=0.1, yeni=0.25, tampon=30, esik=0.8):
        self.yuksek, self.dusuk, self.yeni, self.tampon, self.esik = yuksek, dusuk, yeni, tampon, esik
        self.sifirla()

    def sifirla(self):
        self.izler: list[_Iz] = []
        self.kare, self.sayac = 0, 0

    def _esle(self, izler, kutular, guven, esik, guvenle: bool):
        """Döner: (eşleşen (iz, tespit) çiftleri, eşleşmeyen izler, eşleşmeyen tespitler)."""
        if not izler or not len(kutular):
            return [], list(range(len(izler))), list(range(len(kutular)))
        benzer = _iou(np.array([i.kutu for i in izler]), kutular)
        maliyet = 1 - (benzer * guven[None] if guvenle else benzer)
        # Eşiğin üstündeki eşleşme, eşleşmemekten pahalıya getirilir → en iyi atama onları kullanmaz
        n, m = maliyet.shape
        buyuk = np.full((n + m, n + m), esik / 2)
        buyuk[:n, :m], buyuk[n:, m:] = maliyet, 0.0
        a, b = linear_sum_assignment(buyuk)
        cift = [(i, j) for i, j in zip(a, b) if i < n and j < m and maliyet[i, j] <= esik]
        ei, ej = {i for i, _ in cift}, {j for _, j in cift}
        return cift, [i for i in range(n) if i not in ei], [j for j in range(m) if j not in ej]

    def guncelle(self, kutular: np.ndarray, guven: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        """Döner: bu karede görülen izler [(tespit sırası, kimlik, Kalman ile düzeltilmiş kutu)]."""
        self.kare += 1
        kutular, guven = np.asarray(kutular, float).reshape(-1, 4), np.asarray(guven, float)
        kimlik: list[int | None] = [None] * len(kutular)
        ust, alt = np.where(guven >= self.yuksek)[0], np.where((guven > self.dusuk) & (guven < self.yuksek))[0]
        kesin, aday = [i for i in self.izler if i.id is not None], [i for i in self.izler if i.id is None]
        for i in kesin:
            i.ilerlet()

        def isle(cift, izler, idx):
            for a, b in cift:
                j = int(idx[b])
                izler[a].guncelle(kutular[j], guven[j], self.kare)
                if izler[a].id is None:
                    self.sayac += 1
                    izler[a].id = self.sayac
                kimlik[j] = izler[a].id

        cift, bos_iz, bos_t = self._esle(kesin, kutular[ust], guven[ust], self.esik, True)
        isle(cift, kesin, ust)
        kalan = [kesin[i] for i in bos_iz]
        izlenen = [i for i in kalan if not i.kayip]                       # ikinci tur: yalnızca az önce görülen izler
        cift, bos_iz, _ = self._esle(izlenen, kutular[alt], guven[alt], 0.5, False)
        isle(cift, izlenen, alt)
        for i in bos_iz:
            izlenen[i].kayip = True
        ust = ust[bos_t]
        cift, bos_iz, bos_t = self._esle(aday, kutular[ust], guven[ust], 0.7, True)
        isle(cift, aday, ust)
        silinen = {id(aday[i]) for i in bos_iz}
        for j in ust[bos_t]:
            if guven[j] >= self.yeni:
                iz = _Iz(kutular[j], guven[j], self.kare)
                if self.kare == 1:
                    self.sayac += 1
                    iz.id = kimlik[j] = self.sayac
                self.izler.append(iz)
        self.izler = [i for i in self.izler if id(i) not in silinen and self.kare - i.son <= self.tampon]
        self._kopyalari_at()
        yer = {i.id: i.kutu for i in self.izler if i.id is not None and not i.kayip}
        return [(j, k, yer[k]) for j, k in enumerate(kimlik) if k in yer]

    def _kopyalari_at(self):
        """Kayıp bir iz, görülen bir izle neredeyse aynı yerdeyse (IoU > 0.85) aynı oyuncudur: kayıp olan silinir."""
        gor, kay = [i for i in self.izler if not i.kayip], [i for i in self.izler if i.kayip]
        if gor and kay:
            ayni = _iou(np.array([i.kutu for i in kay]), np.array([i.kutu for i in gor])).max(1) > 0.85
            at = {id(i) for i, a in zip(kay, ayni) if a}
            self.izler = [i for i in self.izler if id(i) not in at]
