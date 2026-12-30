"""
rcnn.py — Oyuncu / kaleci / hakem / top tespiti: Faster R-CNN (torchvision, BSD-3 lisansı)
=========================================================================================

NEDEN İKİNCİ BİR DEDEKTÖR?  YOLO'yu veren Ultralytics kütüphanesi AGPL-3.0 lisanslıdır: ürün dağıtılırsa kaynak kod
açılmalı ya da ücretli lisans alınmalıdır. torchvision'ın lisansı (BSD-3) kapalı ürüne de izin verir.

FASTER R-CNN iki aşamalıdır:
  1) Bölge önerici (RPN): "burada bir nesne olabilir" dediği ~1000 aday kutu üretir.
  2) Her aday için özellikler kesilip alınır (RoIAlign); ikinci bir ağ sınıfı ve kutunun ince ayarını tahmin eder.
YOLO ikisini tek adımda yapar; bu yüzden daha hızlıdır.

SINIF BAŞLANGICI: COCO modelinin son katmanında 91 sınıf vardır. Rastgele başlamak yerine oyuncu, kaleci ve hakem
satırları COCO'nun 'person' satırından, top 'sports ball' satırından kopyalanır (az veriyle eğitim daha kararlı olur).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

SINIFLAR = ["oyuncu", "kaleci", "hakem", "top"]          # ağda 0 = arka plan, sonra bu sıra
COCO_KARSILIK = [0, 1, 1, 1, 37]                         # torchvision COCO numaraları: 1 person, 37 sports ball
KISI_NMS = 0.65                                          # iki kişi kutusu bundan çok örtüşüyorsa aynı kişidir


def ag_kur(coco: Path | None = None, min_size=1080, max_size=1920) -> torch.nn.Module:
    """coco verilirse COCO ağırlıklarından başlar ve son katmanı 4 role indirger; verilmezse boş ağ döner."""
    m = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91, min_size=min_size, max_size=max_size,
                                   box_score_thresh=0.001, box_detections_per_img=300)
    if coco is not None:
        m.load_state_dict(torch.load(coco, map_location="cpu", weights_only=True))
    eski = m.roi_heads.box_predictor
    yeni = FastRCNNPredictor(eski.cls_score.in_features, len(SINIFLAR) + 1)
    if coco is not None:
        with torch.no_grad():
            kutu = [4 * c + i for c in COCO_KARSILIK for i in range(4)]
            yeni.cls_score.weight.copy_(eski.cls_score.weight[COCO_KARSILIK]); yeni.cls_score.bias.copy_(eski.cls_score.bias[COCO_KARSILIK])
            yeni.bbox_pred.weight.copy_(eski.bbox_pred.weight[kutu]); yeni.bbox_pred.bias.copy_(eski.bbox_pred.bias[kutu])
    m.roi_heads.box_predictor = yeni
    return m


def tensore(goruntu: np.ndarray) -> torch.Tensor:
    """BGR uint8 → RGB [0, 1] (3, H, W)."""
    return torch.from_numpy(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


def coz(cikti: dict, guven: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ağ çıktısı → (kutular, güven, sınıf no 0–3). Faster R-CNN aynı kişiye hem 'oyuncu' hem 'hakem' kutusu verebilir;
    kişiler sınıftan BAĞIMSIZ ayıklanır (NMS), en güvenli rol kalır.
    """
    k, g, s = cikti["boxes"], cikti["scores"], cikti["labels"] - 1
    sec = g >= guven
    k, g, s = k[sec].float(), g[sec].float(), s[sec]
    kalan = torchvision.ops.batched_nms(k, g, (s == SINIFLAR.index("top")).long(), KISI_NMS)
    return tuple(a[kalan].cpu().numpy() for a in (k, g, s))


class Rcnn:
    """Eğitilmiş model: bul(BGR görüntü, güven) → (kutular xyxy, güven, sınıf no)."""

    def __init__(self, yol: Path):
        d = torch.load(yol, map_location="cpu", weights_only=True)
        self.names = dict(enumerate(d["siniflar"]))
        self.cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        self.ag = ag_kur(min_size=d["min_size"], max_size=d["max_size"])
        self.ag.load_state_dict(d["model"])
        self.ag.eval().to(self.cihaz)

    @torch.inference_mode()
    def bul(self, goruntu: np.ndarray, guven: float):
        with torch.autocast(self.cihaz, enabled=self.cihaz == "cuda"):
            return coz(self.ag([tensore(goruntu).to(self.cihaz)])[0], guven)
