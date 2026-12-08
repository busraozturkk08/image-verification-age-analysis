import os

os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image

MIN_YUZ_KENAR = 30
MIN_YUZ_ALAN_ORANI = 0.001
KUCUK_GORUNTU_GENISLIK_ESIGI = 600
KUCUK_GORUNTU_MIN_YUZ_KENAR = 20
KUCUK_GORUNTU_MIN_YUZ_ALAN_ORANI = 0.0005


def _goruntu_yukle(yol: str | Path) -> np.ndarray | None:
    """Türkçe karakterli yolları ve GIF dosyalarını güvenli şekilde BGR matrise çevirir."""
    dosya_yolu = Path(yol)
    if not dosya_yolu.exists() or not dosya_yolu.is_file():
        return None

    if dosya_yolu.suffix.lower() == ".gif":
        with Image.open(dosya_yolu) as pil_img:
            rgb_img = pil_img.convert("RGB")
            return cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)

    ham_veri = np.fromfile(str(dosya_yolu), dtype=np.uint8)
    if ham_veri.size == 0:
        return None

    return cv2.imdecode(ham_veri, cv2.IMREAD_COLOR)


def _referans_kisi_sayisi_al(yol: str | Path) -> int | None:
    """kisi_say modülü başarılıysa kişi sayısını, hata durumunda None döndürür."""
    try:
        from src.kisi_say import kisi_say

        sonuc = kisi_say(yol)
        if isinstance(sonuc, dict) and sonuc.get("basarili"):
            return int(sonuc.get("kisi_sayisi", 0))
        return None
    except Exception:
        return None


def yas_tahmin(yol: str | Path, max_kisi: int | None = None) -> dict[str, Any]:
    """Verilen görüntüdeki kişilerin yaşlarını ve [x1, y1, x2, y2] kutularını döndürür."""
    try:
        goruntu = _goruntu_yukle(yol)
        if goruntu is None:
            return {
                "basarili": False,
                "hata": "Görüntü okunamadı veya dosya bulunamadı.",
                "kisiler": [],
            }

        kisi_limiti = max_kisi if max_kisi is not None else _referans_kisi_sayisi_al(yol)
        if kisi_limiti is not None and kisi_limiti <= 0:
            return {
                "basarili": True,
                "hata": None,
                "kisiler": [],
            }

        yukseklik, genislik = goruntu.shape[:2]
        goruntu_alani = max(1, genislik * yukseklik)

        if genislik < KUCUK_GORUNTU_GENISLIK_ESIGI:
            aktif_min_kenar = KUCUK_GORUNTU_MIN_YUZ_KENAR
            aktif_min_alan_orani = KUCUK_GORUNTU_MIN_YUZ_ALAN_ORANI
        else:
            aktif_min_kenar = MIN_YUZ_KENAR
            aktif_min_alan_orani = MIN_YUZ_ALAN_ORANI

        sonuclar = DeepFace.analyze(
            img_path=goruntu,
            actions=["age"],
            detector_backend="retinaface",
            enforce_detection=False,
            silent=True,
        )

        if isinstance(sonuclar, dict):
            sonuclar = [sonuclar]

        kisiler: list[dict[str, Any]] = []

        for kayit in sonuclar:
            bolge = kayit.get("region", {})
            x = int(bolge.get("x", 0))
            y = int(bolge.get("y", 0))
            w = int(bolge.get("w", 0))
            h = int(bolge.get("h", 0))

            if w <= 0 or h <= 0:
                continue

            x1 = max(0, min(x, genislik))
            y1 = max(0, min(y, yukseklik))
            x2 = max(0, min(x + w, genislik))
            y2 = max(0, min(y + h, yukseklik))

            kutu_genislik = x2 - x1
            kutu_yukseklik = y2 - y1

            if kutu_genislik <= 0 or kutu_yukseklik <= 0:
                continue

            if kutu_genislik < aktif_min_kenar or kutu_yukseklik < aktif_min_kenar:
                continue

            if (kutu_genislik * kutu_yukseklik) / goruntu_alani < aktif_min_alan_orani:
                continue

            yas = int(round(float(kayit.get("age") or 0)))

            kisiler.append({
                "yas": yas,
                "kutu": [x1, y1, x2, y2],
            })

        if kisi_limiti is not None and kisi_limiti > 0:
            kisiler = kisiler[:kisi_limiti]

        return {
            "basarili": True,
            "hata": None,
            "kisiler": kisiler,
        }

    except Exception as exc:
        return {
            "basarili": False,
            "hata": str(exc),
            "kisiler": [],
        }