from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from retinaface import RetinaFace
from transformers import AutoImageProcessor, AutoModelForImageClassification

MIN_YUZ_KENAR = 30
MIN_YUZ_ALAN_ORANI = 0.001
KUCUK_GORUNTU_GENISLIK_ESIGI = 600
KUCUK_GORUNTU_MIN_YUZ_KENAR = 20
KUCUK_GORUNTU_MIN_YUZ_ALAN_ORANI = 0.0005

MIVOLO_REPO = "iitolstykh/mivolo_v2"
_MIVOLO_CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
_MIVOLO_PROCESSOR: Any = None
_MIVOLO_MODEL: Any = None


def _mivolo_yukle() -> tuple[Any, Any]:
    """MiVOLO v2 işlemci ve modelini tek sefer yükleyip önbellekte tutar."""
    global _MIVOLO_PROCESSOR, _MIVOLO_MODEL
    if _MIVOLO_PROCESSOR is None or _MIVOLO_MODEL is None:
        _MIVOLO_PROCESSOR = AutoImageProcessor.from_pretrained(
            MIVOLO_REPO, trust_remote_code=True
        )
        model = AutoModelForImageClassification.from_pretrained(
            MIVOLO_REPO, trust_remote_code=True
        )
        if _MIVOLO_CIHAZ == "cpu":
            model = model.float()  # float16 model CPU'da çalışmaz, float32'ye çevir
        _MIVOLO_MODEL = model.to(_MIVOLO_CIHAZ).eval()
    return _MIVOLO_PROCESSOR, _MIVOLO_MODEL


def _mivolo_yas_tahmin_et(rgb_yuz: np.ndarray) -> int:
    """Kırpılmış RGB yüz görüntüsünden tam sayı yaş tahmini döndürür."""
    processor, model = _mivolo_yukle()
    inputs = processor([rgb_yuz])
    model_tipi = next(model.parameters()).dtype
    pv = inputs["pixel_values"].to(_MIVOLO_CIHAZ, dtype=model_tipi)
    with torch.no_grad():
        outputs = model(faces_input=pv, body_input=pv)

    ham_yas = float(outputs.age_output.squeeze().item())
    return max(0, int(round(ham_yas)))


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

        tespitler = RetinaFace.detect_faces(goruntu)
        kisiler: list[dict[str, Any]] = []

        if isinstance(tespitler, dict):
            for kayit in tespitler.values():
                if not isinstance(kayit, dict):
                    continue

                guven = kayit.get("score")
                if guven is not None and float(guven) <= 0.0:
                    continue

                bolge = kayit.get("facial_area")
                if not isinstance(bolge, (list, tuple)) or len(bolge) < 4:
                    continue

                x1_ham, y1_ham, x2_ham, y2_ham = [int(v) for v in bolge[:4]]

                x1 = max(0, min(x1_ham, genislik))
                y1 = max(0, min(y1_ham, yukseklik))
                x2 = max(0, min(x2_ham, genislik))
                y2 = max(0, min(y2_ham, yukseklik))

                kutu_genislik = x2 - x1
                kutu_yukseklik = y2 - y1

                if kutu_genislik <= 0 or kutu_yukseklik <= 0:
                    continue

                if kutu_genislik < aktif_min_kenar or kutu_yukseklik < aktif_min_kenar:
                    continue

                if (kutu_genislik * kutu_yukseklik) / goruntu_alani < aktif_min_alan_orani:
                    continue

                bgr_yuz = goruntu[y1:y2, x1:x2]
                if bgr_yuz.size == 0:
                    continue

                rgb_yuz = cv2.cvtColor(bgr_yuz, cv2.COLOR_BGR2RGB)
                yas = _mivolo_yas_tahmin_et(rgb_yuz)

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