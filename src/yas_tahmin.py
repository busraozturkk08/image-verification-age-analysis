
import os
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")


from pathlib import Path
from typing import Any
import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image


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


def yas_tahmin(yol: str | Path) -> dict[str, Any]:
    """Verilen görüntüdeki kişilerin yaşlarını ve [x1, y1, x2, y2] kutularını döndürür."""
    try:
        goruntu = _goruntu_yukle(yol)
        if goruntu is None:
            return {
                "basarili": False,
                "hata": "Görüntü okunamadı veya dosya bulunamadı.",
                "kisiler": [],
            }

        yukseklik, genislik = goruntu.shape[:2]

        sonuclar = DeepFace.analyze(
            img_path=goruntu,
            actions=["age"],
            detector_backend="opencv",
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

            if x2 <= x1 or y2 <= y1:
                continue

            yas = int(round(float(kayit.get("age") or 0)))

            kisiler.append({
                "yas": yas,
                "kutu": [x1, y1, x2, y2],
            })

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