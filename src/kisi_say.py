import threading
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ---------------- Ayarlar ----------------
MODEL_DOSYASI = Path(__file__).resolve().parent.parent / "models" / "yolov8n.pt"
MODEL_ADI = "yolov8n.pt"    # models/ içinde dosya yoksa indirilecek ad
KISI_SINIFI = 0             # COCO'da 0 = person
GUVEN_ESIGI = 0.35          # Bundan düşük güvenli tespitler kişi sayılmaz
MIN_KENAR = 32              # Bundan küçük resim analiz edilmez

_model = None               # Model bir kez yüklenir, sonra tekrar kullanılır
_kilit = threading.Lock()


# ---------------- Yardımcı fonksiyonlar ----------------
def _hata(mesaj):
    """Hata durumunda da aynı anahtarları döndürürüz ki arayüz şaşırmasın."""
    return {"basarili": False, "hata": mesaj,
            "kisi_sayisi": 0, "kutular": []}


def _resmi_yukle(yol):
    """
    Resmi BGR matris olarak okur. Türkçe karakterli yollarda da çalışır.
    OpenCV okuyamazsa (ör. GIF) Pillow ile dener. Okunamazsa None döner.
    """
    try:
        ham = np.fromfile(str(yol), dtype=np.uint8)
        if ham.size == 0:
            return None
        img = cv2.imdecode(ham, cv2.IMREAD_COLOR)
        if img is not None:
            return img
        with Image.open(str(yol)) as pil:
            rgb = pil.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


@contextmanager
def _guvenli_agirlik_yukleme():
    """
    PyTorch 2.6+ ile weights_only=True varsayılanına geçildiği için,
    yalnızca kendi modelimizi yüklerken weights_only belirtilmemişse False yapar.
    """
    try:
        import torch
    except Exception:
        yield
        return

    orijinal_torch_load = torch.load

    def _sarmalanmis_load(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return orijinal_torch_load(*args, **kwargs)

    torch.load = _sarmalanmis_load
    try:
        yield
    finally:
        torch.load = orijinal_torch_load


def _model_yukle():
    """YOLO modelini ilk çağrıda yükler, sonrakilerde aynısını döndürür."""
    global _model
    with _kilit:
        if _model is None:
            with _guvenli_agirlik_yukleme():
                from ultralytics import YOLO   # geç import: kütüphane yoksa sadece bu modül hata verir
                kaynak = str(MODEL_DOSYASI) if MODEL_DOSYASI.is_file() else MODEL_ADI
                _model = YOLO(kaynak)
        return _model


def _kutulari_hazirla(ham_kutular, genislik, yukseklik):
    """
    Model çıktısındaki kutuları [x1, y1, x2, y2] tamsayı listesine çevirir.
    Resmin dışına taşanları sınırlar, alanı sıfır olan bozuk kutuları atar.
    """
    kutular = []
    for kutu in ham_kutular:
        x1, y1, x2, y2 = [int(round(float(v))) for v in kutu[:4]]
        x1, x2 = max(0, min(x1, genislik)), max(0, min(x2, genislik))
        y1, y2 = max(0, min(y1, yukseklik)), max(0, min(y2, yukseklik))
        if x2 <= x1 or y2 <= y1:
            continue
        kutular.append([x1, y1, x2, y2])
    return kutular


def _kisileri_bul(img):
    """Resimdeki kişilerin ham kutularını (xyxy) döndürür."""
    model = _model_yukle()
    sonuclar = model.predict(img, classes=[KISI_SINIFI], conf=GUVEN_ESIGI, verbose=False)
    if not sonuclar:
        return []
    return sonuclar[0].boxes.xyxy.cpu().numpy().tolist()


# ---------------- Ana fonksiyon ----------------
def kisi_say(yol):
    try:
        img = _resmi_yukle(yol) if yol else None
        if img is None:
            return _hata("Resim okunamadı veya dosya bulunamadı.")

        yukseklik, genislik = img.shape[:2]
        if min(yukseklik, genislik) < MIN_KENAR:
            return _hata(f"Resim analiz için çok küçük (en az {MIN_KENAR} piksel gerekli).")

        try:
            ham_kutular = _kisileri_bul(img)
        except ImportError:
            return _hata("YOLO kütüphanesi (ultralytics) kurulu değil. "
                         "'pip install -r requirements.txt' komutunu çalıştırın.")
        except Exception as e:
            if not MODEL_DOSYASI.is_file():
                return _hata("YOLO modeli yüklenemedi. models/yolov8n.pt dosyası yok "
                             f"ve indirilemedi (internet bağlantısını kontrol edin). Ayrıntı: {e}")
            return _hata(f"Kişi sayma başarısız: {e}")

        kutular = _kutulari_hazirla(ham_kutular, genislik, yukseklik)
        return {"basarili": True, "hata": None,
                "kisi_sayisi": len(kutular), "kutular": kutular}
    except Exception as e:
        return _hata(f"Kişi sayma başarısız: {e}")


if __name__ == "__main__":
    import sys
    for dosya in sys.argv[1:]:
        print(dosya, "->", kisi_say(dosya))