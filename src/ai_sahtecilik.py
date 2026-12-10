"""
US3 - Yapay zekâ ile üretilmiş yüz tespiti.

Görseldeki yüzler bulunur, her yüz iki ayrı modelle incelenir:
    Yöntem A: Sıfırdan eğitilmiş CNN
    Yöntem B: ImageNet'te önceden eğitilmiş Xception (transfer learning)
Modeller (v3) Colab'da şu verilerle eğitildi (bkz. egitim/us3_egitim_v3.ipynb):
    140k Real and Fake Faces (FFHQ / StyleGAN), DeepFakeFace (IMDB-WIKI / Stable Diffusion 1.5),
    bitmind/nano-banana (Gemini 2.5 Flash Image) + dengelemek için ek IMDB-WIKI gerçek yüzleri.
Test (2309 yüz): AUC 0.937, eşik 0.34'te sahte yakalama %87.6, yanlış alarm %15.8.

Birden fazla yüz varsa her yöntem için EN YÜKSEK sahte olasılığı alınır:
tek bir üretilmiş yüz bile görseli şüpheli yapmaya yeter.
Yüz bulunamazsa analiz yapılmaz ve kullanıcıya uyarı döner.
"""
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# oneDNN açıkken RetinaFace bazı işlemcilerde kilitleniyor; TensorFlow yüklenmeden önce kapatılır.
# (Uygulamada main.py zaten kapatıyor; bu satır modül tek başına çalıştırıldığında da güvence.)
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# ---------------- Ayarlar ----------------
MODEL_KLASORU = Path(__file__).resolve().parent.parent / "models"
A_AGIRLIK = MODEL_KLASORU / "rgb_cnn_v3.weights.h5"
B_AGIRLIK = MODEL_KLASORU / "xception_v3.weights.h5"

YONTEM_A = "CNN (sıfırdan)"
YONTEM_B = "Xception"
ESIK = 0.34                # Doğrulama setinde sahtelerin >=%90ını yakalayan en yüksek eşik (bkz. egitim/us3_egitim_v3.ipynb)
YUZ_DEDEKTORU = "retinaface"  # En isabetli dedektör; oneDNN kapalıyken ~2-3 sn
YUZ_GUVEN_ESIGI = 0.90        # Dedektörün bundan emin olmadığı bölgeler yüz sayılmaz (RetinaFace ölçeği)
MIN_YUZ_KENARI = 40        # Bundan küçük yüzler (piksel) güvenilir analiz edilemez
YUZ_PAYI = 1.8             # Yüz kutusu bu oranda büyütülür (eğitim verisi gibi saç/çene dahil)
MAKS_KENAR = 1600          # Büyük resimler yüz aramadan önce bu boyuta küçültülür
BOYUT = 256                # Eğitim verisindeki yüz boyutu
GIRIS_BOYUTU = 224         # Modellerin giriş boyutu

_modeller = None           # Modeller bir kez yüklenir, sonra tekrar kullanılır
_kilit = threading.Lock()


# ---------------- Yardımcı fonksiyonlar ----------------
def _hata(mesaj):
    """Hata durumunda da aynı anahtarları döndürürüz ki arayüz şaşırmasın."""
    return {"basarili": False, "hata": mesaj,
            "sonuclar": [], "ortalama": None, "sahte": False, "yuz_sayisi": 0,
            "yuzler": []}


def _resmi_yukle(yol):
    """
    Resmi RGB matris olarak okur. Pillow kullandığı için Türkçe karakterli
    yollarda ve GIF/WEBP dosyalarında da çalışır. Telefon fotoğraflarındaki
    EXIF yön bilgisini uygular (yan dönmüş yüzler bulunamazdı).
    Okunamazsa None döner.
    """
    try:
        with Image.open(str(yol)) as pil:
            pil = ImageOps.exif_transpose(pil)
            rgb = np.asarray(pil.convert("RGB"))
    except Exception:
        return None
    if rgb.ndim != 3 or min(rgb.shape[:2]) < MIN_YUZ_KENARI:
        return None
    buyuk = max(rgb.shape[:2])
    if buyuk > MAKS_KENAR:
        olcek = MAKS_KENAR / buyuk
        yeni = (round(rgb.shape[1] * olcek), round(rgb.shape[0] * olcek))
        rgb = np.asarray(Image.fromarray(rgb).resize(yeni, Image.BILINEAR))
    return rgb


def _yuzleri_bul(rgb):
    """
    DeepFace (YUZ_DEDEKTORU, varsayılan RetinaFace) ile yüzleri bulur.
    Dönüş: [(x, y, w, h), ...] - sol üst köşe, genişlik, yükseklik (piksel)
    """
    from deepface import DeepFace   # geç import: kütüphane yoksa sadece bu modül hata verir
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    sonuclar = DeepFace.extract_faces(img_path=bgr, detector_backend=YUZ_DEDEKTORU,
                                      enforce_detection=False, align=False)
    yuzler = []
    for kayit in sonuclar:
        # enforce_detection=False iken yüz yoksa DeepFace tüm resmi güven 0 ile döndürür
        if float(kayit.get("confidence") or 0) < YUZ_GUVEN_ESIGI:
            continue
        alan = kayit.get("facial_area", {})
        x, y, w, h = (int(alan.get(k, 0)) for k in ("x", "y", "w", "h"))
        if min(w, h) >= MIN_YUZ_KENARI:
            yuzler.append((x, y, w, h))
    return yuzler


def _yuzu_kirp(rgb, kutu):
    """
    Yüz kutusunu kare olacak şekilde YUZ_PAYI kadar büyütüp kırpar.
    Eğitim verisindeki yüzler saçı ve çeneyi de içerdiği için kutuyu büyütüyoruz.
    Resmin dışına taşan kısım kenar pikselleriyle doldurulur.
    """
    x, y, w, h = kutu
    kenar = int(max(w, h) * YUZ_PAYI)
    cx, cy = x + w // 2, y + h // 2
    x1, y1 = cx - kenar // 2, cy - kenar // 2
    yuk, gen = rgb.shape[:2]
    pay = max(0, -x1, -y1, x1 + kenar - gen, y1 + kenar - yuk)
    if pay:
        rgb = np.pad(rgb, ((pay, pay), (pay, pay), (0, 0)), mode="edge")
        x1, y1 = x1 + pay, y1 + pay
    return rgb[y1:y1 + kenar, x1:x1 + kenar]


def _model_girdisi(yuz_rgb):
    """
    Eğitimdeki ön işlemenin AYNISI: önce 256x256 (yuz_hazirla),
    sonra 224x224 (xception_girdi). Sıra değişirse model farklı görüntü görür.
    """
    im = Image.fromarray(np.ascontiguousarray(yuz_rgb, dtype=np.uint8))
    if im.size != (BOYUT, BOYUT):
        im = im.resize((BOYUT, BOYUT), Image.BILINEAR)
    im = im.resize((GIRIS_BOYUTU, GIRIS_BOYUTU), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


# ---------------- Modeller (Colab defteriyle BİREBİR aynı mimari) ----------------
def _rgb_cnn_kur(keras):
    layers = keras.layers
    g = keras.Input((GIRIS_BOYUTU, GIRIS_BOYUTU, 3))
    x = layers.Rescaling(1 / 255.0)(g)
    for f in (32, 64, 128, 256):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    c = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    return keras.Model(g, c, name="rgb_cnn")


def _xception_kur(keras):
    layers = keras.layers
    g = keras.Input((GIRIS_BOYUTU, GIRIS_BOYUTU, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(g)
    taban = keras.applications.Xception(include_top=False, weights=None,
                                        input_shape=(GIRIS_BOYUTU, GIRIS_BOYUTU, 3), pooling="avg")
    x = taban(x, training=False)
    x = layers.Dropout(0.3)(x)
    c = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    return keras.Model(g, c, name="xception_ai")


def _modelleri_yukle():
    """İki modeli ilk çağrıda kurup ağırlıklarını yükler, sonrakilerde aynısını döndürür."""
    global _modeller
    with _kilit:
        if _modeller is None:
            import keras   # geç import: TensorFlow yoksa sadece bu modül hata verir
            a = _rgb_cnn_kur(keras)
            a.load_weights(str(A_AGIRLIK))
            b = _xception_kur(keras)
            b.load_weights(str(B_AGIRLIK))
            _modeller = {YONTEM_A: a, YONTEM_B: b}
        return _modeller


def _tahmin_et(girdiler):
    """
    girdiler: (yüz_sayısı, 224, 224, 3) float32
    Dönüş: {yöntem_adı: [her yüz için sahte olasılığı]}
    """
    return {ad: [float(p) for p in model.predict(girdiler, verbose=0).ravel()]
            for ad, model in _modelleri_yukle().items()}


def _sonuc_olustur(olasiliklar, yuz_sayisi, yuz_kutulari=None):
    """
    Her yöntem için yüzlerin EN YÜKSEK sahte olasılığını alır, kararı verir.
    yuz_kutulari verilirse her yüz için ayrı sonuç da eklenir ("yuzler"):
    arayüz bunlarla yüzleri resmin üzerinde işaretler.
    """
    sonuclar = [{"yontem": ad, "sahte_olasiligi": round(max(degerler), 4)}
                for ad, degerler in olasiliklar.items()]
    ortalama = round(sum(s["sahte_olasiligi"] for s in sonuclar) / len(sonuclar), 4)

    yuzler = []
    for i, kutu in enumerate(yuz_kutulari or []):
        yuz_ortalama = round(sum(d[i] for d in olasiliklar.values()) / len(olasiliklar), 4)
        yuzler.append({"kutu": kutu, "sahte_olasiligi": yuz_ortalama,
                       "sahte": yuz_ortalama >= ESIK})

    return {"basarili": True, "hata": None, "sonuclar": sonuclar,
            "ortalama": ortalama, "sahte": ortalama >= ESIK, "yuz_sayisi": yuz_sayisi,
            "yuzler": yuzler}


def _orijinal_kutular(yol, rgb, yuzler):
    """
    Yüz kutuları küçültülmüş resme göredir; arayüz orijinal resmi gösterdiği için
    kutuları orijinal boyuta çevirir. Dönüş: [[x1, y1, x2, y2], ...]
    """
    with Image.open(str(yol)) as pil:
        orijinal_genislik = ImageOps.exif_transpose(pil).size[0]
    olcek = rgb.shape[1] / orijinal_genislik
    return [[int(x / olcek), int(y / olcek), int((x + w) / olcek), int((y + h) / olcek)]
            for x, y, w, h in yuzler]


# ---------------- Ana fonksiyon ----------------
def ai_sahtecilik_tespit(yol):
    try:
        eksik = [p.name for p in (A_AGIRLIK, B_AGIRLIK) if not p.is_file()]
        if eksik:
            return _hata("Model dosyaları bulunamadı: " + ", ".join(eksik)
                         + ". Dosyaları Drive'dan indirip models/ klasörüne koyun.")

        rgb = _resmi_yukle(yol)
        if rgb is None:
            return _hata("Resim okunamadı veya analiz için çok küçük.")

        yuzler = _yuzleri_bul(rgb)
        if not yuzler:
            return _hata("Görselde yüz bulunamadı, AI yüz analizi yapılamadı.")

        girdiler = np.stack([_model_girdisi(_yuzu_kirp(rgb, kutu)) for kutu in yuzler])
        return _sonuc_olustur(_tahmin_et(girdiler), len(yuzler),
                              _orijinal_kutular(yol, rgb, yuzler))

    except ImportError as e:
        return _hata(f"Gerekli kütüphane yüklenemedi: {e}")
    except Exception as e:
        return _hata(f"AI sahtecilik analizi sırasında hata: {e}")


if __name__ == "__main__":
    import sys
    for yol in sys.argv[1:]:
        print(yol, "->", ai_sahtecilik_tespit(yol))
