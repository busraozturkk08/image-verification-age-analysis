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

Açıklanabilirlik: Xception için Grad-CAM ısı haritası üretilir, orijinal resim boyutunda
cikti/ klasörüne kaydedilir (sonuçta "isi_haritasi_yolu"); arayüz yüz kutularını bunun üstüne çizer.
Harita, modelin kararını en çok etkileyen bölgeleri gösterir; modelin NEDEN öyle karar verdiğini
kanıtlamaz. Harita üretilemezse analiz sonucu yine döner.
"""
import hashlib
import logging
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

ISI_HARITASI = True        # Xception için Grad-CAM ısı haritası üretilsin mi
GRADCAM_KATMANI = "block14_sepconv2_act"   # Xception'ın son evrişim katmanı (7x7x2048)
HARITA_SAYDAMLIGI = 0.6    # En sıcak bölgenin bindirilme oranı (ısı azaldıkça saydamlaşır)
CIKTI_KLASORU = Path(__file__).resolve().parent.parent / "cikti"

_modeller = None           # Modeller bir kez yüklenir, sonra tekrar kullanılır
_gradcam = None            # Grad-CAM yardımcı modeli de bir kez kurulur
_kilit = threading.Lock()
_log = logging.getLogger(__name__)


# ---------------- Yardımcı fonksiyonlar ----------------
def _hata(mesaj):
    """Hata durumunda da aynı anahtarları döndürürüz ki arayüz şaşırmasın."""
    return {"basarili": False, "hata": mesaj,
            "sonuclar": [], "ortalama": None, "sahte": False, "yuz_sayisi": 0,
            "yuzler": [], "isi_haritasi_yolu": None}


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


def _kirpma_karesi(kutu):
    """Yüz kutusundan, YUZ_PAYI kadar büyütülmüş kare kırpma alanı: (x1, y1, kenar). Resmin dışına taşabilir."""
    x, y, w, h = kutu
    kenar = int(max(w, h) * YUZ_PAYI)
    cx, cy = x + w // 2, y + h // 2
    return cx - kenar // 2, cy - kenar // 2, kenar


def _yuzu_kirp(rgb, kutu):
    """
    Yüz kutusunu kare olacak şekilde YUZ_PAYI kadar büyütüp kırpar.
    Eğitim verisindeki yüzler saçı ve çeneyi de içerdiği için kutuyu büyütüyoruz.
    Resmin dışına taşan kısım kenar pikselleriyle doldurulur.
    """
    x1, y1, kenar = _kirpma_karesi(kutu)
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


# ---------------- Grad-CAM ısı haritası (Xception) ----------------
def _gradcam_kur():
    """
    Yüklü Xception modelinden iki çıktılı yardımcı model kurar:
    son evrişim katmanının haritası (7x7x2048) ve havuzlanmış özellikler.
    Ağırlıklar ortak kullanılır; tahmin, ana modelle aynı katmanlardan geçer.
    """
    global _gradcam
    model_b = _modelleri_yukle()[YONTEM_B]
    with _kilit:
        if _gradcam is None:
            import keras
            taban = next(k for k in model_b.layers if isinstance(k, keras.Model))   # iç Xception
            olcek = next(k for k in model_b.layers if isinstance(k, keras.layers.Rescaling))
            kafa = model_b.layers[-1]                                                # Dense(1, sigmoid)
            ic = keras.Model(taban.inputs, [taban.get_layer(GRADCAM_KATMANI).output, taban.output])
            _gradcam = (olcek, ic, kafa)
        return _gradcam


def _gradcam_haritalari(girdiler):
    """
    Her yüz için Grad-CAM haritası (7x7, 0-1 arası) ve Xception olasılığı döndürür.
    Harita = son evrişim kanallarının, sahte olasılığına göre gradyanlarının ortalamasıyla ağırlıklı toplamı.
    """
    import tensorflow as tf
    olcek, ic, kafa = _gradcam_kur()
    haritalar, olasiliklar = [], []
    for girdi in girdiler:
        x = tf.convert_to_tensor(girdi[None], dtype=tf.float32)
        with tf.GradientTape() as kayit:
            harita, havuz = ic(olcek(x), training=False)
            p = kafa(havuz)
        grad = kayit.gradient(p, harita)
        agirlik = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(harita * agirlik, axis=-1))[0].numpy()
        haritalar.append(cam / cam.max() if cam.max() > 0 else cam)
        olasiliklar.append(float(np.asarray(p).ravel()[0]))
    return haritalar, olasiliklar


def _haritalari_bindir(rgb, kareler, haritalar):
    """
    Her yüzün haritasını kırpma karesine (x1, y1, kenar) büyütüp resmin üstüne renkli olarak bindirir.
    - Saydamlık ısıyla orantılı: etkisiz bölgeler (ısı 0) tamamen şeffaf kalır, resmi kapatmaz.
    - Kareler üst üste binerse (kalabalık fotoğraf) her pikselde en yüksek ısı alınır; resim bir kez boyanır.
    Kutu ve yazı çizmez (onları arayüz çiziyor). Dönüş: BGR resim (cv2 ile kaydetmek için).
    """
    import cv2
    bgr = np.ascontiguousarray(rgb[:, :, ::-1]).copy()
    yuk, gen = bgr.shape[:2]
    isi = np.zeros((yuk, gen), np.float32)
    for (x1, y1, kenar), cam in zip(kareler, haritalar):
        if kenar <= 0:
            continue
        buyuk = cv2.resize(np.asarray(cam, np.float32), (kenar, kenar), interpolation=cv2.INTER_LINEAR)
        # Kare resmin dışına taşıyorsa sadece içerde kalan parçayı al
        ax1, ay1, ax2, ay2 = max(0, x1), max(0, y1), min(gen, x1 + kenar), min(yuk, y1 + kenar)
        if ax2 <= ax1 or ay2 <= ay1:
            continue
        parca = buyuk[ay1 - y1:ay2 - y1, ax1 - x1:ax2 - x1]
        np.maximum(isi[ay1:ay2, ax1:ax2], parca, out=isi[ay1:ay2, ax1:ax2])
    isi = np.clip(isi, 0.0, 1.0)
    renkli = cv2.applyColorMap((isi * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
    alfa = (isi * HARITA_SAYDAMLIGI)[:, :, None]
    return (bgr * (1 - alfa) + renkli * alfa).round().astype(np.uint8)


def _haritayi_kaydet(bgr, yol):
    """Isı haritalı resmi cikti/ klasörüne yazar, mutlak yolunu döndürür (US2'deki gibi)."""
    import cv2
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    parmak = hashlib.md5(str(yol).encode("utf-8")).hexdigest()[:8]
    hedef = CIKTI_KLASORU / f"isi_haritasi_{Path(str(yol)).stem}_{parmak}.jpg"
    ok, tampon = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Isı haritası resmi kodlanamadı.")
    tampon.tofile(str(hedef))   # Türkçe karakterli yola da yazar
    return str(hedef)


def _isi_haritasi_uret(yol, rgb, yuzler, girdiler):
    """
    Isı haritasını ORİJİNAL resim boyutunda üretip kaydeder (arayüzün kutuları aynı koordinatlarda).
    Herhangi bir hatada None döner: ana analiz bundan etkilenmez.
    """
    if not ISI_HARITASI:
        return None
    try:
        haritalar, olasiliklar = _gradcam_haritalari(girdiler)
        _log.info("Grad-CAM Xception olasılıkları (ana modelle aynı olmalı): %s",
                  [round(p, 4) for p in olasiliklar])
        with Image.open(str(yol)) as pil:
            orijinal = np.asarray(ImageOps.exif_transpose(pil).convert("RGB"))
        olcek = rgb.shape[1] / orijinal.shape[1]          # analiz resmi / orijinal (<= 1)
        kareler = [tuple(round(v / olcek) for v in _kirpma_karesi(kutu)) for kutu in yuzler]
        return _haritayi_kaydet(_haritalari_bindir(orijinal, kareler, haritalar), yol)
    except Exception as e:
        _log.warning("Isı haritası üretilemedi: %s", e)   # terminalde görünür, arayüz etkilenmez
        return None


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
            "yuzler": yuzler, "isi_haritasi_yolu": None}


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
        sonuc = _sonuc_olustur(_tahmin_et(girdiler), len(yuzler),
                               _orijinal_kutular(yol, rgb, yuzler))
        sonuc["isi_haritasi_yolu"] = _isi_haritasi_uret(yol, rgb, yuzler, girdiler)
        return sonuc

    except ImportError as e:
        return _hata(f"Gerekli kütüphane yüklenemedi: {e}")
    except Exception as e:
        return _hata(f"AI sahtecilik analizi sırasında hata: {e}")


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")   # Grad-CAM kontrol satırı görünsün
    for yol in sys.argv[1:]:
        print(yol, "->", ai_sahtecilik_tespit(yol))
