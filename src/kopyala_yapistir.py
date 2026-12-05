import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ---------------- Ayarlar ----------------
MAKS_KENAR = 1600          # Büyük resimler analiz için bu boyuta küçültülür
MIN_KENAR = 64             # Bundan küçük resim analiz edilmez
ORB_NOKTA_SAYISI = 4000    # Aranacak en fazla özellik noktası
ORAN_ESIGI = 0.6           # Lowe oran testi (küçüldükçe daha katı)
MIN_MESAFE_ORANI = 0.05    # Eşleşen iki nokta arası min mesafe (büyük kenara oranla)
RANSAC_HATA_PIKSEL = 3.0   # RANSAC'ın kabul edeceği sapma
MIN_TUTARLI_ESLESME = 10   # Bu kadar tutarlı eşleşme varsa resim "sahte"
GUVEN_TAM_PUAN = 40        # Bu kadar tutarlı eşleşmede güven %100 olur
MAKS_CIZGI = 25            # İşaretli resimde en fazla bu kadar çizgi çizilir

CIKTI_KLASORU = Path(__file__).resolve().parent.parent / "cikti"


# ---------------- Yardımcı fonksiyonlar ----------------
def _hata(mesaj):
    """Hata durumunda da aynı anahtarları döndürürüz ki arayüz şaşırmasın."""
    return {"basarili": False, "hata": mesaj,
            "sahte": False, "guven": 0.0,
            "eslesen_nokta_sayisi": 0, "isaretli_resim_yolu": None}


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


def _kucult(img, maks_kenar=MAKS_KENAR):
    """Büyük kenarı maks_kenar'a indirir. (küçük_resim, olcek) döndürür."""
    yukseklik, genislik = img.shape[:2]
    buyuk = max(yukseklik, genislik)
    if buyuk <= maks_kenar:
        return img, 1.0
    olcek = maks_kenar / buyuk
    yeni = cv2.resize(img, (int(genislik * olcek), int(yukseklik * olcek)),
                      interpolation=cv2.INTER_AREA)
    return yeni, olcek


def _ozellik_cikar(img):
    """ORB ile (anahtar_noktalar, tanimlayicilar) döndürür."""
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=ORB_NOKTA_SAYISI, fastThreshold=10)
    noktalar, tanimlayicilar = orb.detectAndCompute(gri, None)
    return noktalar, tanimlayicilar


def _tekillestir(ciftler):
    """(a, b) ile (b, a) aynı eşleşmedir; tekrarları kaldırır."""
    gorulen, tekil = set(), []
    for a, b in ciftler:
        anahtar = frozenset([(round(a[0]), round(a[1])), (round(b[0]), round(b[1]))])
        if anahtar not in gorulen:
            gorulen.add(anahtar)
            tekil.append((a, b))
    return tekil


def _kendi_icinde_esle(noktalar, tanimlayicilar, min_mesafe):
    """
    Her noktayı resmin başka bir noktasıyla eşleştirir.
    Elenenler: noktanın kendisi, birbirine çok yakın noktalar, oran testini
    geçemeyenler. Tekrarsız [(nokta_a, nokta_b), ...] listesi döndürür.
    """
    if tanimlayicilar is None or noktalar is None or len(noktalar) < 3:
        return []

    eslestirici = cv2.BFMatcher(cv2.NORM_HAMMING)
    tum_eslesmeler = eslestirici.knnMatch(tanimlayicilar, tanimlayicilar, k=4)

    ciftler = []
    for grup in tum_eslesmeler:
        # Noktanın kendisiyle olan eşleşmesini at
        digerleri = [m for m in grup if m.queryIdx != m.trainIdx]
        if len(digerleri) < 2:
            continue
        en_iyi, ikinci = digerleri[0], digerleri[1]
        if en_iyi.distance >= ORAN_ESIGI * ikinci.distance:
            continue
        a = noktalar[en_iyi.queryIdx].pt
        b = noktalar[en_iyi.trainIdx].pt
        if np.hypot(a[0] - b[0], a[1] - b[1]) < min_mesafe:
            continue
        ciftler.append((a, b))
    return _tekillestir(ciftler)


def _tutarli_ciftleri_sec(ciftler):
    """
    RANSAC ile aynı geometrik dönüşüme (kayma/döndürme/ölçek) uyan çiftleri seçer.
    Gerçek bir kopyala-yapıştırda tüm eşleşmeler aynı dönüşümü paylaşır;
    tesadüfi eşleşmeler paylaşmaz. Dönen çiftlerde (a, b): a hep kaynak
    bölgede, b hep hedef bölgededir.
    """
    if len(ciftler) < 3:
        return []
    # Hangi bölgenin kaynak olduğunu bilmediğimiz için iki yönü de veriyoruz
    yonlu = list(ciftler) + [(b, a) for a, b in ciftler]
    kaynak = np.float32([c[0] for c in yonlu]).reshape(-1, 1, 2)
    hedef = np.float32([c[1] for c in yonlu]).reshape(-1, 1, 2)
    matris, maske = cv2.estimateAffinePartial2D(
        kaynak, hedef, method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_HATA_PIKSEL)
    if matris is None or maske is None:
        return []
    secilen = [c for c, ic in zip(yonlu, maske.ravel()) if ic]
    return _tekillestir(secilen)


def _guven_hesapla(tutarli_sayisi):
    """Tutarlı eşleşme sayısını 0-1 arası güven değerine çevirir."""
    if tutarli_sayisi <= 0:
        return 0.0
    return min(1.0, tutarli_sayisi / GUVEN_TAM_PUAN)


def _sahte_mi(tutarli_sayisi):
    return tutarli_sayisi >= MIN_TUTARLI_ESLESME


def _isaretle(img, tutarli, olcek):
    """
    Eşleşen noktaları çizgiyle birleştirir ve iki bölgeyi dikdörtgenle işaretler
    (kaynak: yeşil, hedef: mavi). Koordinatlar küçültülmüş resme göre
    hesaplandığı için olcek ile orijinale çevrilir.
    """
    sonuc = img.copy()
    kalinlik = max(2, max(sonuc.shape[:2]) // 400)

    def orijinale(p):
        return (int(p[0] / olcek), int(p[1] / olcek))

    # Okunabilirlik için en fazla MAKS_CIZGI çizgi çizilir (eşit aralıklı örnek)
    adim = max(1, len(tutarli) // MAKS_CIZGI)
    for i, (a, b) in enumerate(tutarli):
        pa, pb = orijinale(a), orijinale(b)
        if i % adim == 0:
            cv2.line(sonuc, pa, pb, (0, 255, 255), max(1, kalinlik // 2), cv2.LINE_AA)
        cv2.circle(sonuc, pa, max(2, kalinlik), (0, 0, 255), -1)
        cv2.circle(sonuc, pb, max(2, kalinlik), (0, 0, 255), -1)

    for renk, secici in (((0, 255, 0), 0), ((255, 0, 0), 1)):
        pts = np.array([orijinale(c[secici]) for c in tutarli])
        if len(pts) == 0:
            continue
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        cv2.rectangle(sonuc, (int(x1), int(y1)), (int(x2), int(y2)), renk, kalinlik)
    return sonuc


def _kaydet(img, yol):
    """İşaretli resmi cikti/ klasörüne yazar, mutlak yolunu döndürür."""
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    parmak = hashlib.md5(str(yol).encode("utf-8")).hexdigest()[:8]
    hedef = CIKTI_KLASORU / f"isaretli_{Path(str(yol)).stem}_{parmak}.jpg"
    ok, tampon = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("İşaretli resim kodlanamadı.")
    tampon.tofile(str(hedef))   # Türkçe karakterli yola da yazar
    return str(hedef)


# ---------------- Ana fonksiyon ----------------
def kopyala_yapistir_tespit(yol):
    try:
        img = _resmi_yukle(yol) if yol else None
        if img is None:
            return _hata("Resim okunamadı veya dosya bulunamadı.")

        if min(img.shape[:2]) < MIN_KENAR:
            return _hata(f"Resim analiz için çok küçük (en az {MIN_KENAR} piksel gerekli).")

        kucuk, olcek = _kucult(img)
        noktalar, tanimlayicilar = _ozellik_cikar(kucuk)
        min_mesafe = MIN_MESAFE_ORANI * max(kucuk.shape[:2])

        ciftler = _kendi_icinde_esle(noktalar, tanimlayicilar, min_mesafe)
        tutarli = _tutarli_ciftleri_sec(ciftler)

        sahte = _sahte_mi(len(tutarli))
        guven = _guven_hesapla(len(tutarli))

        isaretli_yol = None
        if sahte:
            isaretli_yol = _kaydet(_isaretle(img, tutarli, olcek), yol)

        return {"basarili": True, "hata": None,
                "sahte": sahte, "guven": round(guven, 2),
                "eslesen_nokta_sayisi": len(tutarli),
                "isaretli_resim_yolu": isaretli_yol}
    except Exception as e:
        return _hata(f"Kopyala-yapıştır analizi başarısız: {e}")


if __name__ == "__main__":
    import sys
    for dosya in sys.argv[1:]:
        print(dosya, "->", kopyala_yapistir_tespit(dosya))