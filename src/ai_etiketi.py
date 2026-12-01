from PIL import Image
from PIL.ExifTags import TAGS

from src.resim_yukle import resim_yukle

# Metadata içinde aranacak kelime : ekranda gösterilecek ad
AI_ARACLARI = {
    "midjourney": "Midjourney",
    "dall-e": "DALL-E",
    "chatgpt": "ChatGPT",
    "openai": "OpenAI",
    "stable diffusion": "Stable Diffusion",
    "comfyui": "ComfyUI (Stable Diffusion)",
    "firefly": "Adobe Firefly",
    "gemini": "Google Gemini",
}

# Stable Diffusion arayüzlerinin PNG'ye yazdığı alan adları
SD_ALANLARI = ("parameters", "prompt", "workflow")


def _sonuc(etiket_var, kaynak, bulunanlar):
    return {"basarili": True, "hata": None,
            "etiket_var": etiket_var, "kaynak": kaynak,
            "bulunan_alanlar": bulunanlar}


def _metin_alanlari(img):
    """EXIF ve PNG metin alanlarını (ad, değer) listesi olarak döndürür."""
    alanlar = []
    for etiket_no, deger in img.getexif().items():
        if isinstance(deger, str):
            alanlar.append((TAGS.get(etiket_no, str(etiket_no)), deger))
    for ad, deger in img.info.items():
        if isinstance(deger, str):
            alanlar.append((ad, deger))
    return alanlar


def _arac_bul(metin):
    """Metinde bilinen bir AI aracının adı geçiyorsa o aracı döndürür."""
    metin = metin.lower()
    for kelime, ad in AI_ARACLARI.items():
        if kelime in metin:
            return ad
    return None


def ai_etiketi_bul(yol):
    # 1) Önce geçerli bir resim mi? (US1 fonksiyonunu tekrar kullanıyoruz)
    kontrol = resim_yukle(yol)
    if not kontrol["basarili"]:
        return {"basarili": False, "hata": kontrol["hata"],
                "etiket_var": False, "kaynak": None, "bulunan_alanlar": []}

    try:
        bulunanlar = []
        kaynak = None

        # 2) EXIF ve PNG metin alanları
        with Image.open(yol) as img:
            for ad, deger in _metin_alanlari(img):
                if ad.lower() in SD_ALANLARI:
                    bulunanlar.append(f"PNG alanı '{ad}' (üretim ayarları)")
                    kaynak = kaynak or "Stable Diffusion"
                    continue
                arac = _arac_bul(deger)
                if arac:
                    bulunanlar.append(f"{ad}: {deger[:60]}")
                    kaynak = kaynak or arac

        # 3) Dosyanın ham baytlarında standart AI işaretleri
        with open(yol, "rb") as f:
            veri = f.read().lower()

        if b"trainedalgorithmicmedia" in veri:
            bulunanlar.append("IPTC işareti: trainedAlgorithmicMedia (AI ile üretildi)")
        if b"c2pa" in veri and b"jumb" in veri:
            bulunanlar.append("C2PA içerik kimliği (Content Credentials) kaydı var")

        ai_isareti_var = kaynak is not None or b"trainedalgorithmicmedia" in veri

        # Kaynak belli değilse baytlarda araç/şirket adı ara
        if ai_isareti_var and kaynak is None:
            kaynak = _arac_bul(veri.decode("latin-1"))
            if kaynak is None and b"google" in veri:
                kaynak = "Google"
            kaynak = kaynak or "Bilinmiyor"

        return _sonuc(ai_isareti_var, kaynak, bulunanlar)

    except Exception as e:
        return {"basarili": False, "hata": f"Metadata okunamadı: {e}",
                "etiket_var": False, "kaynak": None, "bulunan_alanlar": []}


if __name__ == "__main__":
    import sys
    for yol in sys.argv[1:]:
        print(yol, "->", ai_etiketi_bul(yol))