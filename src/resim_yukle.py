import os
from PIL import Image, UnidentifiedImageError

DESTEKLENEN_FORMATLAR = ["JPEG", "PNG", "GIF", "WEBP", "BMP"]


def _hata(mesaj):
    """Hata durumunda da aynı anahtarları döndürürüz ki arayüz şaşırmasın."""
    return {"basarili": False, "hata": mesaj,
            "format": None, "genislik": None, "yukseklik": None}


def resim_yukle(yol):
    # 1) Dosya var mı?
    if not yol or not os.path.isfile(yol):
        return _hata("Dosya bulunamadı.")

    # 2) İçi gerçekten resim mi, bozuk mu?
    try:
        with Image.open(yol) as resim:
            resim.load()
            format_adi = resim.format
            genislik, yukseklik = resim.size
    except UnidentifiedImageError:
        return _hata("Bu dosya bir resim değil. Desteklenen formatlar: "
                     + ", ".join(DESTEKLENEN_FORMATLAR))
    except Exception:
        return _hata("Resim bozuk veya okunamıyor.")

    # 3) Format destekleniyor mu?
    if format_adi not in DESTEKLENEN_FORMATLAR:
        return _hata(f"{format_adi} formatı desteklenmiyor. Desteklenen formatlar: "
                     + ", ".join(DESTEKLENEN_FORMATLAR))

    return {"basarili": True, "hata": None,
            "format": format_adi, "genislik": genislik, "yukseklik": yukseklik}


if __name__ == "__main__":  # pragma: no cover  (elle deneme için)
    print(resim_yukle("test_resimleri/deneme.jpg"))
    print(resim_yukle("README.md"))
    print(resim_yukle("olmayan_dosya.png"))