"""
Servis katmanı: Arayüz ile analiz modülleri arasındaki köprü.

Arayüz modülleri doğrudan import etmez, bu dosyadaki analiz_et() fonksiyonunu çağırır.
Böylece bir modül hata verse ya da kütüphanesi eksik olsa bile program çökmez.
"""
import importlib

# (anahtar, kart başlığı, modül yolu, fonksiyon adı)
ANALIZLER = [
    ("ai_etiketi",       "AI Etiketi (US4)",       "src.ai_etiketi",       "ai_etiketi_bul"),
    ("kopyala_yapistir", "Kopyala-Yapıştır (US2)", "src.kopyala_yapistir", "kopyala_yapistir_tespit"),
    ("ai_sahtecilik",    "AI Sahtecilik (US3)",    "src.ai_sahtecilik",    "ai_sahtecilik_tespit"),
    ("kisi_say",         "Kişi Sayısı (US5)",      "src.kisi_say",         "kisi_say"),
    ("yas_tahmin",       "Yaş Tahmini (US6)",      "src.yas_tahmin",       "yas_tahmin"),
]


def analiz_et(modul_adi, fonksiyon_adi, yol):
    """Bir analiz modülünü güvenli şekilde çağırır. Asla hata fırlatmaz."""
    # 1) Modülü ancak şimdi, ihtiyaç olunca yükle
    try:
        modul = importlib.import_module(modul_adi)
        fonksiyon = getattr(modul, fonksiyon_adi)
    except ImportError as e:
        return {"basarili": False, "hata": f"Modül yüklenemedi (eksik kütüphane olabilir): {e}"}
    except AttributeError:
        return {"basarili": False, "hata": f"{fonksiyon_adi}() fonksiyonu bulunamadı."}

    # 2) Fonksiyonu çalıştır
    try:
        sonuc = fonksiyon(yol)
    except Exception as e:
        return {"basarili": False, "hata": f"Analiz sırasında hata: {e}"}

    # 3) Sonuç ekip sözleşmesine uyuyor mu?
    if not isinstance(sonuc, dict) or "basarili" not in sonuc:
        return {"basarili": False, "hata": f"{fonksiyon_adi}() beklenen formatta sonuç döndürmedi."}
    return sonuc


if __name__ == "__main__":
    import sys
    yol = sys.argv[1]
    for anahtar, baslik, modul_adi, fonksiyon_adi in ANALIZLER:
        print(baslik, "->", analiz_et(modul_adi, fonksiyon_adi, yol))
    print("Olmayan modül ->", analiz_et("src.olmayan_modul", "x", yol))