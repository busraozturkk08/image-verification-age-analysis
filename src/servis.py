"""
Servis katmanı: Arayüz ile analiz modülleri arasındaki köprü.

Arayüz modülleri doğrudan import etmez, bu dosyadaki servisi çağırır.
Böylece bir modül hata verse ya da kütüphanesi eksik olsa bile program çökmez.

Tasarım kalıbı: SINGLETON
    AnalizServisi sınıfından program boyunca TEK bir nesne oluşturulur.
    Kaç kez AnalizServisi() yazılırsa yazılsın aynı nesne döner. Böylece
    yüklenen modüller (ve içlerindeki büyük yapay zekâ modelleri) bir kez
    yüklenir ve tekrar tekrar yüklenmez.
"""
import importlib
import threading

# (anahtar, kart başlığı, modül yolu, fonksiyon adı)
ANALIZLER = [
    ("ai_etiketi",       "AI Etiketi (US4)",       "src.ai_etiketi",       "ai_etiketi_bul"),
    ("kopyala_yapistir", "Kopyala-Yapıştır (US2)", "src.kopyala_yapistir", "kopyala_yapistir_tespit"),
    ("ai_sahtecilik",    "AI Sahtecilik (US3)",    "src.ai_sahtecilik",    "ai_sahtecilik_tespit"),
    ("kisi_say",         "Kişi Sayısı (US5)",      "src.kisi_say",         "kisi_say"),
    ("yas_tahmin",       "Yaş Tahmini (US6)",      "src.yas_tahmin",       "yas_tahmin"),
]


class AnalizServisi:
    """Analiz modüllerini güvenli şekilde çağıran servis (Singleton)."""

    _ornek = None                 # sınıfın tek nesnesi burada saklanır
    _kilit = threading.Lock()     # iki thread aynı anda ilk nesneyi oluşturmasın

    def __new__(cls):
        with cls._kilit:
            if cls._ornek is None:
                cls._ornek = super().__new__(cls)
                cls._ornek._fonksiyonlar = {}   # yüklenen fonksiyonların önbelleği
        return cls._ornek

    def _fonksiyonu_getir(self, modul_adi, fonksiyon_adi):
        """Modülü ilk ihtiyaçta yükler, sonraki çağrılarda önbellekten verir."""
        anahtar = f"{modul_adi}.{fonksiyon_adi}"
        if anahtar not in self._fonksiyonlar:
            modul = importlib.import_module(modul_adi)
            self._fonksiyonlar[anahtar] = getattr(modul, fonksiyon_adi)
        return self._fonksiyonlar[anahtar]

    def analiz_et(self, modul_adi, fonksiyon_adi, yol):
        """Bir analiz modülünü güvenli şekilde çağırır. Asla hata fırlatmaz."""
        # 1) Modülü ancak şimdi, ihtiyaç olunca yükle
        try:
            fonksiyon = self._fonksiyonu_getir(modul_adi, fonksiyon_adi)
        except ImportError as e:
            return {"basarili": False, "hata": f"Modül yüklenemedi (eksik kütüphane olabilir): {e}"}
        except AttributeError:
            return {"basarili": False, "hata": f"{fonksiyon_adi}() fonksiyonu bulunamadı."}
        except Exception as e:
            return {"basarili": False, "hata": f"Modül yüklenemedi (kodda hata olabilir): {e}"}

        # 2) Fonksiyonu çalıştır
        try:
            sonuc = fonksiyon(yol)
        except Exception as e:
            return {"basarili": False, "hata": f"Analiz sırasında hata: {e}"}

        # 3) Sonuç ekip sözleşmesine uyuyor mu?
        if not isinstance(sonuc, dict) or "basarili" not in sonuc:
            return {"basarili": False, "hata": f"{fonksiyon_adi}() beklenen formatta sonuç döndürmedi."}
        return sonuc


def analiz_et(modul_adi, fonksiyon_adi, yol):
    """Kısayol: tek servis nesnesi üzerinden analiz yapar."""
    return AnalizServisi().analiz_et(modul_adi, fonksiyon_adi, yol)


if __name__ == "__main__":
    import sys
    print("Singleton mu?", AnalizServisi() is AnalizServisi())
    yol = sys.argv[1]
    for anahtar, baslik, modul_adi, fonksiyon_adi in ANALIZLER:
        print(baslik, "->", analiz_et(modul_adi, fonksiyon_adi, yol))
    print("Olmayan modül ->", analiz_et("src.olmayan_modul", "x", yol))