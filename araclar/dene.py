"""
Geliştirici aracı: analiz modüllerini arayüz olmadan, komut satırından dener.
Uygulamanın parçası değildir; uygulama main.py üzerinden çalışır.

Kullanım (proje klasöründe, venv aktifken):
    python -m araclar.dene ai_sahtecilik test_resimleri/deneme3.jpg
    python -m araclar.dene hepsi test_resimleri/deneme3.jpg test_resimleri/deneme4.jpg

Analiz adları src/servis.py'deki ANALIZLER listesinden gelir
(ai_etiketi, kopyala_yapistir, ai_sahtecilik, kisi_say, yas_tahmin) ya da "hepsi".
Modüller servis üzerinden çağrılır: bir modül hata verse bile araç çökmez.

Not: Eskiden her modülün sonunda bir `if __name__ == "__main__":` bloğu vardı.
Komut satırından gelen dosya yolu oradan doğrudan dosya açma fonksiyonlarına gittiği için
SonarCloud bunu "path traversal" (pythonsecurity:S8707) olarak işaretledi. Masaüstü uygulamasında
yolu programı kendi yetkisiyle çalıştıran kişi verdiği için gerçek bir güven sınırı yok; yine de
geliştirici denemesi ürün kodundan bu araca taşındı (bkz. README / rapor notları).
"""
import logging
import os
import sys

# Uygulamadaki ayarların aynısı (main.py): TensorFlow/DeepFace yüklenmeden ÖNCE
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")

from src.servis import ANALIZLER, analiz_et  # noqa: E402  (ayarlardan sonra yüklenmeli)

KULLANIM = ("Kullanım: python -m araclar.dene <analiz|hepsi> <resim> [resim ...]\n"
            "Analizler: " + ", ".join(a for a, *_ in ANALIZLER) + ", hepsi")


def secilenler(ad):
    """Ada göre ANALIZLER satırlarını döndürür; bilinmeyen adda boş liste."""
    if ad == "hepsi":
        return list(ANALIZLER)
    return [satir for satir in ANALIZLER if satir[0] == ad]


def calistir(argumanlar):
    """Komut satırı argümanlarını işler; çıkış kodunu döndürür (0: tamam, 2: kullanım hatası)."""
    if len(argumanlar) < 2:
        print(KULLANIM)
        return 2
    analizler = secilenler(argumanlar[0])
    if not analizler:
        print(f"Bilinmeyen analiz: {argumanlar[0]}\n{KULLANIM}")
        return 2
    for yol in argumanlar[1:]:
        print(f"\n=== {yol}")
        for _, baslik, modul_adi, fonksiyon_adi in analizler:
            print(f"{baslik} -> {analiz_et(modul_adi, fonksiyon_adi, yol)}")
    return 0


if __name__ == "__main__":
    # INFO: US3'ün Grad-CAM kontrol satırı (ana modelle aynı olasılık) görünsün
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.exit(calistir(sys.argv[1:]))