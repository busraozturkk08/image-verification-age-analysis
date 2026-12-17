"""
Servis katmanı (src/servis.py) white box testleri.

Servis, arayüz ile analiz modülleri arasındaki köprü ve "asla hata fırlatmaz" sözü veriyor.
Gerçek analiz modülleri yerine sahte modüller kullanılır: servisin kendisi sınanır, modüller değil.
  - Singleton: kaç kez oluşturulursa oluşturulsun tek nesne
  - Önbellek: modül bir kez yüklenir
  - Yükleme hataları: eksik modül, eksik fonksiyon, import sırasında çöken modül
  - Çalışma hataları: fonksiyonun fırlattığı hata, sözleşmeye uymayan sonuç
"""
import sys
import types

import pytest

from src import servis
from src.servis import AnalizServisi, analiz_et


@pytest.fixture(autouse=True)
def temiz_servis(monkeypatch):
    """Her test yeni bir singleton ile başlar; önbellek testler arasında taşınmaz.
    Test bitince monkeypatch asıl nesneyi geri koyar."""
    monkeypatch.setattr(AnalizServisi, "_ornek", None)


def sahte_modul(monkeypatch, ad, **fonksiyonlar):
    """Verilen fonksiyonları içeren sahte bir modülü import edilebilir hale getirir."""
    modul = types.ModuleType(ad)
    for isim, fonksiyon in fonksiyonlar.items():
        setattr(modul, isim, fonksiyon)
    monkeypatch.setitem(sys.modules, ad, modul)
    return modul


# ---------------- Singleton ----------------
def test_singleton_her_seferinde_ayni_nesne():
    assert AnalizServisi() is AnalizServisi()


def test_modul_bir_kez_yuklenir_sonra_onbellekten_gelir(monkeypatch):
    sahte_modul(monkeypatch, "sahte_analiz", analiz=lambda yol: {"basarili": True})
    servis_nesnesi = AnalizServisi()
    ilk = servis_nesnesi._fonksiyonu_getir("sahte_analiz", "analiz")
    # Modül sys.modules'tan silinse bile önbellekteki fonksiyon kullanılmalı
    monkeypatch.delitem(sys.modules, "sahte_analiz")
    ikinci = servis_nesnesi._fonksiyonu_getir("sahte_analiz", "analiz")
    assert ilk is ikinci


# ---------------- Başarılı çağrı ----------------
def test_gecerli_sonuc_oldugu_gibi_doner(monkeypatch):
    beklenen = {"basarili": True, "hata": None, "deger": 42}
    sahte_modul(monkeypatch, "sahte_analiz", analiz=lambda yol: beklenen)
    assert analiz_et("sahte_analiz", "analiz", "a.jpg") is beklenen


def test_dosya_yolu_fonksiyona_aynen_iletilir(monkeypatch):
    gelen = []
    sahte_modul(monkeypatch, "sahte_analiz",
                analiz=lambda yol: gelen.append(yol) or {"basarili": True})
    analiz_et("sahte_analiz", "analiz", "C:/Masaüstü/fotoğraf.jpg")
    assert gelen == ["C:/Masaüstü/fotoğraf.jpg"]


# ---------------- Yükleme hataları ----------------
def test_olmayan_modul_eksik_kutuphane_mesaji_verir():
    sonuc = analiz_et("src.olmayan_modul_xyz", "analiz", "a.jpg")
    assert sonuc["basarili"] is False
    assert "Modül yüklenemedi" in sonuc["hata"]
    assert "eksik kütüphane" in sonuc["hata"]


def test_olmayan_fonksiyon_anlasilir_mesaj_verir(monkeypatch):
    sahte_modul(monkeypatch, "sahte_analiz")
    sonuc = analiz_et("sahte_analiz", "olmayan_fonksiyon", "a.jpg")
    assert sonuc["basarili"] is False
    assert "olmayan_fonksiyon() fonksiyonu bulunamadı" in sonuc["hata"]


def test_import_sirasinda_coken_modul_programi_cokertmez(tmp_path, monkeypatch):
    # Modülün kendisinde hata var (ör. dosya başında bir hata): ImportError değil, başka bir istisna
    (tmp_path / "bozuk_analiz_modulu.py").write_text('raise ValueError("modülde hata")\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sonuc = analiz_et("bozuk_analiz_modulu", "analiz", "a.jpg")
    assert sonuc["basarili"] is False
    assert "kodda hata olabilir" in sonuc["hata"]
    assert "modülde hata" in sonuc["hata"]


# ---------------- Çalışma hataları ----------------
def test_analiz_sirasinda_hata_yakalanir(monkeypatch):
    def patla(yol):
        raise RuntimeError("model çöktü")
    sahte_modul(monkeypatch, "sahte_analiz", analiz=patla)
    sonuc = analiz_et("sahte_analiz", "analiz", "a.jpg")
    assert sonuc["basarili"] is False
    assert "Analiz sırasında hata" in sonuc["hata"]
    assert "model çöktü" in sonuc["hata"]


@pytest.mark.parametrize("bozuk_sonuc", [None, "tamam", [1, 2], {"hata": None}])
def test_sozlesmeye_uymayan_sonuc_reddedilir(monkeypatch, bozuk_sonuc):
    # Ekip sözleşmesi: her modül "basarili" anahtarı olan bir sözlük döndürür
    sahte_modul(monkeypatch, "sahte_analiz", analiz=lambda yol: bozuk_sonuc)
    sonuc = analiz_et("sahte_analiz", "analiz", "a.jpg")
    assert sonuc["basarili"] is False
    assert "beklenen formatta sonuç döndürmedi" in sonuc["hata"]


def test_analizler_listesindeki_her_modul_ve_fonksiyon_var():
    # Arayüzün kart listesi bu tablodan gelir; yazım hatası bir kartı sessizce bozardı.
    # Modüller gerçekten yüklenmez (TensorFlow/PyTorch yüklemek yavaş): sadece dosya ve isim kontrolü.
    import ast
    from pathlib import Path
    kok = Path(servis.__file__).resolve().parent.parent
    for _, _, modul_adi, fonksiyon_adi in servis.ANALIZLER:
        dosya = kok / (modul_adi.replace(".", "/") + ".py")
        assert dosya.is_file(), f"{dosya} yok"
        agac = ast.parse(dosya.read_text(encoding="utf-8"))
        isimler = {d.name for d in agac.body if isinstance(d, ast.FunctionDef)}
        assert fonksiyon_adi in isimler, f"{modul_adi} içinde {fonksiyon_adi}() yok"
