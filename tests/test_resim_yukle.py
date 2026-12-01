"""
US1 - resim_yukle() için unit testler.
Çalıştırmak için proje klasöründe:  python -m pytest tests -v
"""
from PIL import Image

from src.resim_yukle import resim_yukle


def resim_olustur(klasor, dosya_adi, format_adi, boyut=(120, 80)):
    """Test için geçici bir resim dosyası oluşturur ve yolunu döndürür."""
    yol = klasor / dosya_adi
    Image.new("RGB", boyut, "blue").save(yol, format_adi)
    return str(yol)


def test_jpeg_basariyla_acilir(tmp_path):
    sonuc = resim_yukle(resim_olustur(tmp_path, "foto.jpg", "JPEG"))
    assert sonuc["basarili"] is True
    assert sonuc["hata"] is None
    assert sonuc["format"] == "JPEG"
    assert sonuc["genislik"] == 120
    assert sonuc["yukseklik"] == 80


def test_png_gif_webp_bmp_desteklenir(tmp_path):
    for dosya_adi, format_adi in [("a.png", "PNG"), ("a.gif", "GIF"),
                                  ("a.webp", "WEBP"), ("a.bmp", "BMP")]:
        sonuc = resim_yukle(resim_olustur(tmp_path, dosya_adi, format_adi))
        assert sonuc["basarili"] is True, dosya_adi
        assert sonuc["format"] == format_adi


def test_metin_dosyasi_reddedilir(tmp_path):
    yol = tmp_path / "belge.txt"
    yol.write_text("bu bir resim değil")
    sonuc = resim_yukle(str(yol))
    assert sonuc["basarili"] is False
    assert "resim değil" in sonuc["hata"]


def test_uzantisi_jpg_olan_sahte_dosya_reddedilir(tmp_path):
    yol = tmp_path / "sahte.jpg"
    yol.write_bytes(b"merhaba dunya" * 50)
    assert resim_yukle(str(yol))["basarili"] is False


def test_uzantisi_yanlis_olan_resim_gercek_formatiyla_taninir(tmp_path):
    # Gemini örneğindeki gibi: adı .png ama içi WEBP
    yol = resim_olustur(tmp_path, "aslinda_webp.png", "WEBP")
    sonuc = resim_yukle(yol)
    assert sonuc["basarili"] is True
    assert sonuc["format"] == "WEBP"


def test_yarim_kalmis_jpeg_bozuk_olarak_reddedilir(tmp_path):
    tam = resim_olustur(tmp_path, "tam.jpg", "JPEG", boyut=(400, 400))
    with open(tam, "rb") as f:
        veri = f.read()
    yarim = tmp_path / "yarim.jpg"
    yarim.write_bytes(veri[: len(veri) // 3])   # dosyanın sadece üçte biri
    sonuc = resim_yukle(str(yarim))
    assert sonuc["basarili"] is False
    assert "bozuk" in sonuc["hata"]


def test_desteklenmeyen_format_reddedilir(tmp_path):
    sonuc = resim_yukle(resim_olustur(tmp_path, "a.tiff", "TIFF"))
    assert sonuc["basarili"] is False
    assert "TIFF formatı desteklenmiyor" in sonuc["hata"]


def test_olmayan_dosya_ve_bos_yol(tmp_path):
    assert resim_yukle(str(tmp_path / "yok.png"))["hata"] == "Dosya bulunamadı."
    assert resim_yukle("")["basarili"] is False
    assert resim_yukle(None)["basarili"] is False
    assert resim_yukle(str(tmp_path))["basarili"] is False   # klasör verilirse


def test_turkce_karakterli_yol(tmp_path):
    klasor = tmp_path / "Masaüstü_Büşra"
    klasor.mkdir()
    sonuc = resim_yukle(resim_olustur(klasor, "fotoğraf_çiçek.jpg", "JPEG"))
    assert sonuc["basarili"] is True


def test_hata_durumunda_da_tum_anahtarlar_var(tmp_path):
    sonuc = resim_yukle(str(tmp_path / "yok.png"))
    for anahtar in ("basarili", "hata", "format", "genislik", "yukseklik"):
        assert anahtar in sonuc