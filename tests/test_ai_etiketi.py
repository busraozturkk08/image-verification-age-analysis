"""
US4 - ai_etiketi_bul() için unit testler.
Çalıştırmak için proje klasöründe:  python -m pytest tests -v
"""
import os

import pytest
from PIL import Image, PngImagePlugin

from src.ai_etiketi import ai_etiketi_bul


def test_metadatasi_olmayan_resimde_etiket_yok(tmp_path):
    yol = tmp_path / "duz.jpg"
    Image.new("RGB", (64, 64), "green").save(yol)
    sonuc = ai_etiketi_bul(str(yol))
    assert sonuc["basarili"] is True
    assert sonuc["etiket_var"] is False
    assert sonuc["bulunan_alanlar"] == []


def test_stable_diffusion_parametreleri_bulunur(tmp_path):
    bilgi = PngImagePlugin.PngInfo()
    bilgi.add_text("parameters", "a cat, Steps: 20, Sampler: Euler")
    yol = tmp_path / "sd.png"
    Image.new("RGB", (64, 64)).save(yol, pnginfo=bilgi)

    sonuc = ai_etiketi_bul(str(yol))
    assert sonuc["etiket_var"] is True
    assert sonuc["kaynak"] == "Stable Diffusion"


def test_software_alaninda_midjourney_bulunur(tmp_path):
    bilgi = PngImagePlugin.PngInfo()
    bilgi.add_text("Software", "Midjourney v6")
    yol = tmp_path / "mj.png"
    Image.new("RGB", (64, 64)).save(yol, pnginfo=bilgi)

    sonuc = ai_etiketi_bul(str(yol))
    assert sonuc["etiket_var"] is True
    assert sonuc["kaynak"] == "Midjourney"


def test_iptc_ai_isareti_bulunur(tmp_path):
    xmp = (b"<x:xmpmeta><Iptc4xmpExt:DigitalSourceType>"
           b"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
           b"</Iptc4xmpExt:DigitalSourceType></x:xmpmeta>")
    yol = tmp_path / "iptc.jpg"
    Image.new("RGB", (64, 64)).save(yol, xmp=xmp)

    sonuc = ai_etiketi_bul(str(yol))
    assert sonuc["etiket_var"] is True
    assert any("trainedAlgorithmicMedia" in alan for alan in sonuc["bulunan_alanlar"])


def test_normal_program_adi_ai_sayilmaz(tmp_path):
    # Picasa, Photoshop gibi normal programlar yanlış alarm vermemeli
    exif = Image.Exif()
    exif[305] = "Picasa"          # 305 = Software alanı
    yol = tmp_path / "picasa.jpg"
    Image.new("RGB", (64, 64)).save(yol, exif=exif)

    assert ai_etiketi_bul(str(yol))["etiket_var"] is False


def test_resim_olmayan_dosyada_hata_doner(tmp_path):
    yol = tmp_path / "notlar.txt"
    yol.write_text("merhaba")
    sonuc = ai_etiketi_bul(str(yol))
    assert sonuc["basarili"] is False
    assert sonuc["etiket_var"] is False


GERCEK_AI_RESMI = os.path.join("test_resimleri", "ai_kedi.png")


@pytest.mark.skipif(not os.path.exists(GERCEK_AI_RESMI), reason="ai_kedi.png bulunamadı")
def test_gercek_gemini_resmi():
    sonuc = ai_etiketi_bul(GERCEK_AI_RESMI)
    assert sonuc["basarili"] is True
    assert sonuc["etiket_var"] is True



def test_beklenmeyen_hata_programi_cokertmez(tmp_path, monkeypatch):
    # Metadata okunurken beklenmeyen bir hata olursa fonksiyon hata fırlatmamalı,
    # basarili=False ve anlaşılır bir mesaj döndürmeli (program çökmemeli).
    import src.ai_etiketi as modul

    yol = tmp_path / "duz.jpg"
    Image.new("RGB", (64, 64)).save(yol)

    def patlat(*args, **kwargs):
        raise RuntimeError("deneme hatası")

    monkeypatch.setattr(modul, "_metin_alanlari", patlat)
    sonuc = ai_etiketi_bul(str(yol))
    assert sonuc["basarili"] is False
    assert sonuc["etiket_var"] is False
    assert "Metadata okunamadı" in sonuc["hata"]