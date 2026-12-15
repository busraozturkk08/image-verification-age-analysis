"""araclar/dene.py: geliştirici aracı. Ürün kodu değil ama yanlış kullanımda çökmemeli."""
from PIL import Image

from araclar import dene


def test_eksik_arguman_kullanim_gosterir(capsys):
    assert dene.calistir([]) == 2
    assert "Kullanım" in capsys.readouterr().out


def test_bilinmeyen_analiz_reddedilir(capsys):
    assert dene.calistir(["olmayan", "a.jpg"]) == 2
    assert "Bilinmeyen analiz" in capsys.readouterr().out


def test_hepsi_tum_analizleri_secer():
    assert len(dene.secilenler("hepsi")) == len(dene.ANALIZLER)


def test_tek_analiz_calisir(tmp_path, capsys):
    yol = tmp_path / "düz resim.png"
    Image.new("RGB", (64, 64), "white").save(yol)
    assert dene.calistir(["ai_etiketi", str(yol)]) == 0
    cikti = capsys.readouterr().out
    assert "AI Etiketi (US4)" in cikti
    assert "'basarili': True" in cikti


def test_olmayan_dosya_cokertmez(tmp_path, capsys):
    # Modül hatası servis tarafından yakalanır; araç yine 0 döner ve sonucu yazar
    assert dene.calistir(["ai_etiketi", str(tmp_path / "yok.jpg")]) == 0
    assert "'basarili': False" in capsys.readouterr().out