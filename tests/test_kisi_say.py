from PIL import Image

from src import kisi_say as ks

ANAHTARLAR = {"basarili", "hata", "kisi_sayisi", "kutular"}


# ---------------- Yardımcılar ----------------
def resim_olustur(yol, boyut=(200, 300), renk="white", format_adi=None):
    """Geçici test resmi oluşturur (boyut = genişlik, yükseklik)."""
    Image.new("RGB", boyut, renk).save(yol, format_adi)
    return str(yol)


def sahte_model_ayarla(monkeypatch, kutular):
    """Gerçek YOLO yerine sabit kutular döndüren sahte tespit fonksiyonu koyar."""
    monkeypatch.setattr(ks, "_kisileri_bul", lambda img: kutular)


# ---------------- _hata ----------------
def test_hata_sozlugu_tum_anahtarlari_icerir():
    sonuc = ks._hata("deneme")
    assert set(sonuc) == ANAHTARLAR
    assert sonuc["basarili"] is False
    assert sonuc["kisi_sayisi"] == 0
    assert sonuc["kutular"] == []


# ---------------- _resmi_yukle ----------------
def test_resmi_yukle_gecerli_resim_okunur(tmp_path):
    img = ks._resmi_yukle(resim_olustur(tmp_path / "a.png", (120, 80)))
    assert img is not None
    assert img.shape == (80, 120, 3)


def test_resmi_yukle_turkce_karakterli_yolda_calisir(tmp_path):
    klasor = tmp_path / "Masaüstü" / "Büşra"
    klasor.mkdir(parents=True)
    assert ks._resmi_yukle(resim_olustur(klasor / "fotoğraf.png")) is not None


def test_resmi_yukle_olmayan_bos_ve_bozuk_dosya_none_doner(tmp_path):
    assert ks._resmi_yukle(str(tmp_path / "yok.png")) is None
    bos = tmp_path / "bos.png"
    bos.write_bytes(b"")
    assert ks._resmi_yukle(str(bos)) is None
    bozuk = tmp_path / "bozuk.jpg"
    bozuk.write_bytes(b"merhaba" * 50)
    assert ks._resmi_yukle(str(bozuk)) is None


def test_resmi_yukle_gif_ve_webp_okunur(tmp_path):
    assert ks._resmi_yukle(resim_olustur(tmp_path / "a.gif", format_adi="GIF")) is not None
    # Uzantısı .png ama içi WEBP olan dosya da içeriğine göre okunmalı
    assert ks._resmi_yukle(resim_olustur(tmp_path / "b.png", format_adi="WEBP")) is not None


# ---------------- _kutulari_hazirla ----------------
def test_kutulari_hazirla_ondalikli_degerleri_tam_sayiya_cevirir():
    kutular = ks._kutulari_hazirla([[10.4, 20.6, 50.5, 90.2]], 200, 300)
    assert kutular == [[10, 21, 50, 90]] or kutular == [[10, 21, 51, 90]]
    assert all(isinstance(d, int) for d in kutular[0])


def test_kutulari_hazirla_tasan_kutuyu_resim_icine_sinirlar():
    kutular = ks._kutulari_hazirla([[-10, -5, 400, 500]], 200, 300)
    assert kutular == [[0, 0, 200, 300]]


def test_kutulari_hazirla_alani_sifir_veya_ters_kutuyu_atar():
    ham = [[10, 10, 10, 50],      # genişlik 0
           [10, 50, 80, 50],      # yükseklik 0
           [80, 10, 20, 50],      # ters (x2 < x1)
           [20, 20, 100, 120]]    # geçerli
    assert ks._kutulari_hazirla(ham, 200, 300) == [[20, 20, 100, 120]]


def test_kutulari_hazirla_tamamen_disarida_kalan_kutuyu_atar():
    assert ks._kutulari_hazirla([[500, 500, 600, 700]], 200, 300) == []


def test_kutulari_hazirla_bos_liste_bos_doner():
    assert ks._kutulari_hazirla([], 200, 300) == []


def test_kutulari_hazirla_ek_degerleri_yoksayar():
    # YOLO bazen [x1, y1, x2, y2, guven, sinif] verir; ilk dördü yeterli
    assert ks._kutulari_hazirla([[10, 10, 60, 90, 0.9, 0]], 200, 300) == [[10, 10, 60, 90]]


# ---------------- kisi_say (ana fonksiyon) - sahte modelle ----------------
def test_ana_olmayan_dosya_hata_dondurur(tmp_path):
    sonuc = ks.kisi_say(str(tmp_path / "yok.png"))
    assert set(sonuc) == ANAHTARLAR
    assert sonuc["basarili"] is False
    assert sonuc["hata"]


def test_ana_bos_ve_none_yol_hata_dondurur():
    for yol in (None, ""):
        sonuc = ks.kisi_say(yol)
        assert sonuc["basarili"] is False
        assert set(sonuc) == ANAHTARLAR


def test_ana_cok_kucuk_resim_reddedilir(tmp_path):
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "k.png", (20, 20)))
    assert sonuc["basarili"] is False
    assert "küçük" in sonuc["hata"]


def test_ana_kisi_yoksa_sifir_doner(tmp_path, monkeypatch):
    sahte_model_ayarla(monkeypatch, [])
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "a.png"))
    assert sonuc == {"basarili": True, "hata": None, "kisi_sayisi": 0, "kutular": []}


def test_ana_kutular_dogru_formatta_ve_sayida_doner(tmp_path, monkeypatch):
    sahte_model_ayarla(monkeypatch, [[10, 20, 100, 280], [110, 30, 190, 290]])
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "a.png", (200, 300)))
    assert sonuc["basarili"] is True
    assert sonuc["kisi_sayisi"] == 2
    assert sonuc["kutular"] == [[10, 20, 100, 280], [110, 30, 190, 290]]
    for x1, y1, x2, y2 in sonuc["kutular"]:
        assert x2 > x1 and y2 > y1      # [x1, y1, x2, y2]: sol üst, sağ alt


def test_ana_bozuk_kutular_sayiya_katilmaz(tmp_path, monkeypatch):
    sahte_model_ayarla(monkeypatch, [[10, 20, 100, 280], [50, 50, 50, 90]])
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "a.png", (200, 300)))
    assert sonuc["kisi_sayisi"] == 1


def test_ana_turkce_yolda_calisir(tmp_path, monkeypatch):
    sahte_model_ayarla(monkeypatch, [[10, 20, 100, 280]])
    klasor = tmp_path / "Masaüstü" / "Büşra"
    klasor.mkdir(parents=True)
    sonuc = ks.kisi_say(resim_olustur(klasor / "fotoğraf.png", (200, 300)))
    assert sonuc["basarili"] is True
    assert sonuc["kisi_sayisi"] == 1


# ---------------- Hata dalları ----------------
def test_ana_ultralytics_yoksa_anlasilir_mesaj_verir(tmp_path, monkeypatch):
    def yok(_img):
        raise ImportError("No module named 'ultralytics'")
    monkeypatch.setattr(ks, "_kisileri_bul", yok)
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is False
    assert "ultralytics" in sonuc["hata"]


def test_ana_model_dosyasi_yoksa_ve_yuklenemezse_acik_mesaj_verir(tmp_path, monkeypatch):
    def patlayan(_img):
        raise OSError("indirilemedi")
    monkeypatch.setattr(ks, "_kisileri_bul", patlayan)
    monkeypatch.setattr(ks, "MODEL_DOSYASI", tmp_path / "olmayan_model.pt")
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is False
    assert "models/yolov8n.pt" in sonuc["hata"]


def test_ana_model_dosyasi_varken_tespit_hatasi_ayri_mesaj_verir(tmp_path, monkeypatch):
    model = tmp_path / "model.pt"
    model.write_bytes(b"x")
    def patlayan(_img):
        raise RuntimeError("tespit patladı")
    monkeypatch.setattr(ks, "_kisileri_bul", patlayan)
    monkeypatch.setattr(ks, "MODEL_DOSYASI", model)
    sonuc = ks.kisi_say(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is False
    assert "tespit patladı" in sonuc["hata"]
    assert "models/yolov8n.pt" not in sonuc["hata"]