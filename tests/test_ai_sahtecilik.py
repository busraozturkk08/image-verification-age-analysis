"""
US3 (ai_sahtecilik) white box testleri.
Gerçek modeller ve yüz dedektörü yerine sahte fonksiyonlar kullanılır;
böylece testler TensorFlow/DeepFace olmadan, saniyeler içinde çalışır.
"""
import numpy as np
import pytest
from PIL import Image

from src import ai_sahtecilik as ais

ANAHTARLAR = {"basarili", "hata", "sonuclar", "ortalama", "sahte", "yuz_sayisi", "yuzler", "isi_haritasi_yolu"}


# ---------------- Yardımcılar ----------------
def resim_olustur(yol, boyut=(300, 200), renk="white", format_adi=None):
    """Geçici test resmi oluşturur (boyut = genişlik, yükseklik)."""
    Image.new("RGB", boyut, renk).save(yol, format_adi)
    return str(yol)


@pytest.fixture(autouse=True)
def isi_haritasi_kapali(monkeypatch, tmp_path):
    """Testlerde gerçek Xception kurulmasın: ısı haritası varsayılan olarak kapalı, çıktılar geçici klasöre."""
    monkeypatch.setattr(ais, "ISI_HARITASI", False)
    monkeypatch.setattr(ais, "CIKTI_KLASORU", tmp_path / "cikti")


@pytest.fixture
def model_dosyalari_var(tmp_path, monkeypatch):
    """Model ağırlık dosyaları varmış gibi davranır (içerikleri kullanılmaz)."""
    a, b = tmp_path / "a.weights.h5", tmp_path / "b.weights.h5"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    monkeypatch.setattr(ais, "A_AGIRLIK", a)
    monkeypatch.setattr(ais, "B_AGIRLIK", b)


def sahte_ortam(monkeypatch, yuzler, olasiliklar=None):
    """Yüz dedektörünü ve modelleri sabit cevap veren sahte fonksiyonlarla değiştirir."""
    monkeypatch.setattr(ais, "_yuzleri_bul", lambda rgb: yuzler)
    if olasiliklar is not None:
        monkeypatch.setattr(ais, "_tahmin_et", lambda girdiler: olasiliklar)


# ---------------- _hata ----------------
def test_hata_sozlugu_tum_anahtarlari_icerir():
    sonuc = ais._hata("deneme")
    assert set(sonuc) == ANAHTARLAR
    assert sonuc["basarili"] is False
    assert sonuc["sahte"] is False
    assert sonuc["sonuclar"] == []


# ---------------- _resmi_yukle ----------------
def test_resmi_yukle_turkce_karakterli_yolda_calisir(tmp_path):
    klasor = tmp_path / "Masaüstü" / "Büşra"
    klasor.mkdir(parents=True)
    rgb = ais._resmi_yukle(resim_olustur(klasor / "fotoğraf.png"))
    assert rgb is not None
    assert rgb.shape == (200, 300, 3)


def test_resmi_yukle_gif_okunur_bozuk_dosya_none_doner(tmp_path):
    assert ais._resmi_yukle(resim_olustur(tmp_path / "a.gif", format_adi="GIF")) is not None
    bozuk = tmp_path / "bozuk.jpg"
    bozuk.write_bytes(b"merhaba" * 50)
    assert ais._resmi_yukle(str(bozuk)) is None
    assert ais._resmi_yukle(str(tmp_path / "yok.png")) is None


def test_resmi_yukle_buyuk_resmi_kucultur(tmp_path):
    rgb = ais._resmi_yukle(resim_olustur(tmp_path / "buyuk.png", (4000, 2000)))
    assert max(rgb.shape[:2]) == ais.MAKS_KENAR


# ---------------- _yuzu_kirp ----------------
def test_yuzu_kirp_kare_ve_buyutulmus_doner():
    rgb = np.zeros((500, 500, 3), np.uint8)
    yuz = ais._yuzu_kirp(rgb, (200, 200, 100, 80))
    assert yuz.shape[0] == yuz.shape[1] == int(100 * ais.YUZ_PAYI)


def test_yuzu_kirp_kenardaki_yuzde_tasmaz():
    # Yüz resmin sol üst köşesinde: kırpma resmin dışına taşmalı ama hata vermemeli
    rgb = np.zeros((300, 300, 3), np.uint8)
    yuz = ais._yuzu_kirp(rgb, (0, 0, 100, 100))
    assert yuz.shape == (int(100 * ais.YUZ_PAYI), int(100 * ais.YUZ_PAYI), 3)


# ---------------- _model_girdisi ----------------
def test_model_girdisi_boyutu_ve_tipi_dogru():
    girdi = ais._model_girdisi(np.zeros((97, 97, 3), np.uint8))
    assert girdi.shape == (ais.GIRIS_BOYUTU, ais.GIRIS_BOYUTU, 3)
    assert girdi.dtype == np.float32


# ---------------- ai_sahtecilik_tespit ----------------
def test_model_dosyasi_yoksa_hata_mesaji_doner(tmp_path, monkeypatch):
    monkeypatch.setattr(ais, "A_AGIRLIK", tmp_path / "yok.weights.h5")
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is False
    assert "models/" in sonuc["hata"]


def test_yuz_yoksa_uyari_doner_ve_gercek_demez(tmp_path, monkeypatch, model_dosyalari_var):
    # En önemli test: yüz yokken "Karar: GERÇEK" gösterilmemeli
    sahte_ortam(monkeypatch, yuzler=[])
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "manzara.png"))
    assert sonuc["basarili"] is False
    assert "yüz bulunamadı" in sonuc["hata"]
    assert sonuc["sonuclar"] == []


def test_birden_fazla_yuzde_en_yuksek_olasilik_alinir(tmp_path, monkeypatch, model_dosyalari_var):
    # İki yüz %10, bir yüz %95 sahte: ortalama alınsaydı sahte yüz gözden kaçardı
    sahte_ortam(monkeypatch, yuzler=[(10, 10, 50, 50)] * 3,
                olasiliklar={ais.YONTEM_A: [0.10, 0.10, 0.95], ais.YONTEM_B: [0.10, 0.10, 0.85]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "kalabalik.png"))
    assert sonuc["basarili"] is True
    assert [s["sahte_olasiligi"] for s in sonuc["sonuclar"]] == [0.95, 0.85]
    assert sonuc["ortalama"] == pytest.approx(0.90)
    assert sonuc["sahte"] is True
    assert sonuc["yuz_sayisi"] == 3


def test_gercek_yuzde_karar_gercek_olur(tmp_path, monkeypatch, model_dosyalari_var):
    sahte_ortam(monkeypatch, yuzler=[(10, 10, 50, 50)],
                olasiliklar={ais.YONTEM_A: [0.20], ais.YONTEM_B: [0.30]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "gercek.png"))
    assert sonuc["sahte"] is False
    assert all(0.0 <= s["sahte_olasiligi"] <= 1.0 for s in sonuc["sonuclar"])


def test_olasiliklar_yuzde_degil_0_1_araliginda(tmp_path, monkeypatch, model_dosyalari_var):
    # Arayüz değeri 100 ile çarpıyor; 91 döndürülürse ekranda "%9100" görünürdü
    sahte_ortam(monkeypatch, yuzler=[(10, 10, 50, 50)],
                olasiliklar={ais.YONTEM_A: [0.91], ais.YONTEM_B: [0.74]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png"))
    assert all(s["sahte_olasiligi"] <= 1.0 for s in sonuc["sonuclar"])


def test_beklenmeyen_hatada_cokmez(tmp_path, monkeypatch, model_dosyalari_var):
    def patla(rgb):
        raise RuntimeError("dedektör çöktü")
    monkeypatch.setattr(ais, "_yuzleri_bul", patla)
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is False
    assert "dedektör çöktü" in sonuc["hata"]
    assert set(sonuc) == ANAHTARLAR


def test_kutuphane_eksikse_anlasilir_mesaj_doner(tmp_path, monkeypatch, model_dosyalari_var):
    def eksik(rgb):
        raise ImportError("No module named 'deepface'")
    monkeypatch.setattr(ais, "_yuzleri_bul", eksik)
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is False
    assert "kütüphane" in sonuc["hata"]


def test_arayuz_bicimlendiricisi_sonucu_gosterebilir(tmp_path, monkeypatch, model_dosyalari_var):
    # Entegrasyon kontrolü: İdal'ın bicimlendirici'si bu sözlüğü hatasız kart metnine çevirmeli
    from arayuz.bicimlendirici import karta_yazi
    sahte_ortam(monkeypatch, yuzler=[(10, 10, 50, 50)],
                olasiliklar={ais.YONTEM_A: [0.91], ais.YONTEM_B: [0.74]})
    metin, durum = karta_yazi("ai_sahtecilik", ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png")))
    assert "%91" in metin
    assert "Karar: SAHTE" in metin
    assert durum == "supheli"


def test_her_yuz_icin_kutu_ve_olasilik_doner(tmp_path, monkeypatch, model_dosyalari_var):
    # Arayüz yüzleri resmin üzerinde işaretleyebilsin diye her yüzün kutusu dönmeli.
    # 4000 piksellik resim analizde 1600'e küçülür; kutular orijinal boyuta çevrilmeli.
    sahte_ortam(monkeypatch, yuzler=[(100, 100, 50, 50), (400, 200, 60, 60)],
                olasiliklar={ais.YONTEM_A: [0.10, 0.90], ais.YONTEM_B: [0.20, 0.80]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "buyuk.png", boyut=(4000, 2000)))
    assert len(sonuc["yuzler"]) == 2
    assert sonuc["yuzler"][0]["kutu"] == [250, 250, 375, 375]
    assert sonuc["yuzler"][0]["sahte"] is False
    assert sonuc["yuzler"][1]["sahte"] is True
    assert sonuc["yuzler"][1]["sahte_olasiligi"] == pytest.approx(0.85)


# ---------------- Grad-CAM ısı haritası ----------------
def sahte_gradcam(girdiler):
    """Gerçek Xception yerine sabit haritalar döndürür: her yüzde en etkili bölge yüzün ortası."""
    cam = np.zeros((7, 7), np.float32)
    cam[3, 3] = 1.0
    return [cam] * len(girdiler), [0.9] * len(girdiler)


def test_isi_haritasi_orijinal_boyutta_kaydedilir(tmp_path, monkeypatch, model_dosyalari_var):
    # Analiz resmi 1600'e küçülse de harita orijinal boyutta olmalı: arayüz kutuları orijinal koordinatta çiziyor
    import cv2
    monkeypatch.setattr(ais, "ISI_HARITASI", True)
    monkeypatch.setattr(ais, "_gradcam_haritalari", sahte_gradcam)
    sahte_ortam(monkeypatch, yuzler=[(100, 100, 50, 50)],
                olasiliklar={ais.YONTEM_A: [0.2], ais.YONTEM_B: [0.9]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "büyük yüz.png", boyut=(4000, 2000)))
    yol = sonuc["isi_haritasi_yolu"]
    assert sonuc["basarili"] is True
    assert yol is not None
    assert yol.endswith(".jpg")
    resim = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)
    assert resim.shape == (2000, 4000, 3)
    # Harita yüzün kırpma karesinde olmalı (kutu orijinalde [250, 250, 375, 375]), uzak köşe boyanmamalı
    assert not (resim[312, 312] > 240).all()
    assert (resim[1900, 3900] > 240).all()


def test_isi_haritasi_hatasi_analizi_bozmaz(tmp_path, monkeypatch, model_dosyalari_var):
    # Harita üretilemese bile kullanıcı sahtecilik sonucunu görmeli
    def patla(girdiler):
        raise RuntimeError("gradyan hesaplanamadı")
    monkeypatch.setattr(ais, "ISI_HARITASI", True)
    monkeypatch.setattr(ais, "_gradcam_haritalari", patla)
    sahte_ortam(monkeypatch, yuzler=[(10, 10, 50, 50)],
                olasiliklar={ais.YONTEM_A: [0.91], ais.YONTEM_B: [0.74]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png"))
    assert sonuc["basarili"] is True
    assert sonuc["sahte"] is True
    assert sonuc["isi_haritasi_yolu"] is None


def test_isi_haritasi_kapaliyken_uretilmez(tmp_path, monkeypatch, model_dosyalari_var):
    cagrildi = []
    monkeypatch.setattr(ais, "_gradcam_haritalari", lambda g: cagrildi.append(1))
    sahte_ortam(monkeypatch, yuzler=[(10, 10, 50, 50)],
                olasiliklar={ais.YONTEM_A: [0.1], ais.YONTEM_B: [0.1]})
    sonuc = ais.ai_sahtecilik_tespit(resim_olustur(tmp_path / "a.png"))
    assert sonuc["isi_haritasi_yolu"] is None
    assert not cagrildi


def test_haritalari_bindir_resimden_tasan_karede_cokmez():
    # Yüz sol üst köşede: kırpma karesi resmin dışına taşar
    rgb = np.zeros((120, 120, 3), np.uint8)
    bgr = ais._haritalari_bindir(rgb, [(-30, -30, 108)], [np.ones((7, 7), np.float32)])
    assert bgr.shape == (120, 120, 3)
    assert bgr[10, 10].any()
    assert not bgr[110, 110].any()


def test_haritalari_bindir_etkisiz_bolgeyi_boyamaz():
    # Isı 0 olan yerler (JET'te mavi) resmi kapatmamalı: sadece sıcak bölge renklenir
    rgb = np.full((100, 100, 3), 128, np.uint8)
    cam = np.zeros((7, 7), np.float32)
    cam[3, 3] = 1.0
    bgr = ais._haritalari_bindir(rgb, [(0, 0, 100)], [cam])
    assert np.array_equal(bgr[2, 2], rgb[2, 2])        # karenin köşesi: ısı yok, değişmedi
    assert not np.array_equal(bgr[50, 50], rgb[50, 50])  # karenin ortası: ısı var, renklendi


def test_haritalari_bindir_ust_uste_binen_karelerde_cift_boyamaz():
    # Kalabalık fotoğrafta kareler örtüşür: aynı kare iki kez verilse de sonuç bir kezkiyle aynı olmalı
    rgb = np.full((100, 100, 3), 128, np.uint8)
    cam = np.ones((7, 7), np.float32)
    tek = ais._haritalari_bindir(rgb, [(10, 10, 60)], [cam])
    cift = ais._haritalari_bindir(rgb, [(10, 10, 60), (10, 10, 60)], [cam, cam])
    assert np.array_equal(tek, cift)
