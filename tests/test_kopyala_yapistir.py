from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src import kopyala_yapistir as ky

ANAHTARLAR = {"basarili", "hata", "sahte", "guven",
              "eslesen_nokta_sayisi", "isaretli_resim_yolu"}


# ---------------- Yardımcılar ----------------
def doku_resmi(tohum=1, genislik=640, yukseklik=480):
    rng = np.random.default_rng(tohum)
    kucuk = rng.integers(0, 256, (yukseklik // 8, genislik // 8, 3), dtype=np.uint8)
    return cv2.resize(kucuk, (genislik, yukseklik), interpolation=cv2.INTER_CUBIC)


def resmi_kaydet(yol, img):
    """cv2.imwrite Türkçe yollarda sorun çıkardığı için imencode kullanılır."""
    uzanti = yol.suffix
    ok, tampon = cv2.imencode(uzanti, img)
    assert ok
    tampon.tofile(str(yol))
    return str(yol)


def sahte_resim_yap(img):
    """Resmin sol üst parçasını sağ alta kopyalar (copy-move sahteciliği)."""
    sahte = img.copy()
    sahte[300:420, 400:560] = img[40:160, 50:210]
    return sahte


# ---------------- _hata ----------------
def test_hata_sozlugu_tum_anahtarlari_icerir():
    sonuc = ky._hata("deneme")
    assert set(sonuc) == ANAHTARLAR
    assert sonuc["basarili"] is False
    assert sonuc["hata"] == "deneme"
    assert sonuc["sahte"] is False
    assert sonuc["isaretli_resim_yolu"] is None


# ---------------- _resmi_yukle ----------------
def test_resmi_yukle_gecerli_png_okunur(tmp_path):
    yol = resmi_kaydet(tmp_path / "a.png", doku_resmi())
    img = ky._resmi_yukle(yol)
    assert img is not None
    assert img.shape == (480, 640, 3)


def test_resmi_yukle_turkce_karakterli_yolda_calisir(tmp_path):
    klasor = tmp_path / "Masaüstü" / "Büşra"
    klasor.mkdir(parents=True)
    yol = resmi_kaydet(klasor / "fotoğraf.png", doku_resmi())
    assert ky._resmi_yukle(yol) is not None


def test_resmi_yukle_olmayan_dosya_none_doner(tmp_path):
    assert ky._resmi_yukle(str(tmp_path / "yok.png")) is None


def test_resmi_yukle_bos_dosya_none_doner(tmp_path):
    yol = tmp_path / "bos.png"
    yol.write_bytes(b"")
    assert ky._resmi_yukle(str(yol)) is None


def test_resmi_yukle_resim_olmayan_dosya_none_doner(tmp_path):
    yol = tmp_path / "sahte.jpg"
    yol.write_bytes(b"merhaba dunya" * 50)
    assert ky._resmi_yukle(str(yol)) is None


def test_resmi_yukle_gif_okunur(tmp_path):
    yol = tmp_path / "a.gif"
    Image.new("RGB", (80, 60), "red").save(yol, "GIF")
    img = ky._resmi_yukle(str(yol))
    assert img is not None
    assert img.shape[:2] == (60, 80)


# ---------------- _kucult ----------------
def test_kucult_kucuk_resme_dokunmaz():
    img = doku_resmi(genislik=300, yukseklik=200)
    yeni, olcek = ky._kucult(img)
    assert olcek == 1.0
    assert yeni.shape == img.shape


def test_kucult_buyuk_resmi_kucultur():
    img = np.zeros((1000, 3200, 3), dtype=np.uint8)
    yeni, olcek = ky._kucult(img, maks_kenar=1600)
    assert olcek == 0.5
    assert max(yeni.shape[:2]) == 1600
    assert yeni.shape[0] == 500


# ---------------- _tekillestir ----------------
def test_tekillestir_ters_cifti_tek_sayar():
    ciftler = [((10.0, 20.0), (100.0, 200.0)), ((100.0, 200.0), (10.0, 20.0))]
    assert len(ky._tekillestir(ciftler)) == 1


def test_tekillestir_farkli_ciftleri_korur():
    ciftler = [((1, 1), (50, 50)), ((2, 2), (60, 60))]
    assert len(ky._tekillestir(ciftler)) == 2


# ---------------- _kendi_icinde_esle ----------------
def test_esle_tanimlayici_yoksa_bos_liste_doner():
    assert ky._kendi_icinde_esle([], None, 10) == []


def test_esle_cok_az_nokta_varsa_bos_liste_doner():
    noktalar = [cv2.KeyPoint(1, 1, 1), cv2.KeyPoint(2, 2, 1)]
    tanimlayici = np.zeros((2, 32), dtype=np.uint8)
    assert ky._kendi_icinde_esle(noktalar, tanimlayici, 10) == []


def test_esle_temiz_resimde_eslesme_bulunmaz():
    noktalar, tanimlayici = ky._ozellik_cikar(doku_resmi())
    assert ky._kendi_icinde_esle(noktalar, tanimlayici, 30) == []


def test_esle_kopyalanmis_bolgede_eslesme_bulunur():
    sahte = sahte_resim_yap(doku_resmi())
    noktalar, tanimlayici = ky._ozellik_cikar(sahte)
    ciftler = ky._kendi_icinde_esle(noktalar, tanimlayici, 30)
    assert len(ciftler) > 10


# ---------------- _tutarli_ciftleri_sec (RANSAC) ----------------
def test_tutarli_secim_az_cift_varsa_bos_doner():
    assert ky._tutarli_ciftleri_sec([((1, 1), (50, 50)), ((2, 2), (60, 60))]) == []


def test_tutarli_secim_ayni_kaymaya_uyanlari_tutar_digerlerini_eler():
    rng = np.random.default_rng(0)
    kaynaklar = rng.uniform(20, 200, (12, 2))
    tutarli = [((float(x), float(y)), (float(x + 150), float(y + 60))) for x, y in kaynaklar]
    # Aynı kaymaya uymayan, rastgele 3 yanlış eşleşme
    gurultu = [((30.0, 40.0), (400.0, 10.0)),
               ((90.0, 120.0), (20.0, 380.0)),
               ((180.0, 60.0), (300.0, 300.0))]
    secilen = ky._tutarli_ciftleri_sec(tutarli + gurultu)
    assert len(secilen) == 12
    for g in gurultu:
        assert g not in secilen


# ---------------- _guven_hesapla / _sahte_mi ----------------
def test_guven_sifir_ve_negatif_icin_sifirdir():
    assert ky._guven_hesapla(0) == 0.0
    assert ky._guven_hesapla(-5) == 0.0


def test_guven_orantili_artar_ve_bire_sinirlanir():
    assert ky._guven_hesapla(ky.GUVEN_TAM_PUAN / 2) == 0.5
    assert ky._guven_hesapla(ky.GUVEN_TAM_PUAN) == 1.0
    assert ky._guven_hesapla(ky.GUVEN_TAM_PUAN * 10) == 1.0


def test_sahte_mi_esik_siniri():
    assert ky._sahte_mi(ky.MIN_TUTARLI_ESLESME - 1) is False
    assert ky._sahte_mi(ky.MIN_TUTARLI_ESLESME) is True


# ---------------- _isaretle ----------------
def test_isaretle_orijinali_bozmaz_ve_cizim_yapar():
    img = doku_resmi()
    orijinal = img.copy()
    ciftler = [((60.0, 60.0), (420.0, 320.0)), ((100.0, 80.0), (460.0, 340.0))]
    sonuc = ky._isaretle(img, ciftler, olcek=1.0)
    assert sonuc.shape == img.shape
    assert np.array_equal(img, orijinal)          # orijinal değişmedi
    assert not np.array_equal(sonuc, img)         # çizim yapıldı


def test_isaretle_olcek_koordinatlari_orijinale_cevirir():
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    # Küçültülmüş resimde (10,10)-(50,50) ve olcek 0.5 -> orijinalde (20,20)-(100,100)
    ciftler = [((10.0, 10.0), (50.0, 50.0))]
    sonuc = ky._isaretle(img, ciftler, olcek=0.5)
    assert sonuc[100, 100].any()    # uç nokta orijinal ölçekte (100,100)'e çizildi
    assert not sonuc[10, 10].any()  # ölçeksiz konum (10,10) boş kalmalı


# ---------------- _kaydet ----------------
def test_kaydet_turkce_yola_yazar(tmp_path, monkeypatch):
    hedef = tmp_path / "çıktı klasörü"
    monkeypatch.setattr(ky, "CIKTI_KLASORU", hedef)
    yol = ky._kaydet(doku_resmi(), "C:/Masaüstü/şüpheli_görsel.jpg")
    assert Path(yol).is_file()
    assert Path(yol).parent == hedef
    assert "şüpheli_görsel" in Path(yol).name


# ---------------- kopyala_yapistir_tespit (ana fonksiyon) ----------------
def test_ana_olmayan_dosya_hata_dondurur(tmp_path):
    sonuc = ky.kopyala_yapistir_tespit(str(tmp_path / "yok.png"))
    assert set(sonuc) == ANAHTARLAR
    assert sonuc["basarili"] is False
    assert sonuc["hata"]


def test_ana_bos_ve_none_yol_hata_dondurur():
    for yol in (None, ""):
        sonuc = ky.kopyala_yapistir_tespit(yol)
        assert sonuc["basarili"] is False
        assert set(sonuc) == ANAHTARLAR


def test_ana_cok_kucuk_resim_reddedilir(tmp_path):
    yol = tmp_path / "kucuk.png"
    Image.new("RGB", (30, 30), "red").save(yol)
    sonuc = ky.kopyala_yapistir_tespit(str(yol))
    assert sonuc["basarili"] is False
    assert "küçük" in sonuc["hata"]


def test_ana_duz_resimde_nokta_olmaz_ve_cokmez(tmp_path):
    yol = tmp_path / "beyaz.png"
    Image.new("RGB", (400, 400), "white").save(yol)
    sonuc = ky.kopyala_yapistir_tespit(str(yol))
    assert sonuc["basarili"] is True
    assert sonuc["sahte"] is False
    assert sonuc["eslesen_nokta_sayisi"] == 0
    assert sonuc["isaretli_resim_yolu"] is None


def test_ana_temiz_resim_sahte_degildir(tmp_path):
    yol = resmi_kaydet(tmp_path / "temiz.png", doku_resmi())
    sonuc = ky.kopyala_yapistir_tespit(yol)
    assert sonuc["basarili"] is True
    assert sonuc["sahte"] is False
    assert sonuc["guven"] == 0.0
    assert sonuc["isaretli_resim_yolu"] is None


def test_ana_kopyalanmis_resim_sahte_bulunur_ve_isaretlenir(tmp_path, monkeypatch):
    monkeypatch.setattr(ky, "CIKTI_KLASORU", tmp_path / "cikti")
    yol = resmi_kaydet(tmp_path / "sahte.png", sahte_resim_yap(doku_resmi()))
    sonuc = ky.kopyala_yapistir_tespit(yol)
    assert set(sonuc) == ANAHTARLAR
    assert sonuc["basarili"] is True
    assert sonuc["sahte"] is True
    assert 0.0 < sonuc["guven"] <= 1.0
    assert sonuc["eslesen_nokta_sayisi"] >= ky.MIN_TUTARLI_ESLESME
    assert sonuc["isaretli_resim_yolu"] is not None
    isaretli = ky._resmi_yukle(sonuc["isaretli_resim_yolu"])
    assert isaretli is not None and isaretli.shape == (480, 640, 3)


def test_ana_turkce_yolda_sahte_resim_bulunur(tmp_path, monkeypatch):
    monkeypatch.setattr(ky, "CIKTI_KLASORU", tmp_path / "cikti")
    klasor = tmp_path / "Masaüstü" / "Büşra"
    klasor.mkdir(parents=True)
    yol = resmi_kaydet(klasor / "şüpheli_görsel.png", sahte_resim_yap(doku_resmi()))
    assert ky.kopyala_yapistir_tespit(yol)["sahte"] is True


def test_ana_beklenmeyen_hata_yakalanir_ve_cokmez(tmp_path, monkeypatch):
    def patlayan(_img):
        raise RuntimeError("beklenmeyen hata")
    monkeypatch.setattr(ky, "_ozellik_cikar", patlayan)
    yol = resmi_kaydet(tmp_path / "a.png", doku_resmi())
    sonuc = ky.kopyala_yapistir_tespit(yol)     # hata fırlatmamalı
    assert sonuc["basarili"] is False
    assert "beklenmeyen hata" in sonuc["hata"]
    assert set(sonuc) == ANAHTARLAR