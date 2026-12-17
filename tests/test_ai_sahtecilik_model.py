"""
US3 (ai_sahtecilik) model çekirdeği testleri - white box.

test_ai_sahtecilik.py modelleri ve yüz dedektörünü taklit ediyor (mock); bu dosya ise
GERÇEK Keras katmanlarını çalıştırır. Gerçek ağırlıklar (.h5, 227 MB) GEREKMEZ:
modeller rastgele ağırlıkla kurulur, geçici dosyaya kaydedilir ve _modelleri_yukle()
ile oradan geri yüklenir.

Burada modelin DOĞRULUĞU (sahteyi bulup bulmadığı) sınanmaz; o, eğitim defterindeki test
seti ve regresyon/oracle kontrolleriyle ölçülür. Burada sınanan:
  - mimari: giriş/çıkış boyutu, Grad-CAM katmanının varlığı
  - yükleme: ağırlıkların doğru dosyadan doğru modele yüklenmesi, bir kez yüklenmesi
  - tahmin: her yüz için 0-1 arası bir olasılık, aynı girdiye aynı çıktı
  - Grad-CAM (oracle): ayrı yoldan hesaplanan olasılık ana modelinkiyle AYNI olmalı
  - yüz dedektörü sarmalayıcısı: güven / boyut filtresi, BGR dönüşümü (DeepFace taklit edilir)
"""
import sys
import types

import numpy as np
import pytest
from PIL import Image

from src import ai_sahtecilik as ais

keras = pytest.importorskip("keras")
tf = pytest.importorskip("tensorflow")


# ---------------- Ortak hazırlık ----------------
@pytest.fixture(scope="module")
def girdiler():
    """Üç 'yüz' (0-255 ölçeğinde, modelin gerçek girdisi gibi): siyah, beyaz, rastgele gürültü."""
    boyut = (ais.GIRIS_BOYUTU, ais.GIRIS_BOYUTU, 3)
    gurultu = np.random.default_rng(0).integers(0, 256, boyut)
    return np.stack([np.zeros(boyut), np.full(boyut, 255.0), gurultu]).astype(np.float32)


def _kafayi_ayarla(model, girdiler):
    """
    Rastgele ağırlıklı ağın özellikleri girdiden girdiye çok az değişir; son katman olduğu gibi
    bırakılırsa her yüze ~0.5 der ve olasılık karşılaştırması anlamsızlaşır (0.5 == 0.5).
    Son katman (Dense) siyah ile beyaz girdiyi ayıracak şekilde ayarlanır:
    siyah ~0.88, beyaz ~0.12 (logit farkı 4). Önceki katmanlar rastgele kalır.
    """
    ozellik = keras.Model(model.inputs, model.layers[-2].output).predict(girdiler[:2], verbose=0)
    yon = (ozellik[0] - ozellik[1]).astype(np.float64)
    cekirdek = yon / np.dot(yon, yon) * 4.0
    sapma = -np.dot(cekirdek, ozellik.mean(axis=0))
    model.layers[-1].set_weights([cekirdek[:, None].astype(np.float32), np.array([sapma], np.float32)])


@pytest.fixture(scope="module")
def rastgele_modeller(tmp_path_factory, girdiler):
    """
    İki modeli sabit tohumlu rastgele ağırlıkla kurar, son katmanı ayarlar ve geçici .h5 dosyalarına
    kaydeder. Testler bu dosyaları _modelleri_yukle() ile, uygulamadaki yoldan yükler.
    Modül bitince modül değişkenleri (_modeller, _gradcam, ağırlık yolları) eski haline döner.
    """
    klasor = tmp_path_factory.mktemp("agirliklar")
    keras.utils.set_random_seed(42)
    a, b = ais._rgb_cnn_kur(keras), ais._xception_kur(keras)
    for model in (a, b):
        _kafayi_ayarla(model, girdiler)
    a_yol, b_yol = klasor / "a.weights.h5", klasor / "b.weights.h5"
    a.save_weights(str(a_yol))
    b.save_weights(str(b_yol))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ais, "A_AGIRLIK", a_yol)
        mp.setattr(ais, "B_AGIRLIK", b_yol)
        mp.setattr(ais, "_modeller", None)
        mp.setattr(ais, "_gradcam", None)
        yield {ais.YONTEM_A: a, ais.YONTEM_B: b}


# ---------------- Mimari ----------------
def test_model_mimarileri_giris_cikis_boyutu_dogru(rastgele_modeller):
    for model in rastgele_modeller.values():
        assert model.input_shape == (None, ais.GIRIS_BOYUTU, ais.GIRIS_BOYUTU, 3)
        assert model.output_shape == (None, 1)


def test_xception_gradcam_katmanini_iceriyor(rastgele_modeller):
    # Katman adı yanlış yazılırsa Grad-CAM sessizce None döner; burada açıkça yakalanır
    taban = next(k for k in rastgele_modeller[ais.YONTEM_B].layers if isinstance(k, keras.Model))
    assert taban.get_layer(ais.GRADCAM_KATMANI).output.shape[1:] == (7, 7, 2048)


# ---------------- Yükleme ----------------
def test_agirliklar_dogru_dosyadan_dogru_modele_yuklenir(rastgele_modeller):
    yuklu = ais._modelleri_yukle()
    assert set(yuklu) == {ais.YONTEM_A, ais.YONTEM_B}
    for ad, kaynak in rastgele_modeller.items():
        assert yuklu[ad] is not kaynak   # dosyadan yeniden kuruldu, kaynağın kendisi değil
        for yuklenen, kaydedilen in zip(yuklu[ad].get_weights(), kaynak.get_weights()):
            np.testing.assert_array_equal(yuklenen, kaydedilen)


def test_modeller_bir_kez_yuklenir(rastgele_modeller):
    # 227 MB'lık model her resimde yeniden yüklenseydi her analiz saniyeler sürerdi
    assert ais._modelleri_yukle() is ais._modelleri_yukle()


# ---------------- Tahmin ----------------
def test_tahmin_her_yuz_icin_0_1_arasi_olasilik_dondurur(rastgele_modeller, girdiler):
    tahmin = ais._tahmin_et(girdiler)
    assert set(tahmin) == {ais.YONTEM_A, ais.YONTEM_B}
    for degerler in tahmin.values():
        assert len(degerler) == len(girdiler)
        assert all(isinstance(p, float) for p in degerler)
        assert all(0.0 <= p <= 1.0 for p in degerler)


def test_tahmin_deterministik(rastgele_modeller, girdiler):
    # Dropout tahminde kapalı olmalı: aynı yüz iki kez analiz edilince aynı sonuç
    ilk = ais._tahmin_et(girdiler)
    ikinci = ais._tahmin_et(girdiler)
    assert ilk == ikinci


# ---------------- Grad-CAM ----------------
def test_gradcam_olasiligi_ana_modelle_ayni(rastgele_modeller, girdiler):
    # Test kâhini (oracle): harita, kararı veren modelin AYNISINDAN gelmeli.
    # Bir katman atlansa, ön işleme (Rescaling) farklı olsa veya yanlış model kullanılsa sayılar ayrışırdı.
    _, olasiliklar = ais._gradcam_haritalari(girdiler)
    ana = ais._tahmin_et(girdiler)[ais.YONTEM_B]
    assert max(ana) - min(ana) > 0.5   # karşılaştırma anlamlı olsun: olasılıklar birbirinden farklı
    assert olasiliklar == pytest.approx(ana, abs=1e-4)


def test_gradcam_haritalari_7x7_ve_0_1_arasi(rastgele_modeller, girdiler, monkeypatch):
    # Harita = relu(kanal toplamı); en sıcak bölge 1'e ölçeklenir, hiçbir bölge katkı vermiyorsa
    # harita sıfır kalır (0/0 ile NaN üretmemeli). İki durumu da görmek için aynı ağ, ters yönde
    # karar veren bir kafayla da çalıştırılır: gradyanın işareti dönünce sıfır olan harita dolar.
    haritalar, _ = ais._gradcam_haritalari(girdiler)

    olcek, ic, kafa = ais._gradcam_kur()
    ters = keras.layers.Dense(1, activation="sigmoid")
    ters.build((None, kafa.get_weights()[0].shape[0]))
    ters.set_weights([-w for w in kafa.get_weights()])
    monkeypatch.setattr(ais, "_gradcam", (olcek, ic, ters))
    ters_haritalar, _ = ais._gradcam_haritalari(girdiler)

    for cam, ters_cam in zip(haritalar, ters_haritalar):
        for harita in (cam, ters_cam):
            assert harita.shape == (7, 7)
            assert not np.isnan(harita).any()
            assert harita.min() >= 0.0
            assert harita.max() in (pytest.approx(0.0), pytest.approx(1.0))
        assert max(cam.max(), ters_cam.max()) == pytest.approx(1.0)   # en az biri ölçeklenmiş


def test_gradcam_yardimci_modeli_bir_kez_kurulur(rastgele_modeller):
    assert ais._gradcam_kur() is ais._gradcam_kur()


def test_uctan_uca_gercek_katmanlarla(rastgele_modeller, tmp_path, monkeypatch):
    # Yalnızca yüz dedektörü taklit edilir; kırpma, iki model, karar ve ısı haritası gerçek kodla çalışır
    import cv2
    monkeypatch.setattr(ais, "ISI_HARITASI", True)
    monkeypatch.setattr(ais, "CIKTI_KLASORU", tmp_path / "cikti")
    monkeypatch.setattr(ais, "_yuzleri_bul", lambda rgb: [(100, 60, 80, 80)])
    yol = tmp_path / "yuz.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)).save(yol)

    sonuc = ais.ai_sahtecilik_tespit(str(yol))

    assert sonuc["basarili"] is True, sonuc["hata"]
    assert [s["yontem"] for s in sonuc["sonuclar"]] == [ais.YONTEM_A, ais.YONTEM_B]
    beklenen = round(sum(s["sahte_olasiligi"] for s in sonuc["sonuclar"]) / 2, 4)
    assert sonuc["ortalama"] == pytest.approx(beklenen, abs=1e-4)
    assert sonuc["sahte"] == (sonuc["ortalama"] >= ais.ESIK)
    harita = cv2.imdecode(np.fromfile(sonuc["isi_haritasi_yolu"], np.uint8), cv2.IMREAD_COLOR)
    assert harita.shape == (240, 320, 3)


# ---------------- Yüz dedektörü sarmalayıcısı (DeepFace taklit) ----------------
def sahte_deepface(monkeypatch, kayitlar):
    """'deepface' paketini, verilen kayıtları döndüren sahte bir modülle değiştirir; çağrıyı kaydeder."""
    cagri = {}

    class DeepFace:
        @staticmethod
        def extract_faces(img_path, **ayarlar):
            cagri["resim"], cagri["ayarlar"] = img_path, ayarlar
            return kayitlar

    modul = types.ModuleType("deepface")
    modul.DeepFace = DeepFace
    monkeypatch.setitem(sys.modules, "deepface", modul)
    return cagri


def yuz_kaydi(guven, x, y, w, h):
    return {"confidence": guven, "facial_area": {"x": x, "y": y, "w": w, "h": h}}


def test_yuzleri_bul_guvensiz_ve_kucuk_yuzleri_eler(monkeypatch):
    sahte_deepface(monkeypatch, [
        yuz_kaydi(0.99, 10, 20, 60, 70),    # geçerli
        yuz_kaydi(0.50, 100, 20, 60, 70),   # güven düşük
        yuz_kaydi(0.99, 200, 20, 30, 30),   # MIN_YUZ_KENARI'ndan küçük
        yuz_kaydi(None, 0, 0, 300, 200),    # yüz yokken DeepFace'in döndürdüğü "tüm resim"
    ])
    assert ais._yuzleri_bul(np.zeros((200, 300, 3), np.uint8)) == [(10, 20, 60, 70)]


def test_yuzleri_bul_dedektore_bgr_ve_dogru_ayarlari_verir(monkeypatch):
    cagri = sahte_deepface(monkeypatch, [])
    rgb = np.zeros((50, 50, 3), np.uint8)
    rgb[..., 0] = 255   # kırmızı
    ais._yuzleri_bul(rgb)
    assert cagri["resim"][0, 0].tolist() == [0, 0, 255]   # OpenCV/DeepFace BGR bekler
    assert cagri["ayarlar"]["detector_backend"] == ais.YUZ_DEDEKTORU
    assert cagri["ayarlar"]["enforce_detection"] is False


# ---------------- Kalan kenar durumları ----------------
def test_cok_kucuk_resim_analiz_edilmez(tmp_path, monkeypatch):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    monkeypatch.setattr(ais, "A_AGIRLIK", a)
    monkeypatch.setattr(ais, "B_AGIRLIK", b)
    yol = tmp_path / "kucuk.png"
    Image.new("RGB", (30, 30)).save(yol)
    assert ais._resmi_yukle(str(yol)) is None
    sonuc = ais.ai_sahtecilik_tespit(str(yol))
    assert sonuc["basarili"] is False
    assert "çok küçük" in sonuc["hata"]


def test_haritalari_bindir_gecersiz_ve_tamamen_disaridaki_kareyi_atlar():
    rgb = np.full((100, 100, 3), 128, np.uint8)
    cam = np.ones((7, 7), np.float32)
    bgr = ais._haritalari_bindir(rgb, [(10, 10, 0), (200, 200, 50)], [cam, cam])
    assert np.array_equal(bgr, rgb[:, :, ::-1])


def test_harita_kodlanamazsa_hata_verir(tmp_path, monkeypatch):
    import cv2
    monkeypatch.setattr(ais, "CIKTI_KLASORU", tmp_path)
    monkeypatch.setattr(cv2, "imencode", lambda *a, **k: (False, None))
    with pytest.raises(ValueError):
        ais._haritayi_kaydet(np.zeros((10, 10, 3), np.uint8), "a.png")
