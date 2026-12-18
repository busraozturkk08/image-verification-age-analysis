from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pytest

import src.yas_tahmin as yt


def _sahte_resim_olustur(dosya_yolu: Path, genislik: int = 200, yukseklik: int = 200) -> str:
    img = np.full((yukseklik, genislik, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    dosya_yolu.write_bytes(buf.tobytes())
    return str(dosya_yolu)


def test_olmayan_dosya_hata_dondurur():
    sonuc = yt.yas_tahmin("olmayan_resim_12345.jpg")
    assert sonuc["basarili"] is False
    assert sonuc["hata"] is not None
    assert sonuc["kisiler"] == []


def test_yuz_bulunamazsa_bos_liste_doner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yol = _sahte_resim_olustur(tmp_path / "bos.jpg")

    monkeypatch.setattr(yt.RetinaFace, "detect_faces", lambda _bgr: {})

    sonuc = yt.yas_tahmin(yol)
    assert sonuc["basarili"] is True
    assert sonuc["kisiler"] == []


def test_coklu_yuz_ve_kisi_limiti(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yol = _sahte_resim_olustur(tmp_path / "grup.jpg", genislik=400, yukseklik=300)

    sahte_tespitler = {
        "face_1": {"facial_area": [20, 30, 120, 140], "score": 0.99},
        "face_2": {"facial_area": [160, 40, 260, 150], "score": 0.98},
    }
    yas_listesi = iter([24, 38])

    monkeypatch.setattr(yt.RetinaFace, "detect_faces", lambda _bgr: sahte_tespitler)
    monkeypatch.setattr(yt, "_mivolo_yas_tahmin_et", lambda _rgb_yuz: next(yas_listesi))

    sonuc = yt.yas_tahmin(yol, max_kisi=1)
    assert sonuc["basarili"] is True
    assert len(sonuc["kisiler"]) == 1
    assert sonuc["kisiler"][0]["yas"] == 24
    assert sonuc["kisiler"][0]["kutu"] == [20, 30, 120, 140]


def test_bozuk_dosya_ve_gif_yukleme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bozuk = tmp_path / "bozuk.jpg"
    bozuk.write_bytes(b"gecersiz icerik")
    assert yt._goruntu_yukle(bozuk) is None

    gif_yolu = tmp_path / "anim.gif"
    from PIL import Image

    Image.new("RGB", (64, 64), (10, 20, 30)).save(gif_yolu)
    monkeypatch.setattr(yt.RetinaFace, "detect_faces", lambda _bgr: {})

    sonuc = yt.yas_tahmin(gif_yolu)
    assert sonuc["basarili"] is True
    assert sonuc["kisiler"] == []


def test_gecersiz_ve_kucuk_tespitler_filtrelenir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yol = _sahte_resim_olustur(tmp_path / "filtre.jpg", genislik=800, yukseklik=600)

    sahte_tespitler = {
        "gecersiz": "kayit_degil",
        "dusuk_skor": {"facial_area": [10, 10, 100, 100], "score": 0.0},
        "eksik_kutu": {"facial_area": [10, 10], "score": 0.9},
        "kucuk_kenar": {"facial_area": [10, 10, 25, 25], "score": 0.9},
        "kucuk_alan": {"facial_area": [10, 10, 38, 38], "score": 0.9},
    }

    monkeypatch.setattr(yt.RetinaFace, "detect_faces", lambda _bgr: sahte_tespitler)
    monkeypatch.setattr(yt, "_referans_kisi_sayisi_al", lambda _yol: None)

    sonuc = yt.yas_tahmin(yol)
    assert sonuc["basarili"] is True
    assert sonuc["kisiler"] == []


def test_referans_kisi_sayisi_sifir_ve_istisna(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yol = _sahte_resim_olustur(tmp_path / "kisi.jpg")

    monkeypatch.setattr(yt, "_referans_kisi_sayisi_al", lambda _yol: 0)
    sonuc_sifir = yt.yas_tahmin(yol)
    assert sonuc_sifir == {"basarili": True, "hata": None, "kisiler": []}

    monkeypatch.setattr(yt, "_referans_kisi_sayisi_al", lambda _yol: None)
    monkeypatch.setattr(yt.RetinaFace, "detect_faces", lambda _bgr: (_ for _ in ()).throw(RuntimeError("model hatasi")))
    sonuc_hata = yt.yas_tahmin(yol)
    assert sonuc_hata["basarili"] is False
    assert "model hatasi" in sonuc_hata["hata"]


def test_mivolo_yas_tahmin_et_ve_yukle_onbellek(monkeypatch: pytest.MonkeyPatch):
    class _SahteTensor:
        def __init__(self, val: float):
            self.val = val

        def to(self, *_args, **_kwargs):
            return self

        def squeeze(self):
            return self

        def item(self):
            return self.val

    class _SahteModel:
        def __init__(self):
            self.dtype = "float32"

        def float(self):
            return self

        def to(self, *_args, **_kwargs):
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([SimpleNamespace(dtype=None)])

        def __call__(self, **_kwargs):
            return SimpleNamespace(age_output=_SahteTensor(-3.4))

    monkeypatch.setattr(yt, "_MIVOLO_PROCESSOR", None)
    monkeypatch.setattr(yt, "_MIVOLO_MODEL", None)
    monkeypatch.setattr(yt, "_MIVOLO_CIHAZ", "cpu")
    monkeypatch.setattr(yt.AutoImageProcessor, "from_pretrained", lambda *_a, **_kw: (lambda imgs: {"pixel_values": _SahteTensor(0.0)}))
    monkeypatch.setattr(yt.AutoModelForImageClassification, "from_pretrained", lambda *_a, **_kw: _SahteModel())

    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    assert yt._mivolo_yas_tahmin_et(rgb) == 0
