from pathlib import Path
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

    # RetinaFace yüz bulamadığında boş sözlük/None döndürür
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

    # Kisi limiti parametresi yas_tahmin'de max_kisi veya kisi_limiti olarak geçiyorsa ona göre uyarla
    sonuc = yt.yas_tahmin(yol, max_kisi=1)
    assert sonuc["basarili"] is True
    assert len(sonuc["kisiler"]) == 1
    assert sonuc["kisiler"][0]["yas"] == 24
    assert sonuc["kisiler"][0]["kutu"] == [20, 30, 120, 140]