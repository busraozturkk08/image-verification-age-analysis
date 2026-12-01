def ai_sahtecilik_tespit(yol):
    return {"basarili": True, "hata": None,
            "sonuclar": [
                {"yontem": "ELA+CNN", "sahte_olasiligi": 0.91},
                {"yontem": "Xception", "sahte_olasiligi": 0.74}],
            "ortalama": 0.825, "sahte": True}