"""Analiz sonuçlarını kartlarda gösterilecek metne çevirir (Tkinter kullanmaz)."""


def ai_etiketi_yazi(s):
    if s["etiket_var"]:
        satirlar = [f"AI etiketi bulundu: {s['kaynak']}"]
        satirlar += [f"• {alan}" for alan in s["bulunan_alanlar"]]
        return "\n".join(satirlar)
    return "AI etiketi bulunamadı\n(Metadata silinmiş olabilir, bu tek başına resmin gerçek olduğunu göstermez)"


def kopyala_yapistir_yazi(s):
    if s["sahte"]:
        return f"Kopyalanmış bölge bulundu\nGüven: %{s['guven'] * 100:.0f}"
    return "Kopyala-yapıştır izi bulunamadı"


def ai_sahtecilik_yazi(s):
    satirlar = [f"{r['yontem']}: %{r['sahte_olasiligi'] * 100:.0f} sahte"
                for r in s["sonuclar"]]
    satirlar.append("Karar: SAHTE" if s["sahte"] else "Karar: GERÇEK")
    return "\n".join(satirlar)


def kisi_say_yazi(s):
    return f"{s['kisi_sayisi']} kişi tespit edildi"


def yas_tahmin_yazi(s):
    if not s["kisiler"]:
        return "Yüz bulunamadı"
    return "\n".join(f"Kişi {i}: {k['yas']} yaş"
                     for i, k in enumerate(s["kisiler"], 1))


YAZICILAR = {
    "ai_etiketi": ai_etiketi_yazi,
    "kopyala_yapistir": kopyala_yapistir_yazi,
    "ai_sahtecilik": ai_sahtecilik_yazi,
    "kisi_say": kisi_say_yazi,
    "yas_tahmin": yas_tahmin_yazi,
}


def karta_yazi(anahtar, sonuc):
    """(metin, durum) döndürür. durum: 'tamam' veya 'hata'. Asla hata fırlatmaz."""
    if not sonuc.get("basarili"):
        return f"Hata: {sonuc.get('hata') or 'Bilinmeyen hata'}", "hata"
    try:
        return YAZICILAR[anahtar](sonuc), "tamam"
    except Exception as e:
        return f"Sonuç gösterilemedi: {e}", "hata"