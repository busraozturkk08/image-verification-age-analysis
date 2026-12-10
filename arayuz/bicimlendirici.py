"""
Analiz sonuçlarını kartlarda gösterilecek metne ve duruma çevirir.
Tkinter kullanmaz, bu yüzden tek başına test edilebilir.

Her "yazi" fonksiyonu (metin, durum) döndürür.
durum: "temiz" | "supheli" | "bilgi" | "hata"
"""


def ai_etiketi_yazi(s):
    if s["etiket_var"]:
        satirlar = [f"AI etiketi bulundu: {s['kaynak']}"]
        satirlar += [f"• {alan}" for alan in s["bulunan_alanlar"]]
        return "\n".join(satirlar), "supheli"
    return ("AI etiketi bulunamadı\n(Metadata silinmiş olabilir, bu tek başına "
            "resmin gerçek olduğunu göstermez)"), "temiz"


def kopyala_yapistir_yazi(s):
    if s["sahte"]:
        return f"Kopyalanmış bölge bulundu\nGüven: %{s['guven'] * 100:.0f}", "supheli"
    return "Kopyala-yapıştır izi bulunamadı", "temiz"


def ai_sahtecilik_yazi(s):
    satirlar = [f"{r['yontem']}: %{r['sahte_olasiligi'] * 100:.0f} sahte"
                for r in s["sonuclar"]]
    satirlar.append("Karar: SAHTE" if s["sahte"] else "Karar: GERÇEK")
    return "\n".join(satirlar), ("supheli" if s["sahte"] else "temiz")


def kisi_say_yazi(s):
    if s["kisi_sayisi"] == 0:
        return "Görselde kişi bulunamadı", "bilgi"
    return f"{s['kisi_sayisi']} kişi tespit edildi", "bilgi"


def yas_tahmin_yazi(s):
    if not s["kisiler"]:
        return "Yüz bulunamadı", "bilgi"
    metin = "\n".join(f"Kişi {i}: {k['yas']} yaş"
                      for i, k in enumerate(s["kisiler"], 1))
    return metin, "bilgi"


YAZICILAR = {
    "ai_etiketi": ai_etiketi_yazi,
    "kopyala_yapistir": kopyala_yapistir_yazi,
    "ai_sahtecilik": ai_sahtecilik_yazi,
    "kisi_say": kisi_say_yazi,
    "yas_tahmin": yas_tahmin_yazi,
}


def yuz_bulunamadi_mi(sonuc):
    """
    Analiz, görselde yüz olmadığı için yapılamadıysa True döner.
    Bu bir program hatası değil, normal bir durumdur (örn. manzara, kedi resmi);
    kullanıcıya kırmızı HATA yerine mavi BİLGİ olarak gösterilir.
    """
    return (not sonuc.get("basarili")
            and "yüz bulunamadı" in str(sonuc.get("hata") or "").lower())


def karta_yazi(anahtar, sonuc):
    """(metin, durum) döndürür. Asla hata fırlatmaz."""
    if yuz_bulunamadi_mi(sonuc):
        return "Görselde yüz bulunamadı, bu analiz yapılamadı", "bilgi"
    if not sonuc.get("basarili"):
        return f"Hata: {sonuc.get('hata') or 'Bilinmeyen hata'}", "hata"
    try:
        return YAZICILAR[anahtar](sonuc)
    except Exception as e:
        return f"Sonuç gösterilemedi: {e}", "hata"


def genel_karar(sonuclar):
    """
    Tüm sonuçlara bakıp tek bir karar verir.
    sonuclar: {anahtar: sonuc_sozlugu}
    Dönüş: (metin, durum)
    """
    sebepler = []
    if sonuclar.get("ai_etiketi", {}).get("etiket_var"):
        sebepler.append("AI etiketi")
    if sonuclar.get("kopyala_yapistir", {}).get("sahte"):
        sebepler.append("kopyala-yapıştır")
    if sonuclar.get("ai_sahtecilik", {}).get("sahte"):
        sebepler.append("AI sahtecilik modeli")

    if sebepler:
        return "Görsel şüpheli\nSebep: " + ", ".join(sebepler), "supheli"

    sahtecilik_analizleri = ["ai_etiketi", "kopyala_yapistir", "ai_sahtecilik"]
    # Yüz olmayan görselde AI yüz analizi zaten uygulanamaz; "yapılamadı" sayılmaz
    sahtecilik_analizleri = [a for a in sahtecilik_analizleri
                             if not yuz_bulunamadi_mi(sonuclar.get(a, {}))]
    yapilan = [a for a in sahtecilik_analizleri if sonuclar.get(a, {}).get("basarili")]
    if not yapilan:
        return "Sahtecilik analizi yapılamadı", "hata"
    if len(yapilan) < len(sahtecilik_analizleri):
        return "Şüpheli bulgu yok\n(bazı analizler yapılamadı)", "bilgi"
    return "Belirgin bir sahtecilik bulunamadı", "temiz"


def kutulari_topla(sonuclar):
    """
    Resmin üzerine çizilecek kutuları toplar.
    Kutu formatı: [x1, y1, x2, y2] (sol üst ve sağ alt köşe, piksel)
    Dönüş: [(kutu, etiket), ...]
    Yaş tahmini varsa onun kutuları (yaşla birlikte), yoksa kişi sayma kutuları kullanılır.
    """
    yas = sonuclar.get("yas_tahmin", {})
    if yas.get("basarili") and yas.get("kisiler"):
        return [(k["kutu"], f"Kişi {i} · {k['yas']} yaş")
                for i, k in enumerate(yas["kisiler"], 1) if k.get("kutu")]

    kisi = sonuclar.get("kisi_say", {})
    if kisi.get("basarili"):
        return [(kutu, f"Kişi {i}") for i, kutu in enumerate(kisi.get("kutular", []), 1)]
    return []