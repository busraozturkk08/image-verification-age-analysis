"""
Arayüzün renkleri ve yazı tipleri.

Bir rengi değiştirmek istersen SADECE bu dosyayı değiştirmen yeterli.
Renkler (açık tema, koyu tema) çifti olarak yazılır; CustomTkinter
seçili temaya göre uygun olanı kendisi kullanır.
"""

RENKLER = {
    # Sonuç durumları
    "temiz":     ("#1e8e3e", "#4cc26a"),   # yeşil
    "supheli":   ("#d93025", "#ff6b5e"),   # kırmızı
    "bilgi":     ("#1a73e8", "#6aa8ff"),   # mavi
    "hata":      ("#80868b", "#9aa0a6"),   # gri
    "bekliyor":  ("#9aa0a6", "#6b6f75"),   # soluk gri
    "calisiyor": ("#e37400", "#fbbc04"),   # turuncu

    # Zemin ve yazılar
    "zemin":        ("#eef1f5", "#17181b"),
    "panel":        ("#ffffff", "#232428"),
    "kart":         ("#f6f8fa", "#2c2d32"),
    "yazi":         ("#1f1f1f", "#ececec"),
    "ikincil_yazi": ("#5f6368", "#a0a4ab"),

    # Butonlar
    "buton":       ("#1a73e8", "#3b82f6"),
    "buton_hover": ("#1558b0", "#2563eb"),
}

# Kartın sağ üstündeki rozette yazacak metinler
ROZET_YAZILARI = {
    "temiz": "TEMİZ",
    "supheli": "ŞÜPHELİ",
    "bilgi": "BİLGİ",
    "hata": "HATA",
    "bekliyor": "BEKLİYOR",
    "calisiyor": "ÇALIŞIYOR",
}

# Resmin üzerine çizilecek kişi kutularının renkleri (sırayla kullanılır)
KUTU_RENKLERI = [(26, 115, 232), (217, 48, 37), (30, 142, 62),
                 (242, 153, 0), (161, 66, 244), (0, 151, 167)]

YAZI_TIPI = "Segoe UI"


def font(boyut=13, kalin=False):
    return (YAZI_TIPI, boyut, "bold" if kalin else "normal")