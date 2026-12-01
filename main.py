import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
from src.resim_yukle import resim_yukle
from src.ai_etiketi import ai_etiketi_bul                   # YENİ
from src.kopyala_yapistir import kopyala_yapistir_tespit    # YENİ
from src.ai_sahtecilik import ai_sahtecilik_tespit          # YENİ
from src.kisi_say import kisi_say                           # YENİ
from src.yas_tahmin import yas_tahmin                       # YENİ


# ---------- YENİ: sonuçları okunabilir metne çeviren fonksiyonlar ----------
def ai_etiketi_yazi(s):
    if s["etiket_var"]:
        return f"AI etiketi bulundu: {s['kaynak']}"
    return "AI etiketi bulunamadı"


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


# YENİ: (kart başlığı, çağrılacak fonksiyon, metne çeviren fonksiyon)
ANALIZLER = [
    ("AI Etiketi (US4)",       ai_etiketi_bul,          ai_etiketi_yazi),
    ("Kopyala-Yapıştır (US2)", kopyala_yapistir_tespit, kopyala_yapistir_yazi),
    ("AI Sahtecilik (US3)",    ai_sahtecilik_tespit,    ai_sahtecilik_yazi),
    ("Kişi Sayısı (US5)",      kisi_say,                kisi_say_yazi),
    ("Yaş Tahmini (US6)",      yas_tahmin,              yas_tahmin_yazi),
]

orijinal_resim = None
zamanlayici = None
secili_yol = None       # YENİ: analiz edilecek resmin yolu


def resim_sec():
    global secili_yol                                       # YENİ
    yol = filedialog.askopenfilename(
        title="Resim seçin",
        filetypes=[("Resim dosyaları", "*.jpg *.jpeg *.png *.gif"),
                   ("Tüm dosyalar", "*.*")])
    if not yol:
        return

    sonuc = resim_yukle(yol)
    if not sonuc["basarili"]:
        messagebox.showerror("Resim açılamadı", sonuc["hata"])
        return

    secili_yol = yol                                        # YENİ
    bilgi.configure(text=f"{sonuc['format']}\n{sonuc['genislik']} x {sonuc['yukseklik']} piksel")
    onizleme_goster(yol)
    analiz_buton.configure(state="normal")
    for etiket in sonuc_etiketleri.values():                # YENİ: kartları sıfırla
        etiket.configure(text="Bekliyor", text_color="gray")


def onizleme_goster(yol):
    global orijinal_resim
    with Image.open(yol) as resim:
        orijinal_resim = resim.convert("RGB")
    onizlemeyi_ciz()


def onizlemeyi_ciz():
    if orijinal_resim is None:
        return
    olcek = ctk.ScalingTracker.get_widget_scaling(onizleme)
    alan_genislik = int(onizleme.winfo_width() / olcek) - 20
    alan_yukseklik = int(onizleme.winfo_height() / olcek) - 20

    resim = orijinal_resim.copy()
    resim.thumbnail((max(alan_genislik, 50), max(alan_yukseklik, 50)))
    ctk_resim = ctk.CTkImage(light_image=resim, dark_image=resim, size=resim.size)
    onizleme.configure(image=ctk_resim, text="")


def boyut_degisti(olay):
    global zamanlayici
    if zamanlayici:
        pencere.after_cancel(zamanlayici)
    zamanlayici = pencere.after(150, onizlemeyi_ciz)


def analizi_baslat():                                       # YENİ
    for ad, fonksiyon, yaziya_cevir in ANALIZLER:
        etiket = sonuc_etiketleri[ad]
        try:
            sonuc = fonksiyon(secili_yol)
            if sonuc["basarili"]:
                etiket.configure(text=yaziya_cevir(sonuc), text_color=("black", "white"))
            else:
                etiket.configure(text=f"Hata: {sonuc['hata']}", text_color="red")
        except Exception as e:
            etiket.configure(text=f"Hata: {e}", text_color="red")


# ---------------- PENCERE ----------------
pencere = ctk.CTk()
pencere.title("Görsel Doğrulama ve Yaş Analizi")
pencere.geometry("1250x700")

pencere.grid_columnconfigure(1, weight=1)
pencere.grid_rowconfigure(0, weight=1)

# ---------------- SOL PANEL ----------------
sol = ctk.CTkFrame(pencere, width=250)
sol.grid(row=0, column=0, sticky="ns", padx=(10, 5), pady=10)
sol.pack_propagate(False)

ctk.CTkLabel(sol, text="Görsel Doğrulama", font=("Segoe UI", 20, "bold")).pack(pady=(20, 20))

buton = ctk.CTkButton(sol, text="Resim Seç", height=40, command=resim_sec)
buton.pack(fill="x", padx=20)

bilgi = ctk.CTkLabel(sol, text="Henüz resim seçilmedi")
bilgi.pack(pady=15)

analiz_buton = ctk.CTkButton(sol, text="Analizi Başlat", height=40,
                             state="disabled", command=analizi_baslat)
analiz_buton.pack(fill="x", padx=20)

# ---------------- ORTA: ÖNİZLEME ----------------
orta = ctk.CTkFrame(pencere)
orta.grid(row=0, column=1, sticky="nsew", padx=5, pady=10)

onizleme = ctk.CTkLabel(orta, text="Başlamak için soldan bir resim seçin")
onizleme.pack(expand=True, fill="both", padx=10, pady=10)
onizleme.bind("<Configure>", boyut_degisti)

# ---------------- SAĞ: SONUÇLAR ----------------
sag = ctk.CTkFrame(pencere, width=320)
sag.grid(row=0, column=2, sticky="ns", padx=(5, 10), pady=10)
sag.pack_propagate(False)

ctk.CTkLabel(sag, text="Sonuçlar", font=("Segoe UI", 18, "bold")).pack(pady=(15, 10))

sonuc_etiketleri = {}
for ad, _, _ in ANALIZLER:                                  # YENİ: listeden sadece adı alıyoruz
    kart = ctk.CTkFrame(sag)
    kart.pack(fill="x", padx=10, pady=5)
    ctk.CTkLabel(kart, text=ad, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=10, pady=(8, 0))
    etiket = ctk.CTkLabel(kart, text="Bekliyor", text_color="gray", justify="left")
    etiket.pack(anchor="w", padx=10, pady=(0, 8))
    sonuc_etiketleri[ad] = etiket

pencere.mainloop()