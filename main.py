import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
from src.resim_yukle import resim_yukle

ANALIZLER = [
    "AI Etiketi (US4)",
    "Kopyala-Yapıştır (US2)",
    "AI Sahtecilik (US3)",
    "Kişi Sayısı (US5)",
    "Yaş Tahmini (US6)",
]

orijinal_resim = None   # YENİ: seçilen resmin tam boyutlu hali
zamanlayici = None      # YENİ: boyut değişince bekleme için


def resim_sec():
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

    bilgi.configure(text=f"{sonuc['format']}\n{sonuc['genislik']} x {sonuc['yukseklik']} piksel")
    onizleme_goster(yol)
    analiz_buton.configure(state="normal")


def onizleme_goster(yol):                      # YENİ: sadece resmi saklayıp çizdiriyor
    global orijinal_resim
    with Image.open(yol) as resim:
        orijinal_resim = resim.convert("RGB")
    onizlemeyi_ciz()


def onizlemeyi_ciz():                          # YENİ
    if orijinal_resim is None:
        return
    olcek = ctk.ScalingTracker.get_widget_scaling(onizleme)
    alan_genislik = int(onizleme.winfo_width() / olcek) - 20
    alan_yukseklik = int(onizleme.winfo_height() / olcek) - 20

    resim = orijinal_resim.copy()
    resim.thumbnail((max(alan_genislik, 50), max(alan_yukseklik, 50)))
    ctk_resim = ctk.CTkImage(light_image=resim, dark_image=resim, size=resim.size)
    onizleme.configure(image=ctk_resim, text="")


def boyut_degisti(olay):                       # YENİ
    global zamanlayici
    if zamanlayici:
        pencere.after_cancel(zamanlayici)
    zamanlayici = pencere.after(150, onizlemeyi_ciz)


def analizi_baslat():
    messagebox.showinfo("Bilgi", "Analizler henüz bağlanmadı.")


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
onizleme.bind("<Configure>", boyut_degisti)   # YENİ

# ---------------- SAĞ: SONUÇLAR ----------------
sag = ctk.CTkFrame(pencere, width=320)
sag.grid(row=0, column=2, sticky="ns", padx=(5, 10), pady=10)
sag.pack_propagate(False)

ctk.CTkLabel(sag, text="Sonuçlar", font=("Segoe UI", 18, "bold")).pack(pady=(15, 10))

sonuc_etiketleri = {}
for ad in ANALIZLER:
    kart = ctk.CTkFrame(sag)
    kart.pack(fill="x", padx=10, pady=5)
    ctk.CTkLabel(kart, text=ad, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=10, pady=(8, 0))
    etiket = ctk.CTkLabel(kart, text="Bekliyor", text_color="gray")
    etiket.pack(anchor="w", padx=10, pady=(0, 8))
    sonuc_etiketleri[ad] = etiket

pencere.mainloop()