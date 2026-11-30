import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
from src.resim_yukle import resim_yukle


def resim_sec():
    yol = filedialog.askopenfilename(
        title="Resim seçin",
        filetypes=[("Resim dosyaları", "*.jpg *.jpeg *.png *.gif"),
                   ("Tüm dosyalar", "*.*")])
    if not yol:  # kullanıcı İptal'e bastı
        return

    sonuc = resim_yukle(yol)
    if not sonuc["basarili"]:
        messagebox.showerror("Resim açılamadı", sonuc["hata"])
        return

    bilgi.configure(text=f"{sonuc['format']}  |  {sonuc['genislik']} x {sonuc['yukseklik']}")
    onizleme_goster(yol)


def onizleme_goster(yol):
    with Image.open(yol) as resim:
        resim = resim.convert("RGB")      # GIF/PNG -> standart RGB
    resim.thumbnail((800, 450))           # oranı bozmadan küçült
    ctk_resim = ctk.CTkImage(light_image=resim, dark_image=resim, size=resim.size)
    onizleme.configure(image=ctk_resim, text="")


pencere = ctk.CTk()
pencere.title("Görsel Doğrulama")
pencere.geometry("900x600")

buton = ctk.CTkButton(pencere, text="Resim Seç", command=resim_sec)
buton.pack(pady=20)

bilgi = ctk.CTkLabel(pencere, text="Henüz resim seçilmedi")
bilgi.pack()

onizleme = ctk.CTkLabel(pencere, text="Önizleme burada görünecek")
onizleme.pack(pady=10)

pencere.mainloop()