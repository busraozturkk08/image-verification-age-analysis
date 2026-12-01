"""
Sunum katmanı: Ana pencere.

Bu dosya sadece GÖSTERİR. Analizleri kendisi yapmaz, servis katmanına
(src/servis.py) yaptırır.
"""
import queue
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from arayuz.bicimlendirici import karta_yazi
from src.resim_yukle import resim_yukle
from src.servis import ANALIZLER, analiz_et

YAZI_RENKLERI = {
    "bekliyor": "gray",
    "calisiyor": "orange",
    "tamam": ("black", "white"),
    "hata": "red",
}


class AnaPencere(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Görsel Doğrulama ve Yaş Analizi")
        self.geometry("1250x700")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Pencereye ait bilgiler (eskiden global değişkenlerdi)
        self.orijinal_resim = None
        self.secili_yol = None
        self.zamanlayici = None
        self.kuyruk = queue.Queue()   # arka plandan gelen sonuçlar
        self.sonuc_etiketleri = {}

        self._sol_panel()
        self._orta_panel()
        self._sag_panel()

        self.after(100, self._kuyrugu_kontrol_et)

    # ================= PANELLER =================
    def _sol_panel(self):
        sol = ctk.CTkFrame(self, width=250)
        sol.grid(row=0, column=0, sticky="ns", padx=(10, 5), pady=10)
        sol.pack_propagate(False)

        ctk.CTkLabel(sol, text="Görsel Doğrulama", font=("Segoe UI", 20, "bold")).pack(pady=(20, 20))

        self.secim_buton = ctk.CTkButton(sol, text="Resim Seç", height=40, command=self.resim_sec)
        self.secim_buton.pack(fill="x", padx=20)

        self.bilgi = ctk.CTkLabel(sol, text="Henüz resim seçilmedi")
        self.bilgi.pack(pady=15)

        self.analiz_buton = ctk.CTkButton(sol, text="Analizi Başlat", height=40,
                                          state="disabled", command=self.analizi_baslat)
        self.analiz_buton.pack(fill="x", padx=20)

        self.ilerleme = ctk.CTkProgressBar(sol)
        self.ilerleme.set(0)
        self.ilerleme.pack(fill="x", padx=20, pady=15)

    def _orta_panel(self):
        orta = ctk.CTkFrame(self)
        orta.grid(row=0, column=1, sticky="nsew", padx=5, pady=10)

        self.onizleme = ctk.CTkLabel(orta, text="Başlamak için soldan bir resim seçin")
        self.onizleme.pack(expand=True, fill="both", padx=10, pady=10)
        self.onizleme.bind("<Configure>", self.boyut_degisti)

    def _sag_panel(self):
        sag = ctk.CTkFrame(self, width=320)
        sag.grid(row=0, column=2, sticky="ns", padx=(5, 10), pady=10)
        sag.pack_propagate(False)

        ctk.CTkLabel(sag, text="Sonuçlar", font=("Segoe UI", 18, "bold")).pack(pady=(15, 10))

        for anahtar, baslik, _, _ in ANALIZLER:
            kart = ctk.CTkFrame(sag)
            kart.pack(fill="x", padx=10, pady=5)
            ctk.CTkLabel(kart, text=baslik, font=("Segoe UI", 13, "bold")).pack(
                anchor="w", padx=10, pady=(8, 0))
            etiket = ctk.CTkLabel(kart, text="Bekliyor", text_color=YAZI_RENKLERI["bekliyor"],
                                  justify="left", wraplength=270)
            etiket.pack(anchor="w", padx=10, pady=(0, 8))
            self.sonuc_etiketleri[anahtar] = etiket

    # ================= RESİM SEÇME (US1) =================
    def resim_sec(self):
        yol = filedialog.askopenfilename(
            title="Resim seçin",
            filetypes=[("Resim dosyaları", "*.jpg *.jpeg *.png *.gif *.webp *.bmp"),
                       ("Tüm dosyalar", "*.*")])
        if not yol:
            return

        sonuc = resim_yukle(yol)
        if not sonuc["basarili"]:
            messagebox.showerror("Resim açılamadı", sonuc["hata"])
            return

        self.secili_yol = yol
        self.bilgi.configure(text=f"{sonuc['format']}\n{sonuc['genislik']} x {sonuc['yukseklik']} piksel")
        self.onizleme_goster(yol)
        self.analiz_buton.configure(state="normal")
        self.ilerleme.set(0)
        self._kartlari_ayarla("Bekliyor", "bekliyor")

    # ================= ÖNİZLEME =================
    def onizleme_goster(self, yol):
        with Image.open(yol) as resim:
            self.orijinal_resim = resim.convert("RGB")
        self.onizlemeyi_ciz()

    def onizlemeyi_ciz(self):
        if self.orijinal_resim is None:
            return
        olcek = ctk.ScalingTracker.get_widget_scaling(self.onizleme)
        alan_genislik = int(self.onizleme.winfo_width() / olcek) - 20
        alan_yukseklik = int(self.onizleme.winfo_height() / olcek) - 20

        resim = self.orijinal_resim.copy()
        resim.thumbnail((max(alan_genislik, 50), max(alan_yukseklik, 50)))
        ctk_resim = ctk.CTkImage(light_image=resim, dark_image=resim, size=resim.size)
        self.onizleme.configure(image=ctk_resim, text="")

    def boyut_degisti(self, olay):
        if self.zamanlayici:
            self.after_cancel(self.zamanlayici)
        self.zamanlayici = self.after(150, self.onizlemeyi_ciz)

    # ================= ANALİZ =================
    def analizi_baslat(self):
        # Analiz sürerken tekrar basılmasın, resim değiştirilmesin
        self.analiz_buton.configure(state="disabled", text="Analiz ediliyor...")
        self.secim_buton.configure(state="disabled")
        self.ilerleme.set(0)
        self._kartlari_ayarla("Analiz ediliyor...", "calisiyor")

        threading.Thread(target=self._arka_planda_analiz,
                         args=(self.secili_yol,), daemon=True).start()

    def _arka_planda_analiz(self, yol):
        """AYRI THREAD'de çalışır. Arayüze DOKUNMAZ, sonuçları kuyruğa koyar."""
        for anahtar, _, modul_adi, fonksiyon_adi in ANALIZLER:
            sonuc = analiz_et(modul_adi, fonksiyon_adi, yol)
            self.kuyruk.put((anahtar, sonuc))
        self.kuyruk.put(("BITTI", None))

    def _kuyrugu_kontrol_et(self):
        """ANA THREAD'de, 100 ms'de bir çalışır. Kuyruktaki sonuçları ekrana yazar."""
        while not self.kuyruk.empty():
            anahtar, sonuc = self.kuyruk.get()
            if anahtar == "BITTI":
                self.analiz_buton.configure(state="normal", text="Analizi Başlat")
                self.secim_buton.configure(state="normal")
            else:
                metin, durum = karta_yazi(anahtar, sonuc)
                self.sonuc_etiketleri[anahtar].configure(text=metin, text_color=YAZI_RENKLERI[durum])
                self.ilerleme.set(self.ilerleme.get() + 1 / len(ANALIZLER))
        self.after(100, self._kuyrugu_kontrol_et)

    def _kartlari_ayarla(self, metin, durum):
        for etiket in self.sonuc_etiketleri.values():
            etiket.configure(text=metin, text_color=YAZI_RENKLERI[durum])