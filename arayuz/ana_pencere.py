"""
Sunum katmanı: Ana pencere.

Bu dosya sadece GÖSTERİR. Analizleri kendisi yapmaz, servis katmanına
(src/servis.py) yaptırır.
"""
import os
import queue
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont, ImageOps

from arayuz.bicimlendirici import (ai_yuz_kutulari, genel_karar, karta_yazi,
                                   kisi_kutulari, yas_kutulari, yuz_bulunamadi_mi)
from arayuz.bilesenler import SonucKarti
from arayuz.tema import KUTU_RENKLERI, RENKLER, font
from src.resim_yukle import resim_yukle
from src.servis import ANALIZLER, analiz_et

GORUNUM_ORIJINAL = "Orijinal"
GORUNUM_KISILER = "Kişiler"
GORUNUM_YASLAR = "Yaşlar"
GORUNUM_KOPYALA = "Kopyala-Yapıştır"
GORUNUM_AI = "AI Sahtecilik"
GORUNUMLER = [GORUNUM_ORIJINAL, GORUNUM_KISILER, GORUNUM_YASLAR, GORUNUM_KOPYALA, GORUNUM_AI]

# Her sekmenin hangi analizin sonucunu gösterdiği
GORUNUM_ANALIZI = {
    GORUNUM_KISILER: "kisi_say",
    GORUNUM_YASLAR: "yas_tahmin",
    GORUNUM_KOPYALA: "kopyala_yapistir",
    GORUNUM_AI: "ai_sahtecilik",
}

# Bir sekmede gösterilecek işaret yoksa ekranda yazacak açıklama
BOS_GORUNUM_MESAJI = {
    GORUNUM_KISILER: "Görselde kişi bulunamadı",
    GORUNUM_YASLAR: "Görselde yaşı tahmin edilecek bir yüz bulunamadı",
    GORUNUM_KOPYALA: "Kopyala-yapıştır izi bulunamadı,\nişaretlenecek bir bölge yok",
    GORUNUM_AI: "Yapay zekâ yüz analizi için bir yüz bulunamadı",
}


# AI sahtecilik kutuları sonuca göre renklenir (sahte: kırmızı, gerçek: yeşil)
DURUM_KUTU_RENGI = {"supheli": (217, 48, 37), "temiz": (30, 142, 62)}


class AnaPencere(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=RENKLER["zemin"])
        self.title("Görsel Doğrulama ve Yaş Analizi")
        self.geometry("1280x720")
        self.minsize(1050, 620)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.orijinal_resim = None
        self.secili_yol = None
        self.zamanlayici = None
        self.kuyruk = queue.Queue()
        self.kartlar = {}
        self.sonuclar = {}       # {anahtar: sonuc} - genel karar ve kutular için
        self.gorunumler = {}     # {"Orijinal": resim, "Kişiler": ..., "Sahtecilik": ...}

        self._sol_panel()
        self._orta_panel()
        self._sag_panel()

        self.after(100, self._kuyrugu_kontrol_et)

    # ================= PANELLER =================
    def _sol_panel(self):
        sol = ctk.CTkFrame(self, width=250, fg_color=RENKLER["panel"], corner_radius=14)
        sol.grid(row=0, column=0, sticky="ns", padx=(12, 6), pady=12)
        sol.pack_propagate(False)

        ctk.CTkLabel(sol, text="Görsel Doğrulama", font=font(20, True),
                     text_color=RENKLER["yazi"]).pack(pady=(24, 0))
        ctk.CTkLabel(sol, text="ve Yaş Analizi", font=font(14),
                     text_color=RENKLER["ikincil_yazi"]).pack(pady=(0, 20))

        self.secim_buton = ctk.CTkButton(sol, text="Resim Seç", height=42, font=font(14, True),
                                         fg_color=RENKLER["buton"], hover_color=RENKLER["buton_hover"],
                                         command=self.resim_sec)
        self.secim_buton.pack(fill="x", padx=20)

        self.bilgi = ctk.CTkLabel(sol, text="Henüz resim seçilmedi", font=font(12),
                                  text_color=RENKLER["ikincil_yazi"])
        self.bilgi.pack(pady=15)

        self.analiz_buton = ctk.CTkButton(sol, text="Analizi Başlat", height=42, font=font(14, True),
                                          fg_color=RENKLER["temiz"], hover_color=RENKLER["temiz"],
                                          state="disabled", command=self.analizi_baslat)
        self.analiz_buton.pack(fill="x", padx=20)

        self.ilerleme = ctk.CTkProgressBar(sol, progress_color=RENKLER["buton"])
        self.ilerleme.set(0)
        self.ilerleme.pack(fill="x", padx=20, pady=15)

        # En altta tema seçici
        tema_secici = ctk.CTkSegmentedButton(sol, values=["Açık", "Koyu", "Sistem"],
                                             command=self._tema_degistir)
        tema_secici.set("Sistem")
        tema_secici.pack(side="bottom", fill="x", padx=20, pady=(4, 20))
        ctk.CTkLabel(sol, text="Tema", font=font(12),
                     text_color=RENKLER["ikincil_yazi"]).pack(side="bottom", anchor="w", padx=20)

    def _orta_panel(self):
        orta = ctk.CTkFrame(self, fg_color=RENKLER["panel"], corner_radius=14)
        orta.grid(row=0, column=1, sticky="nsew", padx=6, pady=12)

        self.gorunum_secici = ctk.CTkSegmentedButton(
            orta, values=GORUNUMLER,
            command=lambda secim: self.onizlemeyi_ciz())
        self.gorunum_secici.set(GORUNUM_ORIJINAL)
        self.gorunum_secici.configure(state="disabled")
        self.gorunum_secici.pack(pady=(12, 0))

        self._bos_resim = ctk.CTkImage(Image.new("RGBA", (1, 1), (0, 0, 0, 0)), size=(1, 1))
        self.onizleme = ctk.CTkLabel(orta, text="Başlamak için soldan bir resim seçin",
                                     font=font(15), text_color=RENKLER["ikincil_yazi"])
        self.onizleme.pack(expand=True, fill="both", padx=10, pady=10)
        self.onizleme.bind("<Configure>", self.boyut_degisti)

    def _sag_panel(self):
        sag = ctk.CTkFrame(self, width=340, fg_color=RENKLER["panel"], corner_radius=14)
        sag.grid(row=0, column=2, sticky="ns", padx=(6, 12), pady=12)
        sag.pack_propagate(False)

        self.genel_kart = SonucKarti(sag, "Genel Sonuç")
        self.genel_kart.pack(fill="x", padx=10, pady=(12, 6))

        ctk.CTkLabel(sag, text="Analizler", font=font(15, True),
                     text_color=RENKLER["yazi"]).pack(anchor="w", padx=16, pady=(6, 0))

        liste = ctk.CTkScrollableFrame(sag, fg_color="transparent")
        liste.pack(fill="both", expand=True, padx=4, pady=(0, 8))

        for anahtar, baslik, _, _ in ANALIZLER:
            kart = SonucKarti(liste, baslik)
            kart.pack(fill="x", padx=4, pady=5)
            self.kartlar[anahtar] = kart

    # ================= RESİM SEÇME (US1) =================
    def resim_sec(self):
        yol = filedialog.askopenfilename(
            title="Resim seçin",
             filetypes=[("Resim dosyaları", "*.jpg *.jpeg *.jfif *.png *.gif *.webp *.bmp"),
                       ("Tüm dosyalar", "*.*")])
        if not yol:
            return

        sonuc = resim_yukle(yol)
        if not sonuc["basarili"]:
            messagebox.showerror("Resim açılamadı", sonuc["hata"])
            return

        self.secili_yol = yol
        self.bilgi.configure(text=f"{sonuc['format']}\n{sonuc['genislik']} x {sonuc['yukseklik']} piksel",
                             text_color=RENKLER["yazi"])
        self.onizleme_goster(yol)
        self.analiz_buton.configure(state="normal")
        self.ilerleme.set(0)
        self._kartlari_sifirla("Bekliyor", "bekliyor")
        self.genel_kart.ayarla("Analizi başlatmak için butona basın", "bekliyor")

    # ================= ÖNİZLEME =================
    def onizleme_goster(self, yol):
        with Image.open(yol) as resim:
            # Telefon fotoğraflarındaki yön bilgisini uygula; analiz modülleri de
            # resmi bu şekilde okuduğu için kutular doğru yere çizilir
            self.orijinal_resim = ImageOps.exif_transpose(resim).convert("RGB")
        self.gorunumler = {GORUNUM_ORIJINAL: self.orijinal_resim}
        self.gorunum_secici.set(GORUNUM_ORIJINAL)
        self.gorunum_secici.configure(state="disabled")
        self.onizlemeyi_ciz()

    def onizlemeyi_ciz(self):
        if self.orijinal_resim is None:
            return
        secili = self.gorunum_secici.get()
        kaynak = self.gorunumler.get(secili)
        if kaynak is None:
            # Bu sekmede gösterilecek işaretli resim yok: resim yerine açıklama göster
            # Not: image=None verilirse CustomTkinter hata veriyor; bu yüzden
            # görünmeyen 1x1 boş bir resim koyup üstüne açıklamayı yazıyoruz
            self.onizleme.configure(image=self._bos_resim, text=self._bos_mesaj(secili))
            return

        olcek = ctk.ScalingTracker.get_widget_scaling(self.onizleme)
        alan_genislik = int(self.onizleme.winfo_width() / olcek) - 20
        alan_yukseklik = int(self.onizleme.winfo_height() / olcek) - 20

        resim = kaynak.copy()
        resim.thumbnail((max(alan_genislik, 50), max(alan_yukseklik, 50)))
        ctk_resim = ctk.CTkImage(light_image=resim, dark_image=resim, size=resim.size)
        self.onizleme.configure(image=ctk_resim, text="")

    def _bos_mesaj(self, secili):
        """Sekmede gösterilecek resim yoksa nedenini açıklayan metni döndürür."""
        sonuc = self.sonuclar.get(GORUNUM_ANALIZI.get(secili))
        if sonuc is None:
            return "Bu analiz henüz yapılmadı"
        if not sonuc.get("basarili") and not yuz_bulunamadi_mi(sonuc):
            return "Bu analiz yapılamadı,\nsebebi sağdaki kartta yazıyor"
        return BOS_GORUNUM_MESAJI.get(secili, "")

    def boyut_degisti(self, olay):
        if self.zamanlayici:
            self.after_cancel(self.zamanlayici)
        self.zamanlayici = self.after(150, self.onizlemeyi_ciz)

    @staticmethod
    def _yazi_tipi_bul(boyut):
        """Türkçe karakterleri (ş, ğ, ı) destekleyen bir yazı tipi bulur."""
        for ad in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(ad, boyut)
            except OSError:
                continue
        return ImageFont.load_default()

    @staticmethod
    def _kutulari_ciz(resim, cizimler):
        """Resmin bir kopyasına kişi kutularını ve etiketlerini çizer."""
        resim = resim.copy()
        kalem = ImageDraw.Draw(resim)
        kalinlik = max(2, resim.width // 250)
        yazi_tipi = AnaPencere._yazi_tipi_bul(max(14, resim.width // 45))

        for i, (kutu, etiket, durum) in enumerate(cizimler):
            try:
                x1, y1, x2, y2 = [int(v) for v in kutu[:4]]
            except (TypeError, ValueError):
                continue  # bozuk kutu varsa atla, çökme
            renk = DURUM_KUTU_RENGI.get(durum) or KUTU_RENKLERI[i % len(KUTU_RENKLERI)]
            kalem.rectangle([x1, y1, x2, y2], outline=renk, width=kalinlik)

            sol, ust, sag, alt = kalem.textbbox((0, 0), etiket, font=yazi_tipi)
            yazi_y = max(0, y1 - (alt - ust) - 8)
            kalem.rectangle([x1, yazi_y, x1 + (sag - sol) + 10, yazi_y + (alt - ust) + 8], fill=renk)
            kalem.text((x1 + 5, yazi_y + 2 - ust), etiket, fill="white", font=yazi_tipi)
        return resim

    # ================= ANALİZ =================
    def analizi_baslat(self):
        self.analiz_buton.configure(state="disabled", text="Analiz ediliyor...")
        self.secim_buton.configure(state="disabled")
        self.ilerleme.set(0)
        self.sonuclar = {}
        # Önceki analizden kalan Kişiler/Sahtecilik görünümlerini temizle
        self.gorunumler = {GORUNUM_ORIJINAL: self.orijinal_resim}
        self.gorunum_secici.set(GORUNUM_ORIJINAL)
        self.gorunum_secici.configure(state="disabled")
        self.onizlemeyi_ciz()
        self._kartlari_sifirla("Analiz ediliyor...", "calisiyor")
        self.genel_kart.ayarla("Analizler çalışıyor...", "calisiyor")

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
                self._analiz_bitti()
            else:
                self.sonuclar[anahtar] = sonuc
                metin, durum = karta_yazi(anahtar, sonuc)
                self.kartlar[anahtar].ayarla(metin, durum)
                self.ilerleme.set(len(self.sonuclar) / len(ANALIZLER))
        self.after(100, self._kuyrugu_kontrol_et)

    def _analiz_bitti(self):
        self.analiz_buton.configure(state="normal", text="Analizi Başlat")
        self.secim_buton.configure(state="normal")

        metin, durum = genel_karar(self.sonuclar)
        self.genel_kart.ayarla(metin, durum)

        # Her analiz için ayrı bir görünüm hazırla (işaret yoksa o sekme açıklama gösterir)
        # US3 ısı haritası (Grad-CAM) varsa AI kutuları onun üstüne çizilir, yoksa orijinalin üstüne
        ai_taban = self._resmi_ac(self.sonuclar.get("ai_sahtecilik", {}).get("isi_haritasi_yolu"))
        if ai_taban is not None and ai_taban.size != self.orijinal_resim.size:
            ai_taban = ai_taban.resize(self.orijinal_resim.size)   # kutular orijinal koordinatta
        for gorunum, cizimler, taban in ((GORUNUM_KISILER, kisi_kutulari(self.sonuclar), None),
                                         (GORUNUM_YASLAR, yas_kutulari(self.sonuclar), None),
                                         (GORUNUM_AI, ai_yuz_kutulari(self.sonuclar), ai_taban)):
            if cizimler:
                self.gorunumler[gorunum] = self._kutulari_ciz(taban or self.orijinal_resim, cizimler)

        isaretli = self._isaretli_resmi_ac()
        if isaretli is not None:
            self.gorunumler[GORUNUM_KOPYALA] = isaretli

        # Sekmeleri aç; en önemli bulguyu gösteren sekmeyi seç
        self.gorunum_secici.configure(state="normal")
        for gorunum in (GORUNUM_KOPYALA, GORUNUM_AI, GORUNUM_YASLAR, GORUNUM_KISILER, GORUNUM_ORIJINAL):
            if gorunum in self.gorunumler:
                self.gorunum_secici.set(gorunum)
                break
        self.onizlemeyi_ciz()

    def _isaretli_resmi_ac(self):
        """Kopyala-yapıştır modülünün işaretlediği resmi açar. Yoksa ya da açılamazsa None."""
        return self._resmi_ac(self.sonuclar.get("kopyala_yapistir", {}).get("isaretli_resim_yolu"))

    @staticmethod
    def _resmi_ac(yol):
        """Bir analiz modülünün kaydettiği resmi açar. Yoksa ya da açılamazsa None."""
        if not yol or not os.path.isfile(yol):
            return None
        try:
            with Image.open(yol) as resim:
                return resim.convert("RGB")
        except Exception:
            return None   # bozuk dosya programı çökertmesin

    def _kartlari_sifirla(self, metin, durum):
        for kart in self.kartlar.values():
            kart.ayarla(metin, durum)

    def _tema_degistir(self, secim):
        ctk.set_appearance_mode({"Açık": "light", "Koyu": "dark"}.get(secim, "system"))