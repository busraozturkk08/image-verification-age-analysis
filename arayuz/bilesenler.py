"""Tekrar kullanılan arayüz bileşenleri."""
import customtkinter as ctk

from arayuz.tema import RENKLER, ROZET_YAZILARI, font


class SonucKarti(ctk.CTkFrame):
    """Başlık, renkli durum rozeti ve sonuç metninden oluşan kart."""

    def __init__(self, master, baslik):
        super().__init__(master, fg_color=RENKLER["kart"], corner_radius=12)

        ust = ctk.CTkFrame(self, fg_color="transparent")
        ust.pack(fill="x", padx=12, pady=(10, 2))

        ctk.CTkLabel(ust, text=baslik, font=font(13, True),
                     text_color=RENKLER["yazi"]).pack(side="left")

        self.rozet = ctk.CTkLabel(ust, text="", width=78, height=22, corner_radius=8,
                                  font=font(10, True), text_color="white")
        self.rozet.pack(side="right")

        self.metin = ctk.CTkLabel(self, text="", font=font(12), justify="left",
                                  anchor="w", wraplength=270)
        self.metin.pack(fill="x", padx=12, pady=(2, 10))

        self.ayarla("Bekliyor", "bekliyor")

    def ayarla(self, metin, durum):
        """Kartın yazısını ve rengini duruma göre günceller."""
        self.rozet.configure(text=ROZET_YAZILARI[durum], fg_color=RENKLER[durum])
        renk = RENKLER["yazi"] if durum in ("temiz", "bilgi") else RENKLER[durum]
        self.metin.configure(text=metin, text_color=renk)