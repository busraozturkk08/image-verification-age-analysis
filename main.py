import customtkinter as ctk

pencere = ctk.CTk()
pencere.title("Görsel Doğrulama")
pencere.geometry("900x600")

buton = ctk.CTkButton(pencere, text="Resim Seç")
buton.pack(pady=20)

pencere.mainloop()