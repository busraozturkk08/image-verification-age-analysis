"""
Görsel Doğrulama ve Yaş Analizi - programın giriş noktası.

Katmanlar:
    arayuz/        -> Sunum katmanı (pencere, butonlar, kartlar)
    src/servis.py  -> Servis katmanı (modülleri güvenli çağırır)
    src/*.py       -> İş katmanı (her ekip üyesinin analiz modülü)
"""
from arayuz.ana_pencere import AnaPencere

if __name__ == "__main__":
    uygulama = AnaPencere()
    uygulama.mainloop()