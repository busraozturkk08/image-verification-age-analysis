"""
Görsel Doğrulama ve Yaş Analizi - programın giriş noktası.

Katmanlar:
    arayuz/        -> Sunum katmanı (pencere, butonlar, kartlar)
    src/servis.py  -> Servis katmanı (modülleri güvenli çağırır)
    src/*.py       -> İş katmanı (her ekip üyesinin analiz modülü)
"""
import os

# TensorFlow'un oneDNN hızlandırması bazı işlemcilerde RetinaFace yüz dedektörünü
# sonsuza kadar kilitliyor (teşhis: 9 Aralık). TensorFlow ilk kez yüklenmeden ÖNCE kapatılmalı.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# DeepFace hangi motorla (TensorFlow/ONNX) çalışacağına İLK yüklendiği anda karar verir.
# Yaş tahmini artık MiVOLO ile yapıldığından bu ayar zorunlu değil; DeepFace yalnızca
# US3'te RetinaFace ile yüz bulmak için kullanılıyor. Eski sürümde test edilip sorunsuz
# çalıştığı için bırakıldı. onnxruntime, deepface ile birlikte otomatik kurulur.
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")

from arayuz.ana_pencere import AnaPencere

if __name__ == "__main__":
    uygulama = AnaPencere()
    uygulama.mainloop()