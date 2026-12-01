# Görsel Doğrulama ve Yaş Analizi

Yazılım Sınama dersi proje ödevi. Bir görselin sahte olup olmadığını farklı
yöntemlerle inceleyen ve görseldeki kişilerin sayısını ve yaşlarını tahmin eden
masaüstü uygulaması.

## Özellikler

| User Story | Özellik | Yöntem |
|---|---|---|
| US1 | JPEG, PNG, GIF, WEBP, BMP desteği; desteklenmeyen/bozuk dosyada hata mesajı | Pillow (içerik kontrolü, uzantıya güvenmez) |
| US2 | Kopyala-yapıştır sahteciliği tespiti | ORB / AKAZE (OpenCV) |
| US3 | AI ile sahtecilik tespiti (2 yöntem) | ELA + CNN, Xception |
| US4 | Dosya yapısında AI etiketi arama | EXIF, PNG metin alanları, IPTC, C2PA |
| US5 | Kişi sayısı tespiti | YOLOv8 |
| US6 | Yaş tahmini | DeepFace |

## Kurulum

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py
```

## Testler

```bash
python -m pytest tests -v
```

## Klasör Yapısı

```
main.py                  Programın giriş noktası
arayuz/                  Sunum katmanı
  ana_pencere.py         Ana pencere (AnaPencere sınıfı)
  bilesenler.py          Tekrar kullanılan bileşenler (SonucKarti)
  bicimlendirici.py      Sonuçları kart metnine çevirir
  tema.py                Renkler ve yazı tipleri
src/                     Servis ve iş katmanı
  servis.py              Modülleri güvenli şekilde çağıran servis katmanı
  resim_yukle.py         US1
  kopyala_yapistir.py    US2
  ai_sahtecilik.py       US3
  ai_etiketi.py          US4
  kisi_say.py            US5
  yas_tahmin.py          US6
models/                  Eğitilmiş model dosyaları (GitHub'a yüklenmez)
test_resimleri/          Test için örnek görseller
tests/                   Unit testler
cikti/                   Analizlerin ürettiği dosyalar
```

## Mimari

Uygulama **katmanlı mimari** ile geliştirildi:

```
Sunum katmanı (arayuz/)  ->  Servis katmanı (src/servis.py)  ->  İş katmanı (src/*.py)
```

- **Sunum katmanı** sadece gösterir; analiz yapmaz.
- **Servis katmanı** modülleri ihtiyaç anında yükler ve her çağrıyı hata yakalama
  ile korur. Bir modül hata verse ya da kütüphanesi eksik olsa bile uygulama çökmez,
  sadece ilgili kartta hata mesajı görünür.
- Analizler **ayrı bir thread'de** çalışır; uzun süren modeller sırasında pencere donmaz.

## Modül Sözleşmesi

Her analiz modülü tek bir fonksiyon sunar. Fonksiyon resmin yolunu alır ve
**her durumda** aşağıdaki yapıda bir sözlük döndürür:

```python
{"basarili": True, "hata": None, ...modüle özel alanlar}
{"basarili": False, "hata": "Kullanıcıya gösterilecek mesaj"}
```

Kutu koordinatları her modülde `[x1, y1, x2, y2]` (sol üst ve sağ alt köşe, piksel) formatındadır.

| Modül | Fonksiyon | Özel alanlar |
|---|---|---|
| `resim_yukle` | `resim_yukle(yol)` | `format`, `genislik`, `yukseklik` |
| `kopyala_yapistir` | `kopyala_yapistir_tespit(yol)` | `sahte`, `guven`, `eslesen_nokta_sayisi`, `isaretli_resim_yolu` |
| `ai_sahtecilik` | `ai_sahtecilik_tespit(yol)` | `sonuclar` (yöntem, sahte_olasiligi), `ortalama`, `sahte` |
| `ai_etiketi` | `ai_etiketi_bul(yol)` | `etiket_var`, `kaynak`, `bulunan_alanlar` |
| `kisi_say` | `kisi_say(yol)` | `kisi_sayisi`, `kutular` |
| `yas_tahmin` | `yas_tahmin(yol)` | `kisiler` (yas, kutu) |

## Ekip

| Kişi | Görevler |
|---|---|
|İDAL POLAT| Repo, arayüz, katmanlı mimari, entegrasyon, US1, US4 |
| NURTEN ÇELEBİ | US2, US5, white box testler, Labirent ve Fare |
| BUSE SONKAYA | US3 (ELA + CNN, Xception) |
| BÜŞRA ÖZTÜRK | US6, sözleşme, TaskBoard, STD test dokümanı, SonarQube, TestBird, Snake Game |