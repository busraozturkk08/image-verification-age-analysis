# Görsel Doğrulama ve Yaş Analizi

Yazılım Sınama dersi proje ödevi. Bir görselin sahte olup olmadığını farklı
yöntemlerle inceleyen ve görseldeki kişilerin sayısını ve yaşlarını tahmin eden
masaüstü uygulaması.

## Özellikler

| User Story | Özellik | Yöntem | 
| ----- | ----- | ----- | 
| US1 | JPEG, PNG, GIF, WEBP, BMP desteği; desteklenmeyen/bozuk dosyada hata mesajı | Pillow (içerik kontrolü, uzantıya güvenmez) | 
| US2 | Kopyala-yapıştır sahteciliği tespiti | ORB | 
| US3 | AI ile üretilmiş yüz tespiti (2 yöntem) + Grad-CAM ısı haritası | RetinaFace ile yüz bulma; sıfırdan eğitilmiş CNN ve Xception (transfer learning) | 
| US4 | Dosya yapısında AI etiketi arama | EXIF, PNG metin alanları, IPTC, C2PA | 
| US5 | Kişi sayısı tespiti | YOLOv8 | 
| US6 | Yaş tahmini | RetinaFace + MiVOLO v2 | 

## Kurulum

```
python -m venv venv
venv\Scripts\activate          # Windows
pip install "setuptools<81"
pip install --no-build-isolation -r requirements.txt

```

> **Not (Git kurulu olmayan sistemler için):** `requirements.txt` içindeki `mivolo` bağımlılığı Git üzerinden çekilir. Bilgisayarda Git yüklü değilse önce `requirements.txt` içindeki `mivolo` satırı hariç diğer paketleri kurup, ardından [MiVOLO](https://github.com/WildChlamydia/MiVOLO) deposunu ZIP olarak indirerek yerel klasörden `pip install --no-build-isolation <indirilen_klasor_yolu>` komutuyla kurabilirsiniz.

## Çalıştırma

```
python main.py

```

## Testler

```
python -m pytest tests -v

```

Kapsam (coverage) raporu için (SonarCloud `coverage.xml` dosyasını okur; `pytest-cov` paketi `requirements.txt` ile kurulur):

```
$env:TF_ENABLE_ONEDNN_OPTS="0"; python -m pytest tests -v --cov=src --cov-report=xml --cov-report=term
```

Bir analizi arayüz olmadan, tek başına denemek için (geliştirici aracı):

```
python -m araclar.dene ai_sahtecilik test_resimleri/deneme3.jpg
python -m araclar.dene hepsi test_resimleri/deneme3.jpg
```

Bu deneme kodu eskiden modüllerin sonundaki `if __name__ == "__main__":` bloklarındaydı. Komut satırındaki dosya yolu oradan doğrudan dosya açmaya gittiği için SonarCloud `pythonsecurity:S8707` (path traversal) bulgusu verdi; geliştirici denemesi ürün kodundan (`src/`) `araclar/` klasörüne taşındı.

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
  araclar/                 Geliştirici araçları (ör. dene.py: modülleri komut satırından dener)
cikti/                   Analizlerin ürettiği dosyalar

```

## Mimari

Uygulama **katmanlı mimari** ile geliştirildi:

```
Sunum katmanı (arayuz/)  ->  Servis katmanı (src/servis.py)  ->  İş katmanı (src/*.py)

```

* **Sunum katmanı** sadece gösterir; analiz yapmaz.

* **Servis katmanı** modülleri ihtiyaç anında yükler ve her çağrıyı hata yakalama
  ile korur. Bir modül hata verse ya da kütüphanesi eksik olsa bile uygulama çökmez,
  sadece ilgili kartta hata mesajı görünür.

* Analizler **ayrı bir thread'de** çalışır; uzun süren modeller sırasında pencere donmaz.

## Tasarım Kararları (UI/UX)

**Arayüz aracı:** [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter). Standart
Tkinter'ın üzerine kurulu, modern görünümlü (yuvarlak köşeli, açık/koyu temalı) bir arayüz
kütüphanesi. Renkler ve yazı tipleri tek bir dosyada (`arayuz/tema.py`) toplanmıştır.

**Kullanılan yazılım geliştirme kalıpları:**

| Kalıp | Nerede | Neden | 
| ----- | ----- | ----- | 
| N katmanlı mimari | `arayuz/` → `src/servis.py` → `src/*.py` | Arayüz, analiz kodunu bilmez; modüller birbirinden bağımsız geliştirilir | 
| Singleton | `AnalizServisi` (`src/servis.py`) | Program boyunca tek servis nesnesi olur, büyük modeller bir kez yüklenir | 
| Üretici-Tüketici (Producer-Consumer) | Thread + kuyruk (`arayuz/ana_pencere.py`) | Analizler arka planda çalışır, pencere donmaz; Tkinter thread-safe olmadığı için sonuçlar kuyrukla aktarılır | 
| Gecikmeli yükleme (Lazy Loading) | `importlib` (servis), modellerin ilk kullanımda yüklenmesi | Bir kütüphane eksikse sadece ilgili kart hata verir, program açılmaya devam eder | 
| Ortak sözleşme | Her modülün döndürdüğü standart sözlük | Modüller paralel geliştirildi, arayüz mock fonksiyonlarla önceden test edildi | 

**Kod tekrarını önleme:** Altı sonuç kartı tek bir `SonucKarti` sınıfından üretilir.
Analizler tek bir `ANALIZLER` listesinde tanımlıdır; yeni bir analiz eklemek için listeye
bir satır eklemek yeterlidir. Sonuç metinleri `YAZICILAR` sözlüğüyle tek yerden üretilir.

**Kullanılabilirlik (UX) kararları:**

* Renk kodlu durum rozetleri: kırmızı ŞÜPHELİ, yeşil TEMİZ, mavi BİLGİ, gri HATA.

* Tüm analizleri özetleyen **Genel Sonuç** kartı ve kararın sebebi.

* Analiz sırasında butonlar kilitlenir ve ilerleme çubuğu gösterilir.

* Önizleme pencere boyutuna uyum sağlar; **Orijinal / Kişiler / Yaşlar / Kopyala-Yapıştır / AI Sahtecilik** sekmeleriyle analiz sonuçları resmin üzerinde gösterilir.

* Hata mesajları Türkçe ve anlaşılırdır; hiçbir hata programı çökertmez.

* Dosya türü uzantıya göre değil içeriğe göre kontrol edilir.

* Yüz içermeyen görsellerde yüz analizleri hata olarak değil bilgi olarak gösterilir.

**Normalizasyon:** Uygulama veritabanı kullanmadığı için veritabanı normalizasyonu
uygulanmamıştır. Modüller arasındaki veri, standart bir sözlük yapısıyla taşınır.

## Modül Sözleşmesi

Her analiz modülü tek bir fonksiyon sunar. Fonksiyon resmin yolunu alır ve
**her durumda** aşağıdaki yapıda bir sözlük döndürür:

```
{"basarili": True, "hata": None, ...modüle özel alanlar}
{"basarili": False, "hata": "Kullanıcıya gösterilecek mesaj"}

```

Kutu koordinatları her modülde `[x1, y1, x2, y2]` (sol üst ve sağ alt köşe, piksel) formatındadır.

| Modül | Fonksiyon | Özel alanlar | 
| ----- | ----- | ----- | 
| `resim_yukle` | `resim_yukle(yol)` | `format`, `genislik`, `yukseklik` | 
| `kopyala_yapistir` | `kopyala_yapistir_tespit(yol)` | `sahte`, `guven`, `eslesen_nokta_sayisi`, `isaretli_resim_yolu` | 
| `ai_sahtecilik` | `ai_sahtecilik_tespit(yol)` | `sonuclar` (yontem, sahte_olasiligi), `ortalama`, `sahte`, `yuz_sayisi`, `yuzler` (kutu, sahte_olasiligi, sahte), `isi_haritasi_yolu` | 
| `ai_etiketi` | `ai_etiketi_bul(yol)` | `etiket_var`, `kaynak`, `bulunan_alanlar` | 
| `kisi_say` | `kisi_say(yol)` | `kisi_sayisi`, `kutular` | 
| `yas_tahmin` | `yas_tahmin(yol)` | `kisiler` (yas, kutu) | 

## Ekip

| Kişi | Görevler | 
| ----- | ----- | 
| İDAL POLAT | Repo, arayüz, katmanlı mimari, entegrasyon, US1, US4, Snake Game | 
| NURTEN ÇELEBİ | US2, US5, white box testler, Labirent ve Fare | 
| BUSE SONKAYA | US3 (sıfırdan CNN, Xception, Grad-CAM), Amiral Battı | 
| BÜŞRA ÖZTÜRK | US6, sözleşme, TaskBoard, STD test dokümanı, SonarQube, TestBird | 
