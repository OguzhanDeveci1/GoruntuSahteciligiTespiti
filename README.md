# Görüntü Sahteciliği Tespiti

Görüntü manipülasyonlarını (copy-move sahteciliği) tespit eden Flask tabanlı web uygulaması. Geleneksel bilgisayarlı görü algoritmaları (SIFT, ORB, AKAZE, SURF) ve derin öğrenme modelleri (CNN+LSTM, LSTM) bir arada sunulmaktadır.

## Özellikler

- **Algoritma Tabanlı Tespit** — SIFT, ORB, AKAZE ve SURF algoritmalarıyla copy-move sahteciliği tespiti; eşleşen bölgeler görsel üzerinde işaretlenir
- **CNN+LSTM Tabanlı Tespit** — ELA (Error Level Analysis) filtresi üzerinden çalışan CNN+LSTM modeli ile görüntü sınıflandırması
- **LSTM + Isı Haritası** — Görüntüyü yamalara bölerek sahte bölgeleri ısı haritasıyla konumlayan LSTM modeli
- **REST API** — JSON tabanlı API ile programatik erişim
- **Docker Desteği** — Tek komutla çalıştırılabilir konteyner

## Kullanılan Teknolojiler

| Katman | Teknoloji |
|--------|-----------|
| Backend | Python 3.11, Flask 3.0 |
| Derin Öğrenme | TensorFlow 2.16 / Keras |
| Görüntü İşleme | OpenCV 4.9, Pillow, scikit-image |
| Sunucu | Gunicorn |
| Konteyner | Docker |

## Kurulum

### Gereksinimler

- Python 3.11+
- Eğitilmiş model dosyaları (`models/` klasörüne yerleştirilmeli):
  - `models/best_cnn_lstm_model.keras`
  - `models/Lstm_forgery_detector_model.keras`

> Model dosyaları boyutları nedeniyle repoda bulunmamaktadır. Proje ekibinden temin ediniz.

### Yerel Kurulum

```bash
pip install -r requirements.txt
python app.py
```

Uygulama `http://localhost:5000` adresinde çalışır.

### Docker ile Kurulum

Model dosyalarını `models/` klasörüne yerleştirdikten sonra:

```bash
docker compose up --build
```

Uygulama `http://localhost:5000` adresinde çalışır.

## Kullanım

### Web Arayüzü

| Sayfa | Açıklama |
|-------|----------|
| `/` | Ana sayfa |
| `/algorithm` | SIFT / ORB / AKAZE / SURF ile copy-move tespiti |
| `/ai` | CNN+LSTM ve LSTM modelleriyle AI tabanlı tespit |

### API

**Algoritma Tespiti**
```
POST /api/algorithm
Content-Type: multipart/form-data
Body: image=<dosya>
```

**CNN+LSTM Tespiti**
```
POST /api/ai
Content-Type: multipart/form-data
Body: image=<dosya>
```

**LSTM Tespiti**
```
POST /api/lstm
Content-Type: multipart/form-data
Body: image=<dosya>
```

**Sağlık Kontrolü**
```
GET /api/health
```

Tüm uç noktalar JSON döndürür: `result_image` (base64), `message`, `confidence`, `is_fake`.

Maksimum görüntü boyutu: **16 MB**

## Proje Yapısı

```
├── app.py                        # Flask uygulaması ve tüm tespit mantığı
├── goruntusahteciligitespiti.py  # CNN+LSTM model eğitim kodu (Colab)
├── surfalgoritması.py            # SURF algoritması geliştirme kodu (Colab)
├── templates/
│   ├── index.html
│   ├── algorithm.html
│   └── ai.html
├── models/                       # Model dosyaları (git dışı)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── Doxyfile                      # Doxygen dokümantasyon yapılandırması
```

## Dokümantasyon Üretme

```bash
doxygen Doxyfile
```

HTML çıktısı `DoxygenAndGraphviz/html/index.html` konumunda oluşur.
