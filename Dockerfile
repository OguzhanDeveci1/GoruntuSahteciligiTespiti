FROM python:3.11-slim

WORKDIR /app

# OpenCV ve TensorFlow için sistem bağımlılıkları
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Bağımlılıkları kopyala ve yükle (cache için önce)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Uygulama dosyalarını kopyala
COPY app.py .
COPY templates/ templates/
COPY static/ static/

# Model dizini (docker-compose volume ile bağlanacak)
RUN mkdir -p models

EXPOSE 5000

ENV FLASK_ENV=production
ENV MODEL_PATH=/app/models/best_cnn_lstm_model.keras

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "app:app"]
