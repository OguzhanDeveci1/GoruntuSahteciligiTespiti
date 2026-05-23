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
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Bağımlılıkları önce kopyala (Docker cache katmanı)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Uygulama dosyaları
COPY app.py .
COPY templates/ templates/
COPY static/ static/

# Model — doğrudan image içine gömülür (volume mount gerekmiyor)
COPY models/ models/

EXPOSE 5000

ENV FLASK_ENV=production
ENV MODEL_PATH=/app/models/best_cnn_lstm_model.keras
ENV LSTM_MODEL_PATH=/app/models/Lstm_forgery_detector_model.keras

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "300", "app:app"]
