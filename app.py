import os
import io
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from PIL import Image
import tensorflow as tf

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

MODEL_PATH = os.environ.get('MODEL_PATH', 'models/best_cnn_lstm_model.keras')
model = None


def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"Model yüklendi: {MODEL_PATH}")
        except Exception as e:
            print(f"Model yüklenemedi: {e}")
    else:
        print(f"Model dosyası bulunamadı: {MODEL_PATH}")


def decode_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def img_to_base64(img_bgr):
    _, buffer = cv2.imencode('.jpg', img_bgr)
    return base64.b64encode(buffer).decode('utf-8')


def run_sift_detection(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(gray, None)

    if des is None or len(kp) < 10:
        return img, "Yeterli anahtar nokta bulunamadı.", 0, False

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des, des, k=3)

    points1, points2, good_matches = [], [], []
    for m in matches:
        if len(m) < 3:
            continue
        if m[1].distance < 0.6 * m[2].distance:
            p1 = kp[m[1].queryIdx].pt
            p2 = kp[m[1].trainIdx].pt
            if np.linalg.norm(np.array(p1) - np.array(p2)) > 20:
                points1.append(p1)
                points2.append(p2)
                good_matches.append(m[1])

    if len(points1) > 10:
        src = np.float32(points1).reshape(-1, 1, 2)
        dst = np.float32(points2).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        if mask is not None:
            final_matches = [good_matches[i] for i in range(len(mask)) if mask[i] == 1]
            if len(final_matches) > 5:
                result_img = cv2.drawMatches(
                    img, kp, img, kp, final_matches, None,
                    matchColor=(0, 255, 100),
                    singlePointColor=(255, 100, 0),
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                )
                return result_img, f"Sahtecilik Tespit Edildi! {len(final_matches)} eşleşen bölge bulundu.", len(final_matches), True

    return img, "Görüntü orijinal görünüyor. Kopyalanmış bölge bulunamadı.", len(good_matches), False


def run_ai_detection(img):
    if model is None:
        return None, "AI modeli yüklenemedi.", 0.0, False

    target_size = (128, 128)
    img_resized = cv2.resize(img, target_size)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)

    # CNN-LSTM modeli için sequence boyutu ekle
    img_seq = np.expand_dims(img_batch, axis=1)

    try:
        prediction = model.predict(img_seq, verbose=0)
        score = float(prediction[0][0])
        is_fake = score > 0.5
        confidence = score if is_fake else (1.0 - score)
        label = "Sahte" if is_fake else "Orijinal"
        message = f"Görüntü {label} olarak sınıflandırıldı. Güven: %{confidence * 100:.1f}"
        return img, message, confidence, is_fake
    except Exception as e:
        return img, f"Tahmin hatası: {str(e)}", 0.0, False


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/algorithm')
def algorithm_page():
    return render_template('algorithm.html')


@app.route('/ai')
def ai_page():
    model_loaded = model is not None
    return render_template('ai.html', model_loaded=model_loaded)


@app.route('/api/algorithm', methods=['POST'])
def api_algorithm():
    if 'image' not in request.files:
        return jsonify({'error': 'Görüntü dosyası bulunamadı.'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi.'}), 400

    try:
        img_bytes = file.read()
        img = decode_image(img_bytes)

        if img is None:
            return jsonify({'error': 'Görüntü okunamadı.'}), 400

        result_img, message, match_count, is_fake = run_sift_detection(img)
        result_b64 = img_to_base64(result_img)

        return jsonify({
            'result_image': result_b64,
            'message': message,
            'match_count': match_count,
            'is_fake': is_fake
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/ai', methods=['POST'])
def api_ai():
    if 'image' not in request.files:
        return jsonify({'error': 'Görüntü dosyası bulunamadı.'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi.'}), 400

    try:
        img_bytes = file.read()
        img = decode_image(img_bytes)

        if img is None:
            return jsonify({'error': 'Görüntü okunamadı.'}), 400

        result_img, message, confidence, is_fake = run_ai_detection(img)
        result_b64 = img_to_base64(result_img)

        return jsonify({
            'result_image': result_b64,
            'message': message,
            'confidence': confidence,
            'is_fake': is_fake
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None
    })


if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=False)
