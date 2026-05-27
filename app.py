import os
import io as _io
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageChops, ImageEnhance, ImageDraw, ImageFont

# TF 2.16+ ile gelen Keras 3.x — .keras formatını doğru okur
import keras

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

MODEL_PATH      = os.environ.get('MODEL_PATH',      'models/best_cnn_lstm_model.keras')
LSTM_MODEL_PATH = os.environ.get('LSTM_MODEL_PATH', 'models/Lstm_forgery_detector_model.keras')
PATCH_SIZE      = (224, 224)   # CNN+LSTM model giriş boyutu
LSTM_IMG_SIZE   = 256          # LSTM model giriş boyutu
LSTM_PATCH_SIZE = 32           # LSTM ısı haritası yama boyutu
LSTM_THRESHOLD  = 0.65         # kırmızı maske eşiği
MAX_DIM         = 1500

model       = None
lstm_model  = None
_uses_seq_dim = False


# ── LSTM modeli için gerekli özel katman ──────────────────────────────────────

class PatchExtractLayer(keras.layers.Layer):
    def __init__(self, patch_size=32, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        import tensorflow as tf
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        patches = tf.reshape(patches, [batch_size, -1, self.patch_size, self.patch_size, 3])
        return patches

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config


# ── model yükleme ─────────────────────────────────────────────────────────────

def load_model():
    global model, _uses_seq_dim
    if not os.path.exists(MODEL_PATH):
        print(f"[HATA] Model dosyası bulunamadı: {MODEL_PATH}")
        return
    try:
        model = keras.models.load_model(MODEL_PATH, compile=False)
        try:
            _uses_seq_dim = len(model.input_shape) == 5
        except Exception:
            _uses_seq_dim = False
        print(f"[OK] CNN+LSTM Model yüklendi | input_shape={model.input_shape} | seq_dim={_uses_seq_dim}")
    except Exception as e:
        print(f"[HATA] CNN+LSTM Model yüklenemedi: {e}")


def load_lstm_model():
    global lstm_model
    if not os.path.exists(LSTM_MODEL_PATH):
        print(f"[HATA] LSTM Model dosyası bulunamadı: {LSTM_MODEL_PATH}")
        return
    try:
        lstm_model = keras.models.load_model(
            LSTM_MODEL_PATH,
            compile=False,
            custom_objects={'PatchExtractLayer': PatchExtractLayer},
        )
        print(f"[OK] LSTM Model yüklendi | input_shape={lstm_model.input_shape}")
    except Exception as e:
        print(f"[HATA] LSTM Model yüklenemedi: {e}")


# ── yardımcılar ───────────────────────────────────────────────────────────────

def decode_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        # GIF ve OpenCV'nin desteklemediği formatlar için PIL fallback
        try:
            pil = Image.open(_io.BytesIO(file_bytes)).convert('RGB')
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    return img


def img_to_base64(img_bgr):
    if img_bgr is None or img_bgr.size == 0:
        return None
    ok, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode('utf-8') if ok else None


def _get_font(size):
    for p in [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
    ]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ── ELA (Colab'daki compute_ela_in_memory ile aynı) ──────────────────────────

def _ela(pil_img, quality=95, scale=15):
    """RAM üzerinde ELA — Colab kodundaki ile birebir aynı."""
    buf = _io.BytesIO()
    pil_img.convert('RGB').save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    compressed = Image.open(buf).convert('RGB')
    diff = ImageChops.difference(pil_img.convert('RGB'), compressed)
    return ImageEnhance.Brightness(diff).enhance(scale)


def _compute_ela_lstm(pil_rgb, quality=90):
    """
    Colab'daki compute_ela ile satır satır özdeş (dosya yerine BytesIO).

    Colab:  original.save(tmp, 'JPEG', quality)
            temporary = Image.open(tmp)          # .convert('RGB') YOK
            ela_image = ImageChops.difference(original, temporary)
            ela_image = ImageChops.constant(ela_image, scale)

    Döndürür:
        ela_constant — L-mod sabit görüntü (model girdisi, Colab ile özdeş)
        ela_viz      — gerçek ELA farkı, parlaklık artırılmış (ısı haritası görseli)
    """
    buf = _io.BytesIO()
    pil_rgb.save(buf, 'JPEG', quality=quality)   # Colab: original.save(tmp, 'JPEG', quality)
    buf.seek(0)
    temporary = Image.open(buf)                  # Colab: Image.open(tmp) — .convert('RGB') YOK

    ela_diff = ImageChops.difference(pil_rgb, temporary)
    extrema  = ela_diff.getextrema()
    max_diff = max(ex[1] for ex in extrema)
    if max_diff == 0: max_diff = 1
    scale = int(255 / max_diff)
    if scale == 0: scale = 1

    ela_constant = ImageChops.constant(ela_diff, scale)              # Colab ile birebir → L-mod
    ela_viz      = ImageEnhance.Brightness(ela_diff).enhance(scale)  # görsel için
    print(f"[DEBUG LSTM] max_diff={max_diff}, scale={scale}, model_input_pixel={scale/255.0:.4f}")
    return ela_constant, ela_viz


# ── 3 panelli sonuç görseli (Colab çıktısı gibi) ─────────────────────────────

def _create_result_panel(pil_orig, ela_img, prediction, is_fake):
    """
    Colab'daki test_single_image_fixed çıktısını taklit eder:
      Panel 1 → Orijinal Resim
      Panel 2 → Modelin Gördüğü ELA Filtresi
      Panel 3 → Sınıflandırma Kararı (metin)
    """
    PANEL_W  = 400
    PANEL_H  = 500
    HEADER_H = 46
    TITLE_H  = 42
    TOTAL_W  = PANEL_W * 3
    TOTAL_H  = HEADER_H + TITLE_H + PANEL_H

    canvas = Image.new('RGB', (TOTAL_W, TOTAL_H), (255, 255, 255))
    draw   = ImageDraw.Draw(canvas)

    # ── Üst debug şerit ───────────────────────────────────────────────────────
    draw.rectangle([0, 0, TOTAL_W, HEADER_H], fill=(18, 18, 18))
    hdr_font = _get_font(15)
    draw.text(
        (14, HEADER_H // 2),
        f"[DEBUG] Model Tahmin Skoru: {prediction:.6f}"
        f"  (1'e yakınsa Sahte, 0'a yakınsa Orijinal)",
        fill=(80, 255, 80), font=hdr_font, anchor="lm"
    )

    # ── Panel ayraçları ───────────────────────────────────────────────────────
    sep_color = (200, 200, 200)
    draw.line([(PANEL_W,   HEADER_H), (PANEL_W,   TOTAL_H)], fill=sep_color, width=1)
    draw.line([(PANEL_W*2, HEADER_H), (PANEL_W*2, TOTAL_H)], fill=sep_color, width=1)
    draw.line([(0, HEADER_H+TITLE_H), (TOTAL_W, HEADER_H+TITLE_H)], fill=sep_color, width=1)

    # ── Panel başlıkları ──────────────────────────────────────────────────────
    title_font = _get_font(17)
    titles = ["Orijinal Resim", "Modelin Gördüğü ELA Filtresi", "Sınıflandırma Kararı"]
    for i, t in enumerate(titles):
        draw.text(
            (PANEL_W * i + PANEL_W // 2, HEADER_H + TITLE_H // 2),
            t, fill=(30, 30, 30), font=title_font, anchor="mm"
        )

    img_y0 = HEADER_H + TITLE_H   # görsellerin başladığı y

    # ── Panel 1: Orijinal resim ───────────────────────────────────────────────
    orig = pil_orig.copy()
    orig.thumbnail((PANEL_W - 16, PANEL_H - 16), Image.LANCZOS)
    canvas.paste(orig,
                 (PANEL_W * 0 + (PANEL_W - orig.width) // 2,
                  img_y0 + (PANEL_H - orig.height) // 2))

    # ── Panel 2: ELA filtresi ─────────────────────────────────────────────────
    ela = ela_img.copy()
    ela.thumbnail((PANEL_W - 16, PANEL_H - 16), Image.LANCZOS)
    canvas.paste(ela,
                 (PANEL_W * 1 + (PANEL_W - ela.width) // 2,
                  img_y0 + (PANEL_H - ela.height) // 2))

    # ── Panel 3: Karar metni ──────────────────────────────────────────────────
    dec_font = _get_font(26)
    sub_font = _get_font(22)

    if is_fake:
        line1, line2 = "KARAR: SAHTE", f"Güven: %{prediction * 100:.1f}"
        color = (180, 0, 0)
    else:
        line1, line2 = "KARAR: ORİJİNAL", f"Güven: %{(1 - prediction) * 100:.1f}"
        color = (0, 130, 0)

    tx = PANEL_W * 2 + 28
    ty = img_y0 + (PANEL_H - 70) // 2
    draw.text((tx, ty),      line1, fill=color, font=dec_font)
    draw.text((tx, ty + 40), line2, fill=color, font=sub_font)

    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


# ── Copy-Move tespiti — genel (SIFT, ORB, AKAZE) ─────────────────────────────

def _run_copy_move(img, detector, norm):
    """Colab'daki compare_algorithms mantığı: BFMatcher + Lowe 0.7 + RANSAC."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, des = detector.detectAndCompute(gray, None)

    if des is None or len(kp) < 10:
        return img, "Yeterli anahtar nokta bulunamadı.", 0, False

    bf = cv2.BFMatcher(norm)
    matches = bf.knnMatch(des, des, k=3)

    points1, points2, good = [], [], []
    for m in matches:
        if len(m) < 3:
            continue
        if m[1].distance < 0.7 * m[2].distance:
            p1, p2 = kp[m[1].queryIdx].pt, kp[m[1].trainIdx].pt
            if np.linalg.norm(np.array(p1) - np.array(p2)) > 15:
                points1.append(p1); points2.append(p2); good.append(m[1])

    if len(points1) > 10:
        src = np.float32(points1).reshape(-1, 1, 2)
        dst = np.float32(points2).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if mask is not None:
            finals = [good[i] for i in range(len(mask)) if mask[i] == 1]
            if len(finals) > 5:
                out = cv2.drawMatches(img, kp, img, kp, finals, None,
                                      matchColor=(0, 255, 100),
                                      singlePointColor=(255, 100, 0),
                                      flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                return out, f"Sahtecilik Tespit Edildi! {len(finals)} eşleşen bölge bulundu.", len(finals), True

    return img, "Görüntü orijinal görünüyor. Kopyalanmış bölge bulunamadı.", len(good), False


def run_sift_detection(img):
    return _run_copy_move(img, cv2.SIFT_create(), cv2.NORM_L2)


def run_orb_detection(img):
    return _run_copy_move(img, cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING)


def run_akaze_detection(img):
    return _run_copy_move(img, cv2.AKAZE_create(), cv2.NORM_HAMMING)


# ── SURF (CENSURE + BRIEF) Copy-Move tespiti ──────────────────────────────────

def run_surf_detection(img):
    """
    SURF benzeri Copy-Move tespiti: CENSURE (STAR) + BRIEF + Hamming öz-eşleştirme.
    Çıktı: Colab ile aynı 2 panel — sol: eşleşme çizgileri, sağ: ikili sahtecilik maskesi.

    KRİTİK: BRIEF.extract() kenara yakın keypoint'leri eler. Doğru hizalama için
    slicing (keypoints[:N]) değil brief_extractor.mask kullanılmalıdır; aksi hâlde
    descriptor↔keypoint eşlemesi bozulur ve eşleşmeler kaçırılır.
    """
    try:
        from skimage.feature import CENSURE, BRIEF
        from scipy.spatial.distance import cdist
    except ImportError:
        return img, "SURF için gerekli kütüphaneler yüklü değil (scikit-image, scipy).", 0, False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. CENSURE ile anahtar nokta tespiti
    detector = CENSURE(min_scale=1, max_scale=5, mode='STAR')
    detector.detect(gray)
    keypoints = detector.keypoints  # shape: (N, 2) — [[row, col], ...]

    if len(keypoints) < 10:
        return img, "Yeterli anahtar nokta bulunamadı.", 0, False

    # 2. BRIEF ile betimleyici çıkarma — mask ile doğru hizalama
    brief_extractor = BRIEF(patch_size=49)
    brief_extractor.extract(gray, keypoints)
    descriptors = brief_extractor.descriptors

    # mask: hangi keypoint'lerin başarıyla betimlenebildiğini gösterir
    if hasattr(brief_extractor, 'mask') and brief_extractor.mask is not None:
        valid_keypoints = keypoints[brief_extractor.mask]
    else:
        valid_keypoints = keypoints[:len(descriptors)]

    if len(descriptors) < 10:
        return img, "Yeterli betimleyici üretilemedi.", 0, False

    # 3. Hamming mesafesiyle görsel-içi öz-eşleştirme (Colab ile özdeş)
    distance_matrix = cdist(descriptors, descriptors, metric='hamming')
    np.fill_diagonal(distance_matrix, np.inf)

    HAMMING_THRESHOLD = 0.18
    MIN_PIXEL_DIST    = 40

    matches = []
    for i in range(len(valid_keypoints)):
        nearest_idx = int(np.argmin(distance_matrix[i]))
        min_dist = distance_matrix[i][nearest_idx]
        if min_dist < HAMMING_THRESHOLD:
            p1 = valid_keypoints[i]
            p2 = valid_keypoints[nearest_idx]
            pixel_dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
            if pixel_dist > MIN_PIXEL_DIST:
                if (nearest_idx, i) not in matches:
                    matches.append((i, nearest_idx))

    match_count = len(matches)
    is_fake     = match_count > 5

    src_pts = [valid_keypoints[i] for i, _ in matches]
    dst_pts = [valid_keypoints[j] for _, j in matches]

    # 4. Sol panel: orijinal görsel + kırmızı çizgiler + sarı noktalar (Colab sol panel)
    left_panel = img.copy()
    for pt1, pt2 in zip(src_pts, dst_pts):
        cv2.line(left_panel,
                 (int(pt1[1]), int(pt1[0])),
                 (int(pt2[1]), int(pt2[0])),
                 (0, 0, 255), 2)           # kırmızı çizgi
        cv2.circle(left_panel, (int(pt1[1]), int(pt1[0])), 5, (0, 255, 255), -1)  # sarı
        cv2.circle(left_panel, (int(pt2[1]), int(pt2[0])), 5, (0, 255, 255), -1)

    result_img = left_panel

    if is_fake:
        msg = f"Sahtecilik Tespit Edildi! {match_count} eşleşen bölge bulundu."
    else:
        msg = "Görüntü orijinal görünüyor. Kopyalanmış bölge bulunamadı."

    return result_img, msg, match_count, is_fake


# ── LSTM sonuç paneli (3 panel: Orijinal | ELA | Isı Haritası) ───────────────

def _create_lstm_result_panel(pil_orig, ela_img, blended_img, prediction, is_fake):
    PANEL_W  = 400
    PANEL_H  = 500
    HEADER_H = 46
    TITLE_H  = 42
    TOTAL_W  = PANEL_W * 3
    TOTAL_H  = HEADER_H + TITLE_H + PANEL_H

    canvas = Image.new('RGB', (TOTAL_W, TOTAL_H), (255, 255, 255))
    draw   = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, TOTAL_W, HEADER_H], fill=(18, 18, 18))
    hdr_font = _get_font(15)
    label = 'SAHTE' if is_fake else 'ORİJİNAL'
    draw.text(
        (14, HEADER_H // 2),
        f"[LSTM] Tahmin Skoru: {prediction:.6f}  → {label}"
        f"  (1'e yakınsa Sahte, 0'a yakınsa Orijinal)",
        fill=(80, 200, 255), font=hdr_font, anchor="lm",
    )

    sep_color = (200, 200, 200)
    draw.line([(PANEL_W,   HEADER_H), (PANEL_W,   TOTAL_H)], fill=sep_color, width=1)
    draw.line([(PANEL_W*2, HEADER_H), (PANEL_W*2, TOTAL_H)], fill=sep_color, width=1)
    draw.line([(0, HEADER_H+TITLE_H), (TOTAL_W, HEADER_H+TITLE_H)], fill=sep_color, width=1)

    title_font = _get_font(17)
    for i, t in enumerate(["Orijinal Resim", "ELA Filtresi (Q90)", "Sahtecilik Isı Haritası"]):
        draw.text(
            (PANEL_W * i + PANEL_W // 2, HEADER_H + TITLE_H // 2),
            t, fill=(30, 30, 30), font=title_font, anchor="mm",
        )

    img_y0 = HEADER_H + TITLE_H
    for idx, src in enumerate([pil_orig, ela_img, blended_img]):
        thumb = src.copy()
        thumb.thumbnail((PANEL_W - 16, PANEL_H - 16), Image.LANCZOS)
        canvas.paste(
            thumb,
            (PANEL_W * idx + (PANEL_W - thumb.width) // 2,
             img_y0 + (PANEL_H - thumb.height) // 2),
        )

    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


# ── LSTM tespiti: PIL tabanlı, Colab predict_and_localize ile özdeş ──────────

def run_lstm_detection(raw_bytes):
    """
    Colab'daki predict_and_localize mantığını web ortamına taşır.
    raw_bytes: yüklenen dosyanın ham byte dizisi.

    Colab okuma yolu:  Image.open(path).convert('RGB')
    Yerel okuma yolu:  Image.open(BytesIO(raw_bytes)).convert('RGB')
    cv2 hiç kullanılmaz — JPEG decoder farkından kaynaklanan piksel sapması önlenir.

    ÖNEMLİ: ELA orijinal çözünürlükte hesaplanmalı (Colab bunu yeniden boyutlandırmıyor).
    Colab'da resize yokken yerel kodda yapılması max_diff'i değiştirip yanlış tahmine yol açar.
    """
    if lstm_model is None:
        return None, "LSTM modeli yüklenemedi.", 0.0, False

    try:
        # ── 1. Görüntü okuma (Colab: Image.open(path).convert('RGB')) ─────────
        # Colab resize YAPMIYOR — orijinal boyutta ELA hesaplar
        pil_orig = Image.open(_io.BytesIO(raw_bytes)).convert('RGB')
        orig_w, orig_h = pil_orig.size
        print(f"[DEBUG LSTM] Görüntü boyutu: {orig_w}x{orig_h}")

        # ── 2. ELA (Colab compute_ela ile satır satır özdeş) ──────────────────
        ela_constant, ela_viz = _compute_ela_lstm(pil_orig)

        # ── 3. Model girdisi (Colab predict_and_localize ile özdeş) ──────────
        # Colab: ela_img.resize((IMG_SIZE, IMG_SIZE)).convert('RGB')
        # Squash resize — kırpma yok, en-boy oranı değişir
        ela_resized = ela_constant.resize((LSTM_IMG_SIZE, LSTM_IMG_SIZE)).convert('RGB')

        # Colab: img_to_array(ela_resized) / 255.0  →  np.array / 255.0 ile özdeş
        img_array = np.array(ela_resized, dtype=np.float32) / 255.0   # (256,256,3)
        img_tensor = np.expand_dims(img_array, axis=0)                 # (1,256,256,3)

        # Colab: model.predict(img_tensor)[0][0]
        prediction = float(lstm_model.predict(img_tensor, verbose=0)[0][0])
        print(f"[DEBUG] LSTM Tahmin Skoru: {prediction:.6f} "
              f"(1'e yakınsa Sahte, 0'a yakınsa Orijinal)")

        is_fake    = prediction > 0.5
        confidence = prediction if is_fake else (1.0 - prediction)

        # ── 4. Isı haritası: Colab ile birebir — ela_resized (sabit) kullanılır ─
        # Colab: ela_np = np.array(ela_resized)  ← sabit görüntü, ela_viz DEĞİL
        ela_np = np.array(ela_resized, dtype=np.float32)

        grid    = LSTM_IMG_SIZE // LSTM_PATCH_SIZE  # 8×8
        heatmap = np.zeros((grid, grid), dtype=np.float32)
        for i in range(grid):
            for j in range(grid):
                y1, y2 = i * LSTM_PATCH_SIZE, (i + 1) * LSTM_PATCH_SIZE
                x1, x2 = j * LSTM_PATCH_SIZE, (j + 1) * LSTM_PATCH_SIZE
                patch = ela_np[y1:y2, x1:x2]
                heatmap[i, j] = np.mean(patch) / 255.0  # Colab: np.mean(patch) / 255.0

        # Colab: heatmap = heatmap / np.max(heatmap)
        # Sabit görüntü → tüm yamalar aynı değer → normalize sonrası hepsi 1.0
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)

        # Colab: mask.resize((orig_width, orig_height), Image.Resampling.BILINEAR)
        mask    = Image.fromarray(
            (heatmap * 255).astype(np.uint8)
        ).resize((orig_w, orig_h), Image.Resampling.BILINEAR)

        # Colab: mask_np = np.array(mask)  ← uint8, 0-255
        # Colab: overlay[mask_np > (THRESHOLD * 255)] = [255, 0, 0]
        mask_np = np.array(mask)   # uint8, Colab ile özdeş
        orig_np = np.array(pil_orig)
        overlay = orig_np.copy()
        overlay[mask_np > (LSTM_THRESHOLD * 255)] = [255, 0, 0]  # Colab ile birebir

        # Colab: Image.blend(orig_img, Image.fromarray(overlay), alpha=0.4)
        blended = Image.blend(pil_orig, Image.fromarray(overlay), alpha=0.4)

        # Panel 2: ela_viz (görsel ELA farkı) → kullanıcıya bilgi verir
        # Panel 3: blended (Colab ile özdeş kırmızı maske)
        result_img = _create_lstm_result_panel(pil_orig, ela_viz, blended, prediction, is_fake)

        msg = (f"KARAR: SAHTE — LSTM Skoru: {prediction:.4f}, Güven: %{confidence*100:.1f}"
               if is_fake else
               f"KARAR: ORİJİNAL — LSTM Skoru: {prediction:.4f}, Güven: %{confidence*100:.1f}")

        return result_img, msg, confidence, is_fake

    except Exception as e:
        import traceback; traceback.print_exc()
        return None, f"LSTM tahmin hatası: {str(e)}", 0.0, False


# ── AI tespiti: ELA + tek görüntü sınıflandırma (Colab ile aynı) ─────────────

def run_ai_detection(img_bgr):
    if model is None:
        return img_bgr, "AI modeli yüklenemedi.", 0.0, False

    h, w = img_bgr.shape[:2]

    # Çok büyük görselleri küçült
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))

    try:
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        # Colab: compute_ela_in_memory — tam görüntü üzerinde ELA
        ela_full = _ela(pil_img)

        # Colab: ela_resized = ela_img.resize(target_size)
        ela_resized = ela_full.resize(PATCH_SIZE)
        img_array   = np.array(ela_resized, dtype=np.float32) / 255.0
        img_array   = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

        if _uses_seq_dim:
            img_array = np.expand_dims(img_array, axis=1)  # (1,1,224,224,3)

        # Colab: prediction = model.predict(img_array, verbose=0)[0][0]
        preds      = np.array(model.predict(img_array, verbose=0))
        prediction = float(preds.flatten()[0])

        print(f"[DEBUG] Model Tahmin Skoru: {prediction:.6f} "
              f"(1'e yakınsa Sahte, 0'a yakınsa Orijinal)")

        is_fake    = prediction > 0.5
        confidence = prediction if is_fake else (1.0 - prediction)

        result_img = _create_result_panel(pil_img, ela_full, prediction, is_fake)

        if is_fake:
            msg = f"KARAR: SAHTE — Model skoru: {prediction:.4f}, Güven: %{confidence*100:.1f}"
        else:
            msg = f"KARAR: ORİJİNAL — Model skoru: {prediction:.4f}, Güven: %{confidence*100:.1f}"

        return result_img, msg, confidence, is_fake

    except Exception as e:
        import traceback
        traceback.print_exc()
        return img_bgr, f"Tahmin hatası: {str(e)}", 0.0, False


# ── Flask rotaları ────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/algorithm')
def algorithm_page():
    return render_template('algorithm.html')

@app.route('/ai')
def ai_page():
    return render_template(
        'ai.html',
        model_loaded=model is not None,
        lstm_model_loaded=lstm_model is not None,
    )

@app.route('/api/algorithm', methods=['POST'])
def api_algorithm():
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'error': 'Görüntü dosyası bulunamadı.'}), 400
    try:
        raw = request.files['image'].read()
        img = decode_image(raw)
        if img is None:
            return jsonify({'error': 'Görüntü okunamadı.'}), 400

        results = {}
        for name, fn in [('SIFT',  run_sift_detection),
                          ('ORB',   run_orb_detection),
                          ('AKAZE', run_akaze_detection),
                          ('SURF',  run_surf_detection)]:
            try:
                res_img, msg, count, fake = fn(img.copy())
                results[name] = {
                    'result_image': img_to_base64(res_img),
                    'message':      msg,
                    'match_count':  count,
                    'is_fake':      fake,
                }
            except Exception as e:
                results[name] = {'error': str(e)}

        return jsonify({'algorithms': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai', methods=['POST'])
def api_ai():
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'error': 'Görüntü dosyası bulunamadı.'}), 400
    try:
        img = decode_image(request.files['image'].read())
        if img is None:
            return jsonify({'error': 'Görüntü okunamadı.'}), 400
        result_img, message, confidence, is_fake = run_ai_detection(img)
        return jsonify({
            'result_image': img_to_base64(result_img),
            'message': message,
            'confidence': confidence,
            'is_fake': is_fake,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/lstm', methods=['POST'])
def api_lstm():
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'error': 'Görüntü dosyası bulunamadı.'}), 400
    try:
        raw_bytes = request.files['image'].read()
        result_img, message, confidence, is_fake = run_lstm_detection(raw_bytes)
        if result_img is None:
            return jsonify({'error': message}), 500
        return jsonify({
            'result_image': img_to_base64(result_img),
            'message': message,
            'confidence': confidence,
            'is_fake': is_fake,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'cnn_lstm_loaded': model is not None,
        'lstm_loaded': lstm_model is not None,
    })


# Gunicorn modülü import ettiğinde de çalışsın
load_model()
load_lstm_model()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
