# backend/utils/preprocess.py
import cv2
import numpy as np
import tensorflow as tf

try:
    # TF 2.x
    from tensorflow.keras.applications.efficientnet import preprocess_input
except Exception:  # fallback kalau modul beda
    from keras.applications.efficientnet import preprocess_input


def load_and_preprocess_image_bgr(img_bgr: np.ndarray, target_size=(224, 224)) -> np.ndarray:
    """
    Terima gambar BGR dari cv2.imdecode, kembalikan tensor siap masuk EfficientNet.

    - Resize ke target_size
    - BGR -> RGB
    - preprocess_input (sama seperti saat training)
    - Tambah dimensi batch -> (1, H, W, 3)
    """
    if img_bgr is None:
        raise ValueError("Input image is None")

    # Resize
    img_resized = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_AREA)

    # BGR -> RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    # float32
    img_rgb = img_rgb.astype("float32")

    # EfficientNet preprocess (normalisasi + scaling internal)
    img_proc = preprocess_input(img_rgb)

    # Tambah dimensi batch
    img_batch = np.expand_dims(img_proc, axis=0)  # (1, H, W, 3)

    return img_batch
