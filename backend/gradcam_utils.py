# backend/gradcam_utils.py
import numpy as np
import tensorflow as tf
import cv2


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    backbone_layer_name: str = "efficientnetb0",
    last_conv_layer_name: str = "top_conv",
):
    """
    img_array : np.ndarray shape (1, 224, 224, 3) — sudah di-preprocess_input
    model     : full Keras model (input gambar -> 7 kelas)

    Return:
    - heatmap (np.ndarray 2D [0..1]) atau None jika terjadi error.
    """
    try:
        # Ambil submodel EfficientNetB0 dari model utama
        backbone = model.get_layer(backbone_layer_name)
        last_conv_layer = backbone.get_layer(last_conv_layer_name)
    except Exception as e:
        print("Grad-CAM error: tidak bisa menemukan layer backbone/conv:", e)
        return None

    try:
        # Build model baru: input = model.input, output = (feature_map, pred)
        grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[last_conv_layer.output, model.output],
        )

        img_tensor = tf.convert_to_tensor(img_array)

        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor)
            pred_index = tf.argmax(preds[0])
            pred_output = preds[:, pred_index]

        grads = tape.gradient(pred_output, conv_outputs)
        if grads is None:
            print("Grad-CAM error: gradient None")
            return None

        # Global average pooling channel-wise
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]  # (H, W, C)
        heatmap = tf.reduce_sum(pooled_grads * conv_outputs, axis=-1)

        # ReLU + normalisasi [0,1]
        heatmap = tf.nn.relu(heatmap)
        max_val = tf.reduce_max(heatmap) + 1e-8
        heatmap = heatmap / max_val

        return heatmap.numpy()

    except Exception as e:
        print("Grad-CAM error: Exception encountered when calling grad_model:", e)
        return None


def overlay_heatmap(img_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    img_bgr : uint8 BGR (asli cv2)
    heatmap : np.ndarray [0..1]
    return  : uint8 BGR dengan heatmap ditumpuk
    """
    if heatmap is None:
        return img_bgr

    h, w = img_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlaid = cv2.addWeighted(img_bgr, 1.0 - alpha, heatmap_color, alpha, 0)
    return overlaid
