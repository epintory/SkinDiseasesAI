# main.py
from pathlib import Path
import base64

import numpy as np
import cv2
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from gradcam_utils import make_gradcam_heatmap, overlay_heatmap

# =========================
# Konfigurasi & path
# =========================

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODEL_PATH = BASE_DIR / "models" / "skin_disease_finetuned.h5"

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

app = FastAPI(title="Skin Disease AI - Backend")

# CORS: biar bisa diakses dari mana saja (nanti bisa dipersempit kalau perlu)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Load model fine-tuned
# =========================

print("Loading fine-tuned model...")
# compile=False supaya tidak perlu info optimizer/metrics dari training
model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
print("Model loaded.")
model.summary()


# =========================
# Util: preprocessing gambar
# =========================

def preprocess_image(file_bytes: bytes):
    """
    Baca bytes -> (img_bgr_asli, img_batch_normalized)

    - img_bgr_asli: BGR uint8, untuk ditampilkan & Grad-CAM overlay
    - img_batch_normalized: shape (1, 224, 224, 3), float32 [0..1]
    """
    npimg = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Gambar tidak dapat dibaca. Pastikan format JPG/PNG.")

    img_resized = cv2.resize(img_bgr, (224, 224))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype("float32") / 255.0
    img_batch = np.expand_dims(img_norm, axis=0)  # (1, 224, 224, 3)

    return img_bgr, img_batch


# =========================
# Endpoint basic
# =========================

@app.get("/health")
async def health():
    return {"status": "ok"}


# Serve frontend di root "/"
@app.get("/", include_in_schema=False)
async def serve_frontend():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=500, detail="index.html tidak ditemukan.")
    return FileResponse(index_file)


# =========================
# Endpoint prediksi
# =========================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    gradcam: bool = False,
):
    """
    Upload satu gambar lesi kulit.

    Query param:
      - gradcam=true  -> sertakan Grad-CAM (base64 PNG)
      - gradcam=false -> hanya probabilitas & label

    Response JSON:
    {
      "label": "nv",
      "probabilities": { "akiec": ..., "bcc": ..., ... },
      "gradcam": "..." | null
    }
    """
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="File kosong.")

        # 1) Preprocess
        orig_bgr, img_batch = preprocess_image(contents)

        # 2) Inference
        preds = model(img_batch, training=False).numpy()[0]  # (7,)
        probs = preds.astype(float)

        label_idx = int(np.argmax(probs))
        label = CLASS_NAMES[label_idx]

        prob_dict = {cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)}

        # 3) Grad-CAM (opsional)
        gradcam_b64 = None
        if gradcam:
            try:
                heatmap = make_gradcam_heatmap(
                    img_batch,
                    model,
                    backbone_layer_name="efficientnetb0",  # nama submodel di model fine-tuned
                    last_conv_layer_name="top_conv",       # last conv di EfficientNetB0
                )
                if heatmap is not None:
                    overlay = overlay_heatmap(orig_bgr, heatmap)
                    ok, buf = cv2.imencode(".png", overlay)
                    if ok:
                        gradcam_b64 = base64.b64encode(buf).decode("utf-8")
                    else:
                        print("Grad-CAM: gagal encode PNG")
                else:
                    print("Grad-CAM: heatmap None")
            except Exception as e:
                # Jangan gagalkan prediksi hanya karena Grad-CAM gagal
                print("Grad-CAM error:", e)
                gradcam_b64 = None

        return {
            "label": label,
            "probabilities": prob_dict,
            "gradcam": gradcam_b64,
        }

    except HTTPException:
        raise
    except Exception as e:
        print("Predict error:", e)
        raise HTTPException(status_code=500, detail=str(e))
