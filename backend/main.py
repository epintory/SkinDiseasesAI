# main.py
from pathlib import Path

import numpy as np
import cv2
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# =========================
# Konfigurasi & path
# =========================

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODEL_PATH = BASE_DIR / "models" / "skin_disease_finetuned.h5"

# Urutan kelas harus sama dengan urutan output layer model
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_FULL_NAMES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma (Bowen's disease)",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

app = FastAPI(title="Skin Disease AI - Backend")

# CORS: biar bisa diakses dari mana saja (nanti boleh dipersempit ke domain Netlify-mu)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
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


# =========================
# Util: preprocessing gambar
# =========================

def preprocess_image(file_bytes: bytes):
    """
    Baca bytes -> (img_bgr_asli, img_batch_normalized)

    - img_bgr_asli: BGR uint8, kalau kamu butuh disimpan/ditampilkan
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
):
    """
    Upload satu gambar lesi kulit.

    Body:
      - file: gambar (JPG/PNG)

    Response JSON:
    {
      "label": "nv",
      "label_full": "Melanocytic nevi",
      "probabilities": {
        "akiec": 0.01,
        "bcc": 0.02,
        ...
        "vasc": 0.03
      }
    }
    """
    # Validasi tipe file basic
    if file.content_type is not None and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"File harus berupa gambar, bukan '{file.content_type}'.",
        )

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="File kosong.")

        # 1) Preprocess
        _, img_batch = preprocess_image(contents)

        # 2) Inference
        preds = model(img_batch, training=False).numpy()[0]  # (7,)
        probs = preds.astype(float)  # asumsikan output layer sudah softmax

        # 3) Ambil label utama
        label_idx = int(np.argmax(probs))
        label = CLASS_NAMES[label_idx]
        label_full = CLASS_FULL_NAMES.get(label, label)

        # 4) Bentuk dict probabilitas
        prob_dict = {
            cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)
        }

        return {
            "label": label,            # contoh: "mel"
            "label_full": label_full,  # contoh: "Melanoma"
            "probabilities": prob_dict,
        }

    except HTTPException:
        # re-raise error yang memang HTTPException
        raise
    except Exception as e:
        print("Predict error:", e)
        raise HTTPException(status_code=500, detail="Terjadi error saat prediksi.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
