// frontend/scripts.js

const API_URL = "http://127.0.0.1:8000/predict";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const predictBtn = document.getElementById("predict-btn");
const statusText = document.getElementById("status-text");
const previewImg = document.getElementById("preview-img");
const predLabelEl = document.getElementById("pred-label");
const probListEl = document.getElementById("prob-list");
const explainTextEl = document.getElementById("explain-text");
const gradcamToggle = document.getElementById("gradcam-toggle");
const downloadGradcamBtn = document.getElementById("download-gradcam-btn");

let currentFile = null;
let currentGradcamB64 = null;

// ----------------------------------
// Helper: set status text
// ----------------------------------
function setStatus(message) {
  statusText.textContent = message;
}

// ----------------------------------
// Upload area interactions
// ----------------------------------
dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});

dropzone.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  handleSelectedFile(file);
});

fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  handleSelectedFile(file);
});

function handleSelectedFile(file) {
  if (!file) return;

  if (!file.type.startsWith("image/")) {
    setStatus("File yang dipilih bukan gambar. Gunakan JPG/PNG.");
    predictBtn.disabled = true;
    return;
  }

  currentFile = file;

  // Preview
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImg.src = ev.target.result;
    previewImg.style.display = "block";
  };
  reader.readAsDataURL(file);

  setStatus("Gambar siap diprediksi. Klik tombol Predict.");
  predictBtn.disabled = false;

  // Reset hasil sebelumnya
  predLabelEl.textContent = "-";
  probListEl.innerHTML =
    '<p class="placeholder-text">Probabilitas tiap kelas akan tampil di sini setelah prediksi.</p>';
  explainTextEl.textContent = "Belum ada prediksi. Upload gambar dan jalankan kembali.";
  currentGradcamB64 = null;
  downloadGradcamBtn.disabled = true;
}

// ----------------------------------
// Predict button
// ----------------------------------
predictBtn.addEventListener("click", async () => {
  if (!currentFile) {
    setStatus("Pilih gambar terlebih dahulu.");
    return;
  }

  predictBtn.disabled = true;
  setStatus("Memproses gambar dan menjalankan model...");

  const formData = new FormData();
  formData.append("file", currentFile);

  const gradcamEnabled = gradcamToggle.checked;
  const url = `${API_URL}?gradcam=${gradcamEnabled ? "true" : "false"}`;

  try {
    const res = await fetch(url, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const text = await res.text();
      console.error("Response error:", text);
      setStatus("Terjadi error dari server. Cek log backend.");
      probListEl.innerHTML =
        '<p class="placeholder-text">Gagal memprediksi.</p>';
      explainTextEl.textContent = "Terjadi error saat memproses gambar.";
      return;
    }

    const data = await res.json();
    renderResult(data);
    setStatus("Selesai. Kamu bisa coba gambar lain.");
  } catch (err) {
    console.error(err);
    setStatus("Terjadi error jaringan. Pastikan backend FastAPI berjalan.");
    probListEl.innerHTML =
      '<p class="placeholder-text">Gagal memprediksi.</p>';
    explainTextEl.textContent = "Terjadi error saat memproses gambar.";
  } finally {
    predictBtn.disabled = false;
  }
});

// ----------------------------------
// Render result ke UI
// ----------------------------------
function renderResult(data) {
  const label = data.label || "-";
  const probs = data.probabilities || {};

  predLabelEl.textContent = label.toUpperCase();

  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);

  // === Grad-CAM preview/download ===
  currentGradcamB64 = data.gradcam || null;
  if (currentGradcamB64) {
    downloadGradcamBtn.disabled = false;
  } else {
    downloadGradcamBtn.disabled = true;
  }

  // List probabilitas + bar
  let html = "";
  for (const [cls, p] of entries) {
    const pct = (p * 100).toFixed(2);
    html += `
      <div class="prob-row">
        <div class="prob-label">${cls.toUpperCase()}</div>
        <div class="prob-bar-container">
          <div class="prob-bar" style="width:${pct}%;"></div>
        </div>
        <div class="prob-pct">${pct}%</div>
      </div>
    `;
  }

  probListEl.innerHTML = html;

  // Penjelasan singkat model
  if (entries.length > 0) {
    const [topCls, topProb] = entries[0];
    const second = entries[1] || null;
    const topPct = (topProb * 100).toFixed(2);
    let text = `Model memilih kelas ${topCls.toUpperCase()} dengan probabilitas sekitar ${topPct}%.`;

    if (second) {
      const [secondCls, secondProb] = second;
      const secondPct = (secondProb * 100).toFixed(2);
      const diff = (topProb - secondProb) * 100;
      const diffPct = Math.abs(diff).toFixed(2);

      text += ` Pilihan kedua terdekat adalah ${secondCls.toUpperCase()} (${secondPct}%). Selisih antara dua kelas teratas sekitar ${diffPct}%, sehingga tingkat keyakinan model dapat dikatakan ${
        diff < 10 ? "rendah" : "cukup"
      }.`;
    }

    text +=
      " Nilai probabilitas ini mencerminkan seberapa mirip pola tekstur, warna, dan bentuk lesi pada gambar dengan contoh di dataset pelatihan, namun tidak dapat digunakan sebagai diagnosis medis.";

    explainTextEl.textContent = text;
  } else {
    explainTextEl.textContent =
      "Model tidak mengembalikan probabilitas yang valid.";
  }
}

// ----------------------------------
// Download Grad-CAM
// ----------------------------------
downloadGradcamBtn.addEventListener("click", () => {
  if (!currentGradcamB64) return;

  const link = document.createElement("a");
  link.href = "data:image/jpeg;base64," + currentGradcamB64;
  link.download = "gradcam_overlay.jpg";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
});
