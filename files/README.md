# 📚 MODUL 2 — Object Detection, Segmentation & Transfer Learning
# Praktikum Machine Learning — Panduan Lengkap

---

## 🗂️ DAFTAR FILE

| File | Isi |
|------|-----|
| `00_install.bat` | Script install semua library (Windows) |
| `01_studi_pendahuluan_Q1-Q5.md` | **Jawaban Q1–Q5** (Studi Pendahuluan) |
| `02_jawaban_analisis_A1-FA5.md` | **Jawaban A1–FA5** (Tugas Analisis) |
| `03_analysis_A1_backbone_compare.py` | Kode perbandingan ResNet-18 vs EfficientNet-B0 |
| `04_analysis_A2_freezing_compare.py` | Kode Linear Probing vs Full Fine-tuning |
| `05_analysis_A3_detection_head_orientation.py` | Kode DetectionHead + orientasi |
| `06_lab1_faster_rcnn.py` | **Lab 1**: Fine-tuning Faster R-CNN |
| `07_lab2_fastapi_gui.py` | **Lab 2**: FastAPI server + Tkinter GUI (generator) |
| `08_lab3_face_recognition.py` | **Lab 3**: Face Recognition dengan InsightFace |

---

## 🚀 CARA MENJALANKAN

### Step 1 — Install Library

**Windows:**
```
Klik 2x: 00_install.bat
```

**Manual / Linux / Mac:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip3 install timm
pip3 install fastapi uvicorn python-multipart pillow
pip3 install insightface onnxruntime opencv-python
pip install numpy matplotlib scikit-learn requests
```

> ⚠️ Kalau tidak punya CUDA (GPU NVIDIA), ganti cu118 ke cpu:
> `pip3 install torch torchvision torchaudio`

---

### Step 2 — Tugas Analisis A1 (Perbandingan Backbone)

```bash
python3 03_analysis_A1_backbone_compare.py
```

**Output yang diharapkan:**
- Tabel perbandingan parameter, FLOPs, latency, model size
- Output shape dari feature map EfficientNet (TIMM)
- Kesimpulan backbone terbaik untuk mobile

---

### Step 3 — Tugas Analisis A2 (Freezing Strategy)

```bash
python3 04_analysis_A2_freezing_compare.py
```

**Output yang diharapkan:**
- Download dataset Pascal VOC 2012 (otomatis, ~2GB)
- Training 8 epoch dengan 2 strategi
- Plot: Loss curve + Accuracy curve + Bar chart final accuracy
- File: `A2_freezing_comparison.png`

> ⏳ Estimasi waktu: 10–30 menit tergantung hardware

---

### Step 4 — Tugas Analisis A3 (Detection Head + Orientasi)

```bash
python3 05_analysis_A3_detection_head_orientation.py
```

**Output yang diharapkan:**
- Perbandingan parameter head original vs modifikasi
- Demo forward pass dengan output (bbox, class, orientasi)
- Contoh multi-task loss calculation

---

### Step 5 — Lab 1 (Faster R-CNN Fine-tuning)

```bash
python3 06_lab1_faster_rcnn.py
```

**Output yang diharapkan:**
- Training Faster R-CNN untuk person + bicycle detection
- mAP evaluation setiap 2 epoch
- Plot training: `lab1_fasterrcnn_results.png`
- Model tersimpan: `lab1_fasterrcnn_voc.pth`

> ⚠️ Faster R-CNN butuh RAM lebih banyak. Kurangi SUBSET_SIZE jika OOM.

---

### Step 6 — Lab 2 (FastAPI + GUI)

**Langkah 1:** Generate file server dan GUI
```bash
python3 07_lab2_fastapi_gui.py
```

**Langkah 2:** Jalankan server (Terminal 1)
```bash
uvicorn lab2_server:app --reload --port 8000
```

**Langkah 3:** Jalankan GUI (Terminal 2)
```bash
python3 lab2_gui.py
```

**Alternatif:** Akses Swagger UI di browser:
```
http://localhost:8000/docs
```

---

### Step 7 — Lab 3 (Face Recognition)

**Persiapan dulu:**
```
known_faces/
  NamaAnda/
    foto1.jpg      ← 10+ foto dari berbagai sudut
    foto2.jpg
    ...
  NamaTeman/
    foto1.jpg
    ...
```

**Jalankan:**
```bash
python 08_lab3_face_recognition.py
```

**Menu yang tersedia:**
- Mode 1: Uji gambar tunggal
- Mode 2: Live webcam
- Mode 3: Rebuild database
- Mode 4: FA1 — Threshold sensitivity plot
- Mode 5: FA2 — Enrollment size analysis
- Mode 6: Lab3 Step3 — Threshold tuning (TAR/FAR table)

---

## 📖 JAWABAN SOAL

### Studi Pendahuluan
Baca: `01_studi_pendahuluan_Q1-Q5.md`

Berisi jawaban lengkap untuk:
- Q1: Evolusi AlexNet → ResNet → ViT, Loss Function, Static vs Dynamic Graph
- Q2: Bounding Box format, Semantic vs Instance Segmentation, IoU
- Q3: Anchor boxes, Panoptic Segmentation, U-Net / FPN
- Q4: Backbone vs Head, ResNet, YOLO, U-Net
- Q5: Pre-training, ImageNet, Feature Reuse

### Tugas Analisis
Baca: `02_jawaban_analisis_A1-FA5.md`

Berisi jawaban untuk:
- A1: ResNet-18 vs EfficientNet-B0 (tabel + kesimpulan)
- A2: Linear Probing vs Full Fine-tuning (penjelasan konvergensi)
- A3: Modifikasi DetectionHead untuk orientasi + loss function
- FA1: Threshold sensitivity (genuine vs impostor pairs)
- FA2: Enrollment size vs accuracy (diminishing returns)
- FA3: Transfer learning vs database enrollment (perbedaan mendasar)
- FA4: Spoofing vulnerability + metode deteksi
- FA5: InsightFace vs DeepFace (perbandingan tabel)

---

## 🛠️ TROUBLESHOOTING

| Masalah | Solusi |
|---------|--------|
| `CUDA out of memory` | Kurangi `BATCH_SIZE` atau `SUBSET_SIZE` |
| `InsightFace install gagal` | `pip install insightface --no-build-isolation` |
| `VOC download lambat` | Dataset ~2GB, tunggu atau set `download=False` dan download manual |
| `Webcam tidak terbuka` | Ganti `cv2.VideoCapture(0)` ke `(1)` atau `(2)` |
| `uvicorn not found` | `pip install uvicorn[standard]` |
| `tkinter not found` | Windows/Mac sudah built-in; Linux: `sudo apt install python3-tk` |

---

## 📋 CHECKLIST PENGUMPULAN

### Studi Pendahuluan
- [ ] Laporan tertulis minimal 4 halaman (Q1–Q5)

### Tugas Analisis
- [ ] A1: Tabel perbandingan + screenshot output kode
- [ ] A2: Plot kurva akurasi (A2_freezing_comparison.png)
- [ ] A3: Penjelasan modifikasi + kode DetectionHeadWithOrientation
- [ ] FA1: Plot distribusi similarity + analisis threshold
- [ ] FA2: Tabel enrollment size vs similarity + plot
- [ ] FA3: Penjelasan perbedaan transfer learning vs enrollment
- [ ] FA4: Hasil uji spoofing + usulan metode anti-spoofing
- [ ] FA5: Implementasi DeepFace + tabel perbandingan

### Lab
- [ ] Lab 1: Plot training Faster R-CNN + mAP score
- [ ] Lab 2: Screenshot GUI + API berjalan
- [ ] Lab 3: Laporan 1-2 halaman + tabel hasil + ROC curve + video demo

---

*Modul 2 — Praktikum Machine Learning — Terakhir diperbarui: Maret 2026*
 