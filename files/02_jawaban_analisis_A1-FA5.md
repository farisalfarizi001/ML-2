# JAWABAN TUGAS ANALISIS - MODUL 2
# Object Detection, Segmentation, dan Transfer Learning

---

## A1. Perbandingan Backbone: ResNet-18 vs EfficientNet-B0

Lihat file: `02_analysis_A1_backbone_compare.py`

### Hasil Analisis Teoritis:

| Metric | ResNet-18 | EfficientNet-B0 |
|--------|-----------|-----------------|
| Parameter | ~11.7 juta | ~5.3 juta |
| Input Size | 224×224 | 224×224 |
| Top-1 Accuracy (ImageNet) | ~69.8% | ~77.1% |
| Latency (CPU, approx) | ~15ms | ~20ms |
| FLOPs | ~1.8G | ~0.39G |
| Model Size (MB) | ~44 MB | ~20 MB |

### Kesimpulan untuk Mobile Device:
**EfficientNet-B0 lebih cocok untuk mobile** karena:
1. Parameter lebih sedikit (5.3M vs 11.7M) → ukuran model lebih kecil
2. FLOPs jauh lebih rendah (0.39G vs 1.8G) → konsumsi baterai lebih hemat
3. Akurasi LEBIH TINGGI meski lebih ringan (karena compound scaling yang efisien)
4. EfficientNet dirancang khusus dengan Neural Architecture Search (NAS) untuk
   trade-off accuracy vs. efficiency yang optimal

ResNet-18 lebih cocok bila:
- Butuh inferensi yang sangat deterministik dan mudah di-debug
- Deployment di server dengan resources cukup
- Latency < 10ms menjadi prioritas utama

---

## A2. Dampak Freezing: Linear Probing vs Full Fine-tuning

Lihat file: `02_analysis_A2_freezing_compare.py`

### Penjelasan Teoritis:

**Linear Probing (hanya train head):**
- Hanya ~512 parameter yang diupdate (FC layer terakhir)
- Gradient hanya mengalir melalui head → update sangat cepat per epoch
- Konvergen CEPAT karena ruang parameter kecil
- Performa akhir TERBATAS karena backbone tidak adaptif ke VOC

**Full Fine-tuning (train semua layer):**
- ~11 juta parameter diupdate
- Gradient mengalir ke seluruh jaringan → setiap layer adaptif
- Konvergen LEBIH LAMBAT di awal (loss lebih tinggi, noise lebih besar)
- Performa akhir LEBIH TINGGI karena backbone bisa menyesuaikan fitur ke domain VOC

**Mengapa Linear Probing konvergen lebih cepat?**
Karena:
1. Ruang parameter sangat kecil → optimisasi lebih mudah
2. Backbone sudah menghasilkan fitur yang "cukup baik" dari ImageNet
3. Tidak ada risiko "forgetting" fitur ImageNet yang berguna
4. Learning rate bisa lebih besar tanpa merusak representasi

**Kapan pilih mana?**
- Linear Probing → Dataset target sangat kecil (<1000 gambar), mirip ImageNet
- Full Fine-tuning → Dataset target besar (>10k gambar), domain berbeda jauh

---

## A3. Modifikasi DetectionHead untuk Prediksi Orientasi

Lihat file: `02_analysis_A3_detection_head_orientation.py`

### Penjelasan:

Untuk memprediksi orientasi (sudut rotasi) selain bounding box, kita perlu memodifikasi
output layer DetectionHead:

**Output asli:**
```
FC → 4 + num_classes  (4 untuk bbox, num_classes untuk klasifikasi)
```

**Output yang dimodifikasi:**
```
FC → 4 + num_classes + 1  (tambah 1 output untuk sudut orientasi)
```

Atau untuk representasi yang lebih robust menggunakan (sin θ, cos θ):
```
FC → 4 + num_classes + 2  (sin dan cos orientasi)
```

Representasi sin/cos lebih baik karena:
- Tidak ada ambiguitas 0° vs 360°
- Gradien continuous (tidak ada lompatan di 359°→0°)

**Data yang dibutuhkan:**
1. Dataset dengan anotasi orientasi per objek (sudut dalam derajat/radian)
2. Format label tambahan: [[xmin, ymin, xmax, ymax, class_id, angle], ...]
3. Dataset yang sudah punya ini: KITTI (orientasi mobil), nuScenes (autonomous driving)

**Loss Function tambahan:**
```python
# Untuk output sudut langsung:
L_angle = MSELoss(pred_angle, gt_angle)

# Atau untuk sin/cos:
L_angle = MSELoss(pred_sin, sin(gt_angle)) + MSELoss(pred_cos, cos(gt_angle))

# Total loss:
L_total = L_cls + λ1 * L_bbox + λ2 * L_angle
```

---

## FA1. Threshold Sensitivity

Lihat file: `03_face_FA1_threshold_sensitivity.py`

### Penjelasan Teoritis:

Distribusi cosine similarity biasanya:
- **Genuine pairs** (orang sama): Terpusat di ~0.6-0.8, distribusi normal sempit
- **Impostor pairs** (orang beda): Terpusat di ~0.1-0.3, distribusi lebih lebar

**Daerah tumpang tindih** terjadi di sekitar τ ≈ 0.4-0.5 (bergantung kualitas foto).

**Interpretasi:**
- Tumpang tindih yang besar → tugas pengenalan SULIT (foto jelek, variasi tinggi)
- Tumpang tindih kecil → tugas pengenalan MUDAH (foto konsisten, terang, frontal)
- Di daerah tumpang tindih, TIDAK ADA threshold yang sempurna — selalu ada trade-off
  antara False Accept Rate dan False Reject Rate

**Equal Error Rate (EER):** Point di mana FAR = FRR. Semakin kecil EER, semakin baik sistem.

---

## FA2. Enrollment Size vs Accuracy

Lihat file: `03_face_FA2_enrollment_size.py`

### Penjelasan Teoritis:

**Pola yang diharapkan:**
| Jumlah Foto | Rata-rata Cosine Similarity |
|-------------|----------------------------|
| 1 foto | ~0.55 (variance tinggi) |
| 3 foto | ~0.62 |
| 5 foto | ~0.65 |
| 10 foto | ~0.67 |

**Apakah menambah foto selalu membantu?**

**Ya, tapi dengan diminishing returns.** Alasannya:
1. Mean embedding dari banyak foto lebih representatif (averaging noise)
2. Foto pertama mungkin pose/pencahayaan yang tidak ideal
3. Setelah ~5-10 foto, tambahan foto mulai berulang dan tidak menambah informasi baru

**Kondisi di mana TIDAK membantu:**
- Semua foto terlalu mirip (pose sama, kondisi sama) → tidak menambah diversity
- Foto berkualitas sangat buruk → merusak mean embedding
- Orang berubah drastis (tumbuh janggut, operasi wajah) → foto lama malah mengganggu

---

## FA3. Transfer Learning vs Database Enrollment

### Perbedaan Mendasar:

**Menambahkan foto ke known_faces/ (Database Enrollment):**
- Hanya menjalankan FORWARD PASS model
- Model mengekstrak embedding dari foto baru
- Embedding disimpan di database (file .pkl)
- **TIDAK ADA gradient yang dihitung**
- **TIDAK ADA bobot model yang berubah**
- Model tetap SAMA persis sebelum dan sesudah enrollment
- Ini adalah **metric learning inference**, bukan training

**Fine-tuning ArcFace Backbone:**
- Membutuhkan dataset berlabel (foto + identity label)
- Menjalankan forward pass + backward pass (backpropagation)
- **Bobot model BERUBAH** setelah setiap batch
- Model menjadi lebih spesifik untuk domain wajah baru
- Membutuhkan GPU, waktu training, dan banyak data per identitas

### Yang Lebih Skalabel untuk 10,000 Identitas Baru?

**Database Enrollment JAUH lebih skalabel** karena:
1. Hanya perlu 1 forward pass per foto → O(n) di mana n = jumlah foto
2. Tidak butuh GPU untuk training
3. Bisa tambah identitas baru kapan saja tanpa re-training
4. 10,000 identitas baru = 10,000 × (rata-rata foto) forward pass

Fine-tuning untuk 10,000 identitas baru:
- Butuh ratusan foto per identitas
- Butuh waktu training berjam-jam/berhari-hari
- Risiko catastrophic forgetting (model lupa identitas lama)
- Perlu teknik khusus: incremental learning, continual learning

---

## FA4. Spoofing Vulnerability

### Apakah foto cetak bisa dikenali?

**Ya, kemungkinan besar sistem AKAN mengenalinya** karena:
1. ArcFace embedding hanya menganalisis TEKSTUR 2D dari wajah
2. Foto cetak berkualitas baik menghasilkan embedding yang mirip dengan foto asli
3. Tidak ada informasi 3D, kedalaman, atau liveness yang dipertimbangkan

### Apa yang ini tunjukkan?

Sistem embedding-only RENTAN terhadap presentation attacks:
- Foto cetak (print attack)
- Replay attack (memutar video di layar)
- 3D mask attack (memakai masker silikon)

### Metode Deteksi:

**1. Blink Detection (paling sederhana):**
- Gunakan facial landmarks (MediaPipe/dlib) untuk deteksi mata
- Minta pengguna berkedip → foto/video tidak bisa berkedip alami
```python
# EAR = Eye Aspect Ratio
EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
# EAR < 0.2 → mata tertutup (kedipan)
```

**2. Texture Analysis (paling akurat):**
- Foto cetak memiliki pola tekstur berbeda dari kulit manusia (Moiré pattern, dot pattern)
- Model klasifikasi bisa membedakan "real skin" vs "printed paper texture"
- Library: Silent-Face-Anti-Spoofing

**3. Depth/IR sensor:**
- Kamera 3D (seperti Face ID iPhone) mengukur kedalaman
- Foto 2D tidak memiliki informasi kedalaman → langsung ditolak

---

## FA5. Library Comparison: InsightFace vs DeepFace

Lihat file: `03_face_FA5_deepface_compare.py`

### Perbandingan Hasil:

| Metric | InsightFace (buffalo_l) | DeepFace (ArcFace backend) |
|--------|------------------------|---------------------------|
| Baris kode (enrollment) | ~30 baris | ~15 baris |
| Baris kode (recognition) | ~20 baris | ~5 baris |
| Akurasi (approx) | Lebih tinggi (SOTA) | Sedikit lebih rendah |
| Inference time (per image) | ~100-200ms (CPU) | ~200-400ms (CPU) |
| Instalasi | Lebih kompleks | pip install deepface |
| Dokumentasi | Baik | Sangat baik |

### Library untuk Sistem Produksi?

**InsightFace untuk produksi**, karena:
1. Akurasi SOTA (buffalo_l adalah model terbaik yang tersedia secara open source)
2. Kontrol penuh atas threshold dan pipeline
3. Inferensi lebih cepat dengan ONNX runtime
4. Aktif dikembangkan oleh komunitas riset

**DeepFace untuk pembelajaran/prototyping**, karena:
1. API sangat simple (1-2 baris untuk recognition)
2. Multiple backend (bisa ganti model tanpa ubah kode)
3. Cocok untuk demonstrasi konsep dan eksperimen cepat
