# JAWABAN STUDI PENDAHULUAN - MODUL 2
# Object Detection, Segmentation, dan Transfer Learning
# Praktikum Machine Learning

---

## Q1. Evolusi State-of-the-Art (SOTA) dan Desain Arsitektural

### Evolusi Backbone: AlexNet → ResNet → Vision Transformer

**AlexNet (2012)**
AlexNet adalah terobosan pertama CNN dalam dunia computer vision. Arsitekturnya terdiri
dari 5 conv layer + 3 FC layer. Masalah utama AlexNet adalah vanishing gradient — saat
jaringan dibuat lebih dalam, gradient semakin mengecil saat backprop dan model tidak bisa
belajar dengan baik.

**ResNet (2015)**
ResNet memecahkan masalah vanishing gradient dengan skip connections (residual connections).
Alih-alih belajar H(x) secara langsung, residual block belajar F(x) = H(x) - x, sehingga:

    Output = F(x) + x  (identity shortcut)

Ini memungkinkan gradient mengalir langsung ke layer awal tanpa menghilang. ResNet
bisa dilatih sangat dalam (50, 101, 152 layer) tanpa degradasi performa.

**Bottleneck arsitektural yang diselesaikan ResNet:**
- Vanishing gradient pada jaringan sangat dalam
- Degradasi akurasi saat menambah layer (bukan karena overfitting, tapi karena optimisasi sulit)

**Vision Transformer / ViT (2020)**
ViT memotong gambar menjadi patch-patch kecil (misal 16x16 piksel), lalu memperlakukan
setiap patch sebagai "token" seperti kata dalam NLP. Perbedaan fundamental dengan CNN:

| Aspek | CNN | Vision Transformer |
|---|---|---|
| Receptive field | Lokal, tumbuh bertahap lewat pooling | Global sejak layer pertama (self-attention) |
| Inductive bias | Ada (translasi ekivarian) | Minimal (murni dari data) |
| Kebutuhan data | Lebih sedikit | Butuh data sangat besar |
| Long-range dependency | Sulit tanpa banyak layer | Mudah via attention |

---

### Anatomi Tugas: Backbone + Head

**Mengapa ResNet-50 bisa dipakai untuk Classification DAN Detection?**

Backbone (ResNet-50) adalah feature extractor universal. Fungsinya mengubah gambar
mentah (H×W×3) menjadi feature map abstrak yang kaya (H'×W'×C). Feature map
ini merepresentasikan pola tingkat tinggi: tepi, tekstur, bentuk, dan objek secara umum.

Feature yang berguna untuk "mengenali kucing" (classification) adalah feature yang sama
yang berguna untuk "menemukan di mana kucing berada" (detection). Itulah mengapa
backbone bisa di-share.

**Yang berubah saat pindah dari Classification ke Detection:**

| Komponen | Classification | Detection |
|---|---|---|
| **Head** | Global Average Pool → FC(num_classes) → Softmax | RPN (Region Proposal) + ROI Pooling + FC untuk box + class |
| **Output** | 1 vektor [num_classes] | N deteksi, tiap deteksi: [x,y,w,h] + [num_classes] |
| **Loss Function** | Cross-Entropy tunggal | Multi-task loss: L_cls + λ·L_box |

---

### Mekanisme Loss Function

**Mengapa Cross-Entropy lebih baik dari MSE untuk klasifikasi?**

MSE mengukur jarak numerik antara prediksi dan label. Untuk klasifikasi, label adalah
kategori diskrit (0 atau 1), bukan nilai kontinu. MSE akan memberi gradien yang sangat
kecil ketika prediksi sudah mendekati 0 atau 1 (saturasi sigmoid), sehingga learning
melambat drastis.

Cross-Entropy Loss:
    L = -Σ y_i * log(p_i)

Cross-Entropy langsung mengoptimalkan log-likelihood, memberikan gradient yang lebih
besar dan konsisten di seluruh range prediksi, sehingga konvergensi lebih cepat dan stabil.

**Multi-task Loss pada Object Detection (Faster R-CNN / YOLO):**

    L_total = L_cls + λ * L_loc

Dua komponen:
1. **L_cls (Classification Loss)**: Cross-entropy untuk memprediksi kelas objek
   (person, car, dog, dll). Format: softmax cross-entropy atau binary cross-entropy.

2. **L_loc (Localization/Box Regression Loss)**: Smooth L1 Loss untuk memprediksi
   koordinat bounding box (x, y, w, h). Smooth L1 lebih robust terhadap outlier
   dibanding MSE murni.

    Smooth_L1(x) = { 0.5x²        jika |x| < 1
                   { |x| - 0.5    jika |x| ≥ 1

---

### Sejarah Framework: Static vs Dynamic Graph

**TensorFlow v1.x — Static Computational Graph:**
- Graph didefinisikan terlebih dahulu secara keseluruhan (define-then-run)
- Baru dieksekusi saat `session.run()` dipanggil
- Keuntungan: Bisa dioptimasi compiler, mudah di-deploy ke produksi
- Kekurangan: Debugging sangat sulit (tidak bisa lihat nilai tensor di tengah komputasi),
  control flow (if/for) harus pakai operasi khusus TF

**PyTorch — Dynamic Computational Graph:**
- Graph dibuat saat forward pass dijalankan (define-by-run / eager execution)
- Setiap operasi langsung dieksekusi
- Keuntungan: Debugging alami pakai Python debugger, control flow Python normal, 
  mudah bereksperimen
- Kekurangan: Sedikit lebih lambat untuk production (meski sudah banyak diminimalkan)

**Mengapa komunitas riset migrasi ke PyTorch?**
Peneliti sering perlu:
- Debug nilai tensor di tengah forward pass
- Implementasi arsitektur eksperimental dengan control flow dinamis
- Iterasi cepat antara ide → implementasi → eksperimen
PyTorch memungkinkan semua itu dengan cara Python yang natural. TF2 kemudian
mengadopsi eager execution sebagai respons.

---

## Q2. Tugas Visi Spasial

### Koordinat Bounding Box

**Format 1: Corner-based** → (xmin, ymin, xmax, ymax)
- xmin, ymin = koordinat pojok kiri atas
- xmax, ymax = koordinat pojok kanan bawah
- Digunakan: Pascal VOC, sebagian besar evaluasi

**Format 2: Center-based** → (xcenter, ycenter, w, h)
- xcenter, ycenter = koordinat titik tengah box
- w = lebar box, h = tinggi box
- Digunakan: YOLO family

Konversi:
    xcenter = (xmin + xmax) / 2
    ycenter = (ymin + ymax) / 2
    w = xmax - xmin
    h = ymax - ymin

---

### Semantic vs Instance Segmentation (Contoh: Kerumunan Orang)

**Semantic Segmentation:**
Setiap piksel diberi label kelas, TANPA membedakan individu.
Contoh kerumunan orang: semua piksel yang termasuk "orang" diberi warna yang SAMA.
Sistem tahu "ini area orang" tapi tidak bisa membedakan Orang A dari Orang B.

**Instance Segmentation:**
Setiap piksel diberi label kelas DAN ID instance unik.
Contoh kerumunan orang: Orang #1 diberi warna biru, Orang #2 merah, Orang #3 hijau.
Sistem bisa menghitung berapa orang dan melacak masing-masing secara individual.

---

### IoU (Intersection over Union)

IoU mengukur seberapa besar tumpang tindih antara bounding box prediksi dan ground truth.

    IoU = Area(Intersection) / Area(Union)
        = Area(B_pred ∩ B_gt) / Area(B_pred ∪ B_gt)

Rentang nilai: 0 (tidak overlap sama sekali) hingga 1 (overlap sempurna)

**Peran dalam Object Detection:**
1. **Threshold deteksi benar**: Prediksi dianggap True Positive jika IoU ≥ 0.5 (standar VOC)
2. **Non-Maximum Suppression (NMS)**: Box dengan IoU tinggi terhadap box terbaik dihapus
   untuk menghilangkan deteksi duplikat
3. **Anchor matching**: Saat training, anchor box di-assign ke ground truth berdasarkan IoU tertinggi

---

## Q3. Penalaran Spasial Lanjut

### Anchor Boxes vs Anchor-free

**Anchor Boxes (YOLOv3, Faster R-CNN):**
Anchor box adalah serangkaian bounding box dengan ukuran dan rasio aspek yang telah
ditentukan sebelumnya (prior). Di setiap lokasi pada feature map, model memprediksi
OFFSET dari anchor box (bukan koordinat absolut).

Contoh anchor: [(32×32), (64×64), (128×256), (256×128)]

**Mengapa membantu untuk skala berbeda?**
Dengan memiliki anchor berbagai ukuran, model hanya perlu belajar "seberapa jauh"
prediksi dari anchor, bukan koordinat absolut dari scratch. Lebih mudah belajar
offset kecil daripada koordinat absolut.

**Anchor-free (CenterNet):**
Model langsung memprediksi titik tengah objek (heatmap) + ukuran box. Tidak ada
anchor yang perlu di-tune. Lebih sederhana tapi butuh arsitektur yang tepat untuk
menangani skala berbeda (biasanya pakai FPN).

---

### Panoptic Segmentation: "Stuff" vs "Things"

**Things** = Objek yang bisa dihitung (countable): orang, mobil, anjing
→ Cocok untuk Instance Segmentation (tiap instance punya ID unik)

**Stuff** = Region amorf yang tidak bisa dihitung (uncountable): langit, rumput, jalan
→ Cocok untuk Semantic Segmentation (hanya perlu tahu kategorinya)

**Konflik:**
- Semantic segmentation bagus untuk stuff tapi tidak membedakan instance things
- Instance segmentation bagus untuk things tapi tidak menangani stuff

**Solusi Panoptic Segmentation:**
Setiap piksel mendapat dua label:
- Kategori semantik (kelas apa)
- ID instance (untuk things), atau -1 untuk stuff

Output: Peta piksel di mana setiap piksel = (class_id, instance_id)

---

### Downsampling dan Pemulihan Informasi Spasial

Saat CNN men-downsample lewat pooling, resolusi spasial berkurang (H→H/2→H/4→...)
tapi channel/depth meningkat. Detail spasial fine-grained (tepi, batas objek) hilang.

**U-Net — Skip Connections:**
```
Encoder: 256 → 128 → 64 → 32  (downsampling, kompres)
                                      ↓
Decoder: 32 → 64 → 128 → 256  (upsampling, rekonstruksi)
          ↑       ↑       ↑
       skip    skip    skip     (sambungkan feature map dari encoder!)
```
Skip connections menyambungkan feature map dari encoder langsung ke decoder.
Detail spasial dari encoder (resolusi tinggi) digabung dengan konteks semantik dari
decoder (pemahaman tingkat tinggi).

**Feature Pyramid Network (FPN):**
FPN membangun piramid feature map multi-skala:
- Bottom-up: CNN biasa, menghasilkan feature map dari berbagai resolusi
- Top-down: Feature resolusi rendah (semantik kuat) di-upsample dan digabung dengan
  feature resolusi tinggi (detail spasial)
- Lateral connections: Menggabungkan informasi dari kedua arah

Hasilnya: Setiap level piramid punya BAIK informasi semantik maupun spasial.

---

## Q4. Komponen Arsitektural

### Mengapa Memisahkan Backbone dan Head?

1. **Reusability**: Backbone yang sama (ResNet-50) bisa dipakai untuk detection, 
   segmentation, classification hanya dengan mengganti head → hemat komputasi training

2. **Transfer Learning**: Backbone pre-trained di ImageNet bisa langsung dipakai,
   hanya head yang perlu dilatih dari awal untuk task baru → hemat data dan waktu

3. **Modularitas**: Bisa eksperimen dengan backbone berbeda (ResNet, EfficientNet, ViT)
   tanpa mengubah head, atau sebaliknya

4. **Specialization**: Backbone belajar fitur umum (general), head belajar logika
   task-spesifik

---

### ResNet (Backbone)
ResNet (Residual Network, He et al. 2015) adalah CNN dengan skip connections.
Setiap "residual block" belajar F(x) = H(x) - x, output = F(x) + x.
Pre-trained ResNet-50 menghasilkan feature map (B, 2048, H/32, W/32) yang kaya fitur.

### YOLO (Detection Head)
YOLO (You Only Look Once) adalah detection head yang membagi gambar menjadi grid SxS.
Setiap sel grid memprediksi B bounding box + confidence + C class probability.
Dikenal karena kecepatan real-time. Versi modern (YOLOv8, v9) sangat dominan di industri.

### U-Net (Segmentation Head)
U-Net adalah arsitektur encoder-decoder dengan skip connections berbentuk huruf U.
Awalnya untuk segmentasi citra medis. Encoder mengkompres gambar, decoder 
merekonstruksi mask per-piksel. Skip connections mempertahankan detail spasial.

---

## Q5. Teori Transfer Learning

### Pre-training dan ImageNet

**Pre-training** = Melatih model pada dataset besar dan umum sebelum dipakai untuk task spesifik.

**Mengapa ImageNet?**
- 1.2 juta gambar, 1000 kelas objek sehari-hari
- Sangat beragam: hewan, kendaraan, makanan, benda, dll
- Cukup besar untuk belajar fitur visual yang kaya dan generalizable
- Sudah menjadi benchmark standar selama >10 tahun

### Feature Reuse: Mengapa Layer Awal Lebih General?

Penelitian visualisasi CNN (Zeiler & Fergus, 2014) menunjukkan:

**Layer Awal (conv1, conv2):**
Detektor tepi (edge detectors), gradient, dan blobs warna dasar.
Fitur ini UNIVERSAL — berlaku untuk hampir semua gambar alam.
Sangat berguna untuk di-reuse ke task manapun.

**Layer Tengah (conv3, conv4):**
Pola tekstur (bulu, kisi, spiral), bagian objek (roda, mata, telinga).
Lebih spesifik tapi masih cukup general.

**Layer Akhir (conv5, FC):**
Representasi objek lengkap yang sangat spesifik terhadap kelas ImageNet.
Kurang berguna untuk task sangat berbeda (misalnya: X-ray medis vs foto alam).

**Implikasi untuk Transfer Learning:**
- Layer awal: Hampir selalu bisa di-freeze (tidak perlu dilatih ulang)
- Layer akhir: Lebih sering perlu di-fine-tune untuk task baru
- Head (classifier): Selalu harus diganti dan dilatih dari awal
