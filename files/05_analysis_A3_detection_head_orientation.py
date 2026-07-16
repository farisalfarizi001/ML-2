"""
TUGAS ANALISIS A3 - Modifikasi DetectionHead untuk Prediksi Orientasi
Modul 2: Object Detection, Segmentation, dan Transfer Learning

Jalankan: python 05_analysis_A3_detection_head_orientation.py
"""

import torch
import torch.nn as nn
import numpy as np

# ============================================================
# BACKBONE SEDERHANA (sama seperti modul)
# ============================================================
class SimpleBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7))
        )

    def forward(self, x):
        return self.conv(x)

# ============================================================
# DETECTION HEAD ORIGINAL (dari modul)
# ============================================================
class DetectionHeadOriginal(nn.Module):
    """Head detection standar: prediksi bbox + class."""
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, 4 + num_classes)  # 4 untuk BBox, N untuk Class
        )

    def forward(self, x):
        return self.fc(x)

# ============================================================
# DETECTION HEAD DIMODIFIKASI: + ORIENTASI SUDUT
# ============================================================
class DetectionHeadWithOrientation(nn.Module):
    """
    Head detection yang diperluas dengan prediksi orientasi sudut.

    Output:
    - 4: koordinat bounding box (x, y, w, h)
    - num_classes: class probabilities
    - 2: orientasi dalam format (sin θ, cos θ) — lebih robust dari sudut langsung

    Total output: 4 + num_classes + 2

    Mengapa sin/cos lebih baik dari sudut langsung?
    - Tidak ada discontinuity di 0°/360°
    - Continuous space — gradient tidak lompat
    - Mudah di-normalize ke [-1, 1]
    - Dari sin dan cos, kita bisa recover sudut: θ = atan2(sin, cos)
    """

    def __init__(self, num_classes, hidden_dim=256):
        super().__init__()

        # Shared feature extraction
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Head 1: Bounding Box Regression
        # Output: (x_center, y_center, width, height) — format YOLO-style
        self.bbox_head = nn.Linear(hidden_dim, 4)

        # Head 2: Classification
        # Output: logit per kelas (tanpa softmax, pakai BCEWithLogitsLoss)
        self.class_head = nn.Linear(hidden_dim, num_classes)

        # Head 3: Orientation Regression
        # Output: (sin θ, cos θ) — bisa dikonversi ke sudut via atan2
        self.orientation_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),   # sin θ dan cos θ
            nn.Tanh()           # clamp output ke [-1, 1]
        )

    def forward(self, x):
        # Shared features
        shared_feat = self.shared_fc(x)

        # Prediksi paralel dari shared features
        bbox_pred = self.bbox_head(shared_feat)       # (B, 4)
        class_pred = self.class_head(shared_feat)     # (B, num_classes)
        orient_pred = self.orientation_head(shared_feat)  # (B, 2) = (sin θ, cos θ)

        return bbox_pred, class_pred, orient_pred

    def decode_orientation(self, orient_pred):
        """
        Mengkonversi (sin θ, cos θ) kembali ke sudut dalam derajat.
        orient_pred: Tensor (B, 2)
        Returns: Tensor (B,) — sudut dalam derajat [-180, 180]
        """
        sin_theta = orient_pred[:, 0]
        cos_theta = orient_pred[:, 1]
        angles_rad = torch.atan2(sin_theta, cos_theta)
        angles_deg = torch.rad2deg(angles_rad)
        return angles_deg


# ============================================================
# MULTI-TASK LOSS FUNCTION
# ============================================================
class MultiTaskLoss(nn.Module):
    """
    Menggabungkan loss untuk bbox, classification, dan orientasi.

    L_total = L_cls + λ1 * L_bbox + λ2 * L_orient

    λ (lambda) adalah weight untuk setiap komponen loss.
    Perlu di-tune secara heuristis atau dengan learned uncertainty weighting.
    """

    def __init__(self, lambda_bbox=1.0, lambda_orient=0.5):
        super().__init__()
        self.lambda_bbox = lambda_bbox
        self.lambda_orient = lambda_orient

        # Loss functions
        self.cls_loss_fn = nn.BCEWithLogitsLoss()    # Multi-label classification
        self.bbox_loss_fn = nn.SmoothL1Loss()         # Robust regression untuk bbox
        self.orient_loss_fn = nn.MSELoss()            # Regression untuk orientasi

    def forward(self, predictions, targets):
        """
        predictions: tuple (bbox_pred, class_pred, orient_pred)
        targets: dict {
            'bbox': Tensor (B, 4),
            'class': Tensor (B, num_classes),
            'orientation_deg': Tensor (B,)  — sudut dalam derajat
        }
        """
        bbox_pred, class_pred, orient_pred = predictions

        # 1. Classification Loss
        l_cls = self.cls_loss_fn(class_pred, targets['class'])

        # 2. Bounding Box Loss (Smooth L1)
        l_bbox = self.bbox_loss_fn(bbox_pred, targets['bbox'])

        # 3. Orientation Loss
        # Konversi target sudut ke sin/cos
        angles_rad = torch.deg2rad(targets['orientation_deg'])
        target_sin = torch.sin(angles_rad)
        target_cos = torch.cos(angles_rad)
        target_sincos = torch.stack([target_sin, target_cos], dim=1)
        l_orient = self.orient_loss_fn(orient_pred, target_sincos)

        # Total weighted loss
        total_loss = l_cls + self.lambda_bbox * l_bbox + self.lambda_orient * l_orient

        return total_loss, {
            'l_cls': l_cls.item(),
            'l_bbox': l_bbox.item(),
            'l_orient': l_orient.item(),
            'total': total_loss.item()
        }


# ============================================================
# DEMO: FORWARD PASS
# ============================================================
def demo():
    print("=" * 60)
    print("  ANALISIS A3: DetectionHead + Orientasi")
    print("=" * 60)

    NUM_CLASSES = 20
    BATCH_SIZE = 4

    # Inisialisasi model
    backbone = SimpleBackbone()
    head_original = DetectionHeadOriginal(NUM_CLASSES)
    head_oriented = DetectionHeadWithOrientation(NUM_CLASSES)

    # Hitung parameter
    original_params = sum(p.numel() for p in head_original.parameters())
    oriented_params = sum(p.numel() for p in head_oriented.parameters())
    backbone_params = sum(p.numel() for p in backbone.parameters())

    print(f"\n📊 Parameter Count:")
    print(f"  Backbone      : {backbone_params:>10,}")
    print(f"  Head Original : {original_params:>10,} (4 + num_classes outputs)")
    print(f"  Head + Orient : {oriented_params:>10,} (4 + num_classes + 2 outputs)")
    print(f"  Tambahan param: {oriented_params - original_params:>10,}")

    # Forward pass
    dummy_img = torch.randn(BATCH_SIZE, 3, 224, 224)

    with torch.no_grad():
        features = backbone(dummy_img)
        print(f"\n🔄 Forward Pass Demo:")
        print(f"  Input gambar  : {list(dummy_img.shape)}")
        print(f"  Feature map   : {list(features.shape)}")

        # Original head
        out_orig = head_original(features)
        print(f"\n  Head Original output: {list(out_orig.shape)}")
        print(f"    → {out_orig.shape[1]} nilai: 4 (bbox) + {NUM_CLASSES} (kelas)")

        # Oriented head
        bbox_pred, class_pred, orient_pred = head_oriented(features)
        print(f"\n  Head + Orientasi:")
        print(f"    bbox_pred  : {list(bbox_pred.shape)}  → x,y,w,h")
        print(f"    class_pred : {list(class_pred.shape)}  → logit per kelas")
        print(f"    orient_pred: {list(orient_pred.shape)}  → (sin θ, cos θ)")

        # Decode orientasi
        angles = head_oriented.decode_orientation(orient_pred)
        print(f"    angle (deg): {list(angles.shape)}  → sudut dalam derajat")
        print(f"    Contoh sudut prediksi: {angles.numpy().round(1)}")

    # Demo Loss
    print(f"\n📉 Demo Multi-Task Loss:")
    criterion = MultiTaskLoss(lambda_bbox=1.0, lambda_orient=0.5)

    # Simulasi target
    targets = {
        'bbox': torch.rand(BATCH_SIZE, 4),          # normalized bbox
        'class': torch.zeros(BATCH_SIZE, NUM_CLASSES).float(),   # multi-label
        'orientation_deg': torch.rand(BATCH_SIZE) * 360 - 180    # -180 to 180 deg
    }
    targets['class'][:, 0] = 1.0  # kelas pertama = ada
    targets['class'][:, 5] = 1.0  # kelas keenam = ada

    features_fresh = backbone(dummy_img)
    bbox_pred, class_pred, orient_pred = head_oriented(features_fresh)
    total_loss, loss_dict = criterion((bbox_pred, class_pred, orient_pred), targets)

    print(f"  L_cls   : {loss_dict['l_cls']:.4f}")
    print(f"  L_bbox  : {loss_dict['l_bbox']:.4f}")
    print(f"  L_orient: {loss_dict['l_orient']:.4f}")
    print(f"  L_total : {loss_dict['total']:.4f}")

    print(f"\n✅ PENJELASAN MODIFIKASI:")
    print(f"  1. Head asli: 1 output layer → 4 + num_classes values")
    print(f"  2. Head baru: 3 sub-head terpisah (bbox, class, orientation)")
    print(f"  3. Orientasi direpresentasikan sbg (sin θ, cos θ) — bukan sudut langsung")
    print(f"  4. Loss function: L_total = L_cls + λ1*L_bbox + λ2*L_orient")
    print(f"  5. Data yang dibutuhkan: Dataset dengan anotasi 'angle' per objek")
    print(f"     Contoh: KITTI dataset (mobil) sudah punya orientasi 3D")

if __name__ == "__main__":
    demo()
