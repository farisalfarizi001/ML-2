"""
LAB 1 - Fine-tuning Faster R-CNN pada Pascal VOC
Tugas: Deteksi "Person" dan "Bicycle" saja
Modul 2: Object Detection, Segmentation, dan Transfer Learning

Jalankan: python 06_lab1_faster_rcnn.py
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import VOCDetection
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict
import time
import os

# ============================================================
# KONFIGURASI
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 5
BATCH_SIZE = 2        # Faster R-CNN butuh memory banyak
LR = 5e-4
SUBSET_SIZE = 500     # Gunakan subset agar cepat

# Class yang kita deteksi:
# 0 = background (wajib ada)
# 1 = person
# 2 = bicycle
TARGET_CLASSES = ["__background__", "person", "bicycle"]
NUM_CLASSES = len(TARGET_CLASSES)   # = 3
CLASS2IDX = {c: i for i, c in enumerate(TARGET_CLASSES)}

print(f"🖥️  Device: {DEVICE}")
print(f"🎯 Target classes: {TARGET_CLASSES}")
print(f"📦 Batch size: {BATCH_SIZE}")

# ============================================================
# DATASET KHUSUS FASTER R-CNN
# ============================================================
class VOCDetectionSubset(torch.utils.data.Dataset):
    """
    Dataset Pascal VOC yang difilter hanya untuk Person dan Bicycle.
    Format output sesuai dengan yang diharapkan Faster R-CNN.
    """

    def __init__(self, root, year="2012", image_set="train", download=True):
        self.base = VOCDetection(root=root, year=year,
                                 image_set=image_set, download=download)
        self.transform = T.Compose([T.ToTensor()])

        # Filter hanya gambar yang mengandung person atau bicycle
        print("   Memfilter gambar yang mengandung 'person' atau 'bicycle'...")
        self.valid_indices = []
        for i in range(len(self.base)):
            _, target = self.base[i]
            objects = target["annotation"].get("object", [])
            if isinstance(objects, dict):
                objects = [objects]
            has_target = any(obj["name"] in ["person", "bicycle"] for obj in objects)
            if has_target:
                self.valid_indices.append(i)
        print(f"   ✅ Ditemukan {len(self.valid_indices)} gambar relevan")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        img, target = self.base[real_idx]
        img = self.transform(img)

        # Parsing anotasi XML → format Faster R-CNN
        objects = target["annotation"].get("object", [])
        if isinstance(objects, dict):
            objects = [objects]

        boxes = []
        labels = []

        for obj in objects:
            name = obj["name"]
            if name not in CLASS2IDX or name == "__background__":
                continue

            bbox = obj["bndbox"]
            xmin = float(bbox["xmin"])
            ymin = float(bbox["ymin"])
            xmax = float(bbox["xmax"])
            ymax = float(bbox["ymax"])

            # Validasi box
            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(CLASS2IDX[name])

        if len(boxes) == 0:
            # Jika tidak ada objek valid, skip (tapi idealnya filter di init)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target_dict = {
            "boxes": boxes,
            "labels": labels,
        }

        return img, target_dict


# ============================================================
# COLLATE FUNCTION (Faster R-CNN membutuhkan list, bukan batch tensor)
# ============================================================
def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# BUILD MODEL
# ============================================================
def build_model(num_classes):
    """
    Load Faster R-CNN pre-trained pada COCO,
    lalu ganti box predictor head agar sesuai dengan num_classes kita.
    """
    # Load pre-trained model (backbone + FPN + RPN + head sudah ada)
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)

    # Ganti box predictor head
    # in_features: ukuran input feature dari RoI pooling
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # FastRCNNPredictor: FC layer baru untuk classification + bbox regression
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


# ============================================================
# EVALUASI: MEAN AVERAGE PRECISION (Simplified)
# ============================================================
def compute_iou(box1, box2):
    """Hitung IoU antara dua bounding box [x1,y1,x2,y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / (union + 1e-6)


def evaluate_map(model, loader, device, iou_threshold=0.5):
    """
    Hitung mAP sederhana untuk semua kelas target.
    """
    model.eval()
    all_tp = defaultdict(list)
    all_scores = defaultdict(list)
    all_n_gt = defaultdict(int)

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = [img.to(device) for img in imgs]
            predictions = model(imgs)

            for pred, gt in zip(predictions, targets):
                gt_boxes = gt["boxes"].cpu()
                gt_labels = gt["labels"].cpu()

                pred_boxes = pred["boxes"].cpu()
                pred_labels = pred["labels"].cpu()
                pred_scores = pred["scores"].cpu()

                for cls_id in range(1, NUM_CLASSES):  # skip background
                    gt_mask = gt_labels == cls_id
                    pred_mask = pred_labels == cls_id

                    n_gt = gt_mask.sum().item()
                    all_n_gt[cls_id] += n_gt

                    cls_pred_boxes = pred_boxes[pred_mask]
                    cls_pred_scores = pred_scores[pred_mask]
                    cls_gt_boxes = gt_boxes[gt_mask]

                    if len(cls_pred_boxes) == 0:
                        continue

                    matched_gt = set()
                    for i, (pb, ps) in enumerate(zip(cls_pred_boxes, cls_pred_scores)):
                        all_scores[cls_id].append(ps.item())
                        if len(cls_gt_boxes) == 0:
                            all_tp[cls_id].append(0)
                            continue

                        ious = [compute_iou(pb.tolist(), gb.tolist()) for gb in cls_gt_boxes]
                        best_iou_idx = np.argmax(ious)
                        best_iou = ious[best_iou_idx]

                        if best_iou >= iou_threshold and best_iou_idx not in matched_gt:
                            all_tp[cls_id].append(1)
                            matched_gt.add(best_iou_idx)
                        else:
                            all_tp[cls_id].append(0)

    # Hitung AP per kelas
    aps = []
    for cls_id in range(1, NUM_CLASSES):
        n_gt = all_n_gt[cls_id]
        if n_gt == 0:
            continue

        scores = np.array(all_scores[cls_id])
        tps = np.array(all_tp[cls_id])

        if len(scores) == 0:
            aps.append(0.0)
            continue

        sorted_idx = np.argsort(-scores)
        tps = tps[sorted_idx]
        tp_cumsum = np.cumsum(tps)

        precision = tp_cumsum / (np.arange(len(tps)) + 1)
        recall = tp_cumsum / n_gt

        ap = np.trapz(precision, recall) if len(recall) > 1 else 0.0
        aps.append(ap)
        print(f"     AP[{TARGET_CLASSES[cls_id]}]: {ap:.4f}")

    return np.mean(aps) if aps else 0.0


# ============================================================
# MAIN TRAINING
# ============================================================
def main():
    # Dataset
    print("\n[1/4] Memuat dataset...")
    full_dataset = VOCDetectionSubset(root="./data", year="2012",
                                       image_set="train", download=True)

    # Ambil subset
    n = min(SUBSET_SIZE, len(full_dataset))
    indices = torch.randperm(len(full_dataset))[:n]
    subset = Subset(full_dataset, indices.tolist())

    val_size = int(0.2 * n)
    train_size = n - val_size
    train_ds, val_ds = torch.utils.data.random_split(subset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    print(f"   Train: {train_size}, Val: {val_size}")

    # Model
    print("\n[2/4] Membangun model...")
    model = build_model(NUM_CLASSES)

    # Hitung parameter
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameter    : {total_params/1e6:.1f}M")
    print(f"   Trainable parameter: {trainable_params/1e6:.1f}M")
    print(f"   Head baru (box predictor) di-train dari scratch")

    model = model.to(DEVICE)

    # Optimizer — hanya latih box predictor head (Linear Probing style)
    # Untuk full fine-tuning, ubah ke model.parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    # Training
    print("\n[3/4] Training...")
    history = defaultdict(list)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        loss_cls_total = 0
        loss_box_total = 0
        n_batch = 0
        t0 = time.time()

        for imgs, targets in train_loader:
            imgs = [img.to(DEVICE) for img in imgs]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            loss_dict = model(imgs, targets)

            # Faster R-CNN mengembalikan dict loss
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()

            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            total_loss += losses.item()
            loss_cls_total += loss_dict.get('loss_classifier', torch.tensor(0)).item()
            loss_box_total += loss_dict.get('loss_box_reg', torch.tensor(0)).item()
            n_batch += 1

        avg_loss = total_loss / max(n_batch, 1)
        scheduler.step()

        # Evaluasi mAP setiap 2 epoch
        if epoch % 2 == 0 or epoch == EPOCHS:
            print(f"\n   [Epoch {epoch}] Evaluasi mAP pada validation set...")
            val_map = evaluate_map(model, val_loader, DEVICE)
        else:
            val_map = 0.0

        elapsed = time.time() - t0
        history["train_loss"].append(avg_loss)
        history["val_map"].append(val_map)

        print(f"   Epoch [{epoch:02d}/{EPOCHS}]  Loss: {avg_loss:.4f}  "
              f"L_cls: {loss_cls_total/max(n_batch,1):.4f}  "
              f"L_box: {loss_box_total/max(n_batch,1):.4f}  "
              f"mAP: {val_map:.4f}  [{elapsed:.1f}s]")

    # Plot
    print("\n[4/4] Membuat plot hasil training...")
    epochs_range = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Lab 1: Faster R-CNN Fine-tuning\n(Person + Bicycle Detection, Pascal VOC)",
                 fontsize=13, fontweight='bold')

    axes[0].plot(epochs_range, history["train_loss"], "b-o", linewidth=2, label="Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    map_values = [v for v in history["val_map"] if v > 0]
    map_epochs = [i + 1 for i, v in enumerate(history["val_map"]) if v > 0]
    if map_values:
        axes[1].plot(map_epochs, map_values, "g-^", linewidth=2, markersize=8, label="Val mAP")
    axes[1].set_title("Validation mAP")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP @IoU=0.5")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("lab1_fasterrcnn_results.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Plot disimpan: lab1_fasterrcnn_results.png")

    # Simpan model
    torch.save(model.state_dict(), "lab1_fasterrcnn_voc.pth")
    print("✅ Model disimpan: lab1_fasterrcnn_voc.pth")

    return model


if __name__ == "__main__":
    model = main()
