"""
Lab 2 - FastAPI Server untuk Object Detection
Jalankan: uvicorn lab2_server:app --reload --port 8000
"""

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from PIL import Image
import io
import base64
import cv2
import numpy as np

app = FastAPI(title="Object Detection API", version="1.0")

# ============================================================
# LOAD MODEL SAAT STARTUP
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'N/A', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'N/A', 'backpack', 'umbrella', 'N/A', 'N/A', 'handbag', 'tie',
    'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A',
    'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
]

print(f"Loading model on {DEVICE}...")
model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
model.eval()
model.to(DEVICE)
print("Model siap!")

transform = T.Compose([T.ToTensor()])


def draw_boxes(img_np, boxes, labels, scores, threshold=0.5):
    """Gambar bounding box pada gambar."""
    img = img_np.copy()
    for box, label, score in zip(boxes, labels, scores):
        if score < threshold:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        color = COLORS[label % len(COLORS)]
        class_name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else str(label)

        # Gambar box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Gambar label background
        label_text = f"{class_name}: {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label_text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


@app.get("/")
async def root():
    return {"message": "Object Detection API aktif!", "device": str(DEVICE)}


@app.post("/detect")
async def detect(file: UploadFile = File(...), threshold: float = 0.5):
    """
    Endpoint utama untuk deteksi objek.
    Menerima gambar, mengembalikan:
    - detections: list of {class, score, box}
    - image_annotated: gambar dengan bounding box (base64 JPEG)
    """
    # Baca gambar
    contents = await file.read()
    img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
    img_np = np.array(img_pil)

    # Inferensi
    img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        predictions = model(img_tensor)[0]

    boxes = predictions["boxes"].cpu().numpy()
    labels = predictions["labels"].cpu().numpy()
    scores = predictions["scores"].cpu().numpy()

    # Filter by threshold
    mask = scores >= threshold
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]

    # Format output
    detections = []
    for box, label, score in zip(boxes, labels, scores):
        class_name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else str(label)
        detections.append({
            "class": class_name,
            "class_id": int(label),
            "score": float(score),
            "box": {
                "xmin": float(box[0]),
                "ymin": float(box[1]),
                "xmax": float(box[2]),
                "ymax": float(box[3])
            }
        })

    # Gambar anotasi
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_annotated = draw_boxes(img_bgr, boxes, labels, scores, threshold=0)
    img_annotated_rgb = cv2.cvtColor(img_annotated, cv2.COLOR_BGR2RGB)

    # Encode ke base64
    _, buffer = cv2.imencode(".jpg", img_annotated)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return JSONResponse({
        "num_detections": len(detections),
        "detections": detections,
        "image_annotated": img_b64,
        "image_size": {"width": img_np.shape[1], "height": img_np.shape[0]}
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)