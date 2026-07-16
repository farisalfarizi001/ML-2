"""
LAB 2 - Deployment dengan FastAPI dan GUI Tkinter
Server API untuk deteksi objek + GUI untuk upload gambar

CARA MENJALANKAN:
1. Terminal 1 (server): python 07_lab2_fastapi_server.py
2. Terminal 2 (GUI)   : python 07_lab2_tkinter_gui.py

Atau jalankan file ini langsung untuk menjalankan server saja:
   python 07_lab2_fastapi_server.py
"""

# ======================== SERVER (FastAPI) ========================
# Simpan sebagai: lab2_server.py

SERVER_CODE = '''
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
'''

# ======================== GUI (Tkinter) ========================

GUI_CODE = '''
"""
Lab 2 - Tkinter GUI untuk Object Detection
Jalankan SETELAH server berjalan: python lab2_gui.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import requests
import base64
from PIL import Image, ImageTk
import io
import threading
import os

API_URL = "http://localhost:8000"

class ObjectDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🔍 Object Detection - Lab 2")
        self.root.geometry("1000x700")
        self.root.configure(bg="#1a1a2e")

        self.current_image_path = None
        self.is_detecting = False

        self._build_ui()

    def _build_ui(self):
        # Header
        header = tk.Frame(self.root, bg="#16213e", pady=12)
        header.pack(fill=tk.X)
        tk.Label(header, text="🤖 Object Detection dengan Faster R-CNN",
                 font=("Helvetica", 18, "bold"), bg="#16213e", fg="#e94560").pack()
        tk.Label(header, text="Powered by FastAPI + PyTorch",
                 font=("Helvetica", 10), bg="#16213e", fg="#8892b0").pack()

        # Main container
        main = tk.Frame(self.root, bg="#1a1a2e")
        main.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # Left panel — kontrol
        left = tk.Frame(main, bg="#16213e", width=250, padx=12, pady=12)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text="⚙️ Kontrol", font=("Helvetica", 13, "bold"),
                 bg="#16213e", fg="#e94560").pack(anchor="w", pady=(0, 12))

        # Threshold slider
        tk.Label(left, text="Confidence Threshold:", bg="#16213e", fg="#ccd6f6",
                 font=("Helvetica", 10)).pack(anchor="w")
        self.threshold_var = tk.DoubleVar(value=0.5)
        self.threshold_label = tk.Label(left, text="0.50", bg="#16213e", fg="#64ffda",
                                         font=("Helvetica", 12, "bold"))
        self.threshold_label.pack(anchor="w")
        slider = tk.Scale(left, from_=0.1, to=0.99, resolution=0.01,
                           orient=tk.HORIZONTAL, variable=self.threshold_var,
                           bg="#16213e", fg="#64ffda", highlightthickness=0,
                           troughcolor="#0f3460", command=self._update_threshold_label)
        slider.pack(fill=tk.X, pady=(0, 15))

        # Buttons
        btn_style = {"font": ("Helvetica", 11, "bold"), "relief": tk.FLAT,
                     "cursor": "hand2", "pady": 8, "padx": 12}

        self.upload_btn = tk.Button(left, text="📁 Pilih Gambar",
                                     bg="#0f3460", fg="white",
                                     command=self.select_image, **btn_style)
        self.upload_btn.pack(fill=tk.X, pady=4)

        self.detect_btn = tk.Button(left, text="🔍 Deteksi!",
                                     bg="#e94560", fg="white",
                                     command=self.run_detection, **btn_style,
                                     state=tk.DISABLED)
        self.detect_btn.pack(fill=tk.X, pady=4)

        self.reset_btn = tk.Button(left, text="🔄 Reset",
                                    bg="#533483", fg="white",
                                    command=self.reset, **btn_style)
        self.reset_btn.pack(fill=tk.X, pady=4)

        # Status
        tk.Label(left, text="Status:", bg="#16213e", fg="#8892b0",
                 font=("Helvetica", 10)).pack(anchor="w", pady=(15, 2))
        self.status_var = tk.StringVar(value="Siap")
        self.status_label = tk.Label(left, textvariable=self.status_var,
                                      bg="#16213e", fg="#64ffda",
                                      font=("Helvetica", 10), wraplength=220)
        self.status_label.pack(anchor="w")

        # Progress bar
        self.progress = ttk.Progressbar(left, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=8)

        # Results panel
        tk.Label(left, text="📊 Hasil Deteksi:", bg="#16213e", fg="#8892b0",
                 font=("Helvetica", 10)).pack(anchor="w", pady=(10, 2))
        self.result_text = tk.Text(left, height=15, bg="#0d1b2a", fg="#a8dadc",
                                    font=("Courier", 9), relief=tk.FLAT)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # Right panel — gambar
        right = tk.Frame(main, bg="#0d1b2a")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Tabs: Original vs Annotated
        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        style = ttk.Style()
        style.configure("TNotebook", background="#0d1b2a")
        style.configure("TNotebook.Tab", background="#16213e", foreground="white",
                        padding=[10, 5])

        # Tab original
        self.tab_original = tk.Frame(self.notebook, bg="#0d1b2a")
        self.notebook.add(self.tab_original, text="📷 Original")

        self.canvas_original = tk.Label(self.tab_original, bg="#0d1b2a",
                                         text="Pilih gambar untuk memulai...",
                                         fg="#8892b0", font=("Helvetica", 12))
        self.canvas_original.pack(fill=tk.BOTH, expand=True)

        # Tab annotated
        self.tab_annotated = tk.Frame(self.notebook, bg="#0d1b2a")
        self.notebook.add(self.tab_annotated, text="🎯 Hasil Deteksi")

        self.canvas_annotated = tk.Label(self.tab_annotated, bg="#0d1b2a",
                                          text="Klik 'Deteksi!' untuk melihat hasil...",
                                          fg="#8892b0", font=("Helvetica", 12))
        self.canvas_annotated.pack(fill=tk.BOTH, expand=True)

    def _update_threshold_label(self, val):
        self.threshold_label.config(text=f"{float(val):.2f}")

    def _display_image(self, img_pil, canvas, max_size=(700, 550)):
        img_pil.thumbnail(max_size, Image.LANCZOS)
        photo = ImageTk.PhotoImage(img_pil)
        canvas.config(image=photo, text="")
        canvas.image = photo  # prevent garbage collection

    def select_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Gambar",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not path:
            return

        self.current_image_path = path
        img = Image.open(path).convert("RGB")
        self._display_image(img, self.canvas_original)

        # Reset annotated tab
        self.canvas_annotated.config(image="",
                                      text="Klik 'Deteksi!' untuk melihat hasil...")
        self.result_text.delete(1.0, tk.END)
        self.detect_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Gambar dipilih: {os.path.basename(path)}")
        self.notebook.select(self.tab_original)

    def run_detection(self):
        if not self.current_image_path or self.is_detecting:
            return

        self.is_detecting = True
        self.detect_btn.config(state=tk.DISABLED)
        self.progress.start()
        self.status_var.set("Mendeteksi... mohon tunggu")

        thread = threading.Thread(target=self._detect_thread)
        thread.daemon = True
        thread.start()

    def _detect_thread(self):
        try:
            threshold = self.threshold_var.get()
            with open(self.current_image_path, "rb") as f:
                response = requests.post(
                    f"{API_URL}/detect",
                    files={"file": f},
                    params={"threshold": threshold},
                    timeout=60
                )

            if response.status_code != 200:
                self.root.after(0, lambda: self._handle_error(
                    f"Server error: {response.status_code}"))
                return

            data = response.json()
            self.root.after(0, lambda: self._update_results(data))

        except requests.ConnectionError:
            self.root.after(0, lambda: self._handle_error(
                "Tidak bisa terhubung ke server!\n"
                "Pastikan server berjalan:\n"
                "uvicorn lab2_server:app --reload"))
        except Exception as e:
            self.root.after(0, lambda: self._handle_error(str(e)))

    def _update_results(self, data):
        self.progress.stop()
        self.is_detecting = False
        self.detect_btn.config(state=tk.NORMAL)

        # Tampilkan gambar beranotasi
        img_b64 = data["image_annotated"]
        img_bytes = base64.b64decode(img_b64)
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        self._display_image(img_pil, self.canvas_annotated)
        self.notebook.select(self.tab_annotated)

        # Tampilkan hasil teks
        n = data["num_detections"]
        w = data["image_size"]["width"]
        h = data["image_size"]["height"]
        self.status_var.set(f"✅ Selesai! {n} objek terdeteksi")

        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"Ukuran: {w}×{h}px\\n")
        self.result_text.insert(tk.END, f"Terdeteksi: {n} objek\\n")
        self.result_text.insert(tk.END, "-" * 28 + "\\n")

        for i, det in enumerate(data["detections"], 1):
            b = det["box"]
            self.result_text.insert(tk.END,
                f"{i}. {det['class']}\\n"
                f"   Score: {det['score']:.3f}\\n"
                f"   Box: ({b['xmin']:.0f},{b['ymin']:.0f})→"
                f"({b['xmax']:.0f},{b['ymax']:.0f})\\n"
            )

    def _handle_error(self, msg):
        self.progress.stop()
        self.is_detecting = False
        self.detect_btn.config(state=tk.NORMAL)
        self.status_var.set("❌ Error!")
        messagebox.showerror("Error", msg)

    def reset(self):
        self.current_image_path = None
        self.canvas_original.config(image="", text="Pilih gambar untuk memulai...")
        self.canvas_annotated.config(image="",
                                      text="Klik 'Deteksi!' untuk melihat hasil...")
        self.result_text.delete(1.0, tk.END)
        self.detect_btn.config(state=tk.DISABLED)
        self.status_var.set("Siap")
        self.notebook.select(self.tab_original)


if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectionGUI(root)
    root.mainloop()
'''

# ============================================================
# TULIS KE FILE
# ============================================================
import os

with open("lab2_server.py", "w", encoding="utf-8") as f:
    f.write(SERVER_CODE.strip())
print("✅ lab2_server.py dibuat")

with open("lab2_gui.py", "w", encoding="utf-8") as f:
    f.write(GUI_CODE.strip())
print("✅ lab2_gui.py dibuat")

print("\n" + "=" * 55)
print("LAB 2 SIAP!")
print("=" * 55)
print("\nCara menjalankan:")
print("1. Terminal 1 — Jalankan server:")
print("   cd <folder ini>")
print("   uvicorn lab2_server:app --reload --port 8000")
print("\n2. Terminal 2 — Jalankan GUI:")
print("   python lab2_gui.py")
print("\n3. Atau test API langsung di browser:")
print("   http://localhost:8000/docs  (Swagger UI)")
