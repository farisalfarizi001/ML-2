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
                "Tidak bisa terhubung ke server!
"
                "Pastikan server berjalan:
"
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
        self.result_text.insert(tk.END, f"Ukuran: {w}×{h}px\n")
        self.result_text.insert(tk.END, f"Terdeteksi: {n} objek\n")
        self.result_text.insert(tk.END, "-" * 28 + "\n")

        for i, det in enumerate(data["detections"], 1):
            b = det["box"]
            self.result_text.insert(tk.END,
                f"{i}. {det['class']}\n"
                f"   Score: {det['score']:.3f}\n"
                f"   Box: ({b['xmin']:.0f},{b['ymin']:.0f})→"
                f"({b['xmax']:.0f},{b['ymax']:.0f})\n"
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