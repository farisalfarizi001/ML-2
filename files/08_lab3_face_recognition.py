"""
LAB 3 - Sistem Face Recognition Lokal dengan InsightFace
Modul 2: Object Detection, Segmentation, dan Transfer Learning

Fitur:
- Build database dari folder known_faces/
- Recognize gambar tunggal
- Live webcam recognition
- Threshold tuning + ROC curve
- FA1: Threshold sensitivity analysis
- FA2: Enrollment size vs accuracy

CARA MENJALANKAN:
  python 08_lab3_face_recognition.py

STRUKTUR FOLDER:
  known_faces/
    NamaOrang1/
      foto1.jpg
      foto2.jpg
    NamaOrang2/
      foto1.jpg
  test_images/   ← foto untuk testing
"""

import cv2
import numpy as np
import pickle
import os
import sys
import time
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations

try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("⚠️  InsightFace belum terinstall. Install dengan:")
    print("   pip install insightface onnxruntime opencv-python numpy")

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR = Path("known_faces")
TEST_IMAGES_DIR = Path("test_images")
DB_PATH = "face_db.pkl"
THRESHOLD = 0.45          # Default threshold cosine similarity
MODEL_NAME = "buffalo_l"  # buffalo_l = akurasi tinggi, buffalo_s = lebih cepat

# ============================================================
# INISIALISASI MODEL
# ============================================================
def init_model():
    """Inisialisasi InsightFace model."""
    if not INSIGHTFACE_AVAILABLE:
        raise ImportError("InsightFace tidak terinstall!")

    print(f"🔄 Memuat model InsightFace ({MODEL_NAME})...")
    app = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("✅ Model siap!")
    return app

# ============================================================
# BUILD DATABASE
# ============================================================
def build_database(app):
    """
    Scan known_faces/<NamaOrang>/*.jpg
    Buat dictionary {nama: mean_embedding_vector}
    """
    if not KNOWN_FACES_DIR.exists():
        print(f"❌ Folder '{KNOWN_FACES_DIR}' tidak ditemukan!")
        print(f"   Buat folder dan isi dengan subfolder per orang:")
        print(f"   known_faces/NamaAnda/foto1.jpg")
        # Buat folder demo
        KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
        (KNOWN_FACES_DIR / "contoh_orang").mkdir(exist_ok=True)
        print(f"   Folder '{KNOWN_FACES_DIR}' sudah dibuat. Isi dengan foto!")
        return {}

    db = {}
    person_dirs = sorted([d for d in KNOWN_FACES_DIR.iterdir() if d.is_dir()])

    if not person_dirs:
        print(f"⚠️  Tidak ada subfolder di '{KNOWN_FACES_DIR}'")
        return {}

    print(f"\n{'='*50}")
    print(f"MEMBANGUN DATABASE WAJAH")
    print(f"{'='*50}")

    for person_dir in person_dirs:
        person_name = person_dir.name
        embeddings = []

        img_files = list(person_dir.glob("*.jpg")) + \
                    list(person_dir.glob("*.jpeg")) + \
                    list(person_dir.glob("*.png"))

        if not img_files:
            print(f"[SKIP] {person_name}: tidak ada gambar")
            continue

        print(f"\n📁 {person_name} ({len(img_files)} foto):")

        for img_path in sorted(img_files):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  ⚠️  Tidak bisa baca: {img_path.name}")
                continue

            faces = app.get(img)
            if not faces:
                print(f"  ⚠️  Tidak ada wajah terdeteksi: {img_path.name}")
                continue

            # Ambil wajah terbesar
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            embeddings.append(face.embedding)
            print(f"  ✅ {img_path.name} — wajah terdeteksi, embedding diambil")

        if embeddings:
            mean_emb = np.stack(embeddings).mean(axis=0)
            mean_emb = mean_emb / np.linalg.norm(mean_emb)  # L2 normalize
            db[person_name] = {
                "embedding": mean_emb,
                "n_photos": len(embeddings),
                "all_embeddings": embeddings  # simpan semua untuk analisis FA2
            }
            print(f"  ✅ Terdaftar: {person_name} ({len(embeddings)} foto valid)")
        else:
            print(f"  ❌ Tidak ada wajah valid untuk {person_name}")

    # Simpan database
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)
    print(f"\n✅ Database disimpan ke '{DB_PATH}' ({len(db)} identitas)")
    return db

# ============================================================
# RECOGNIZE SATU GAMBAR
# ============================================================
def recognize_image(img_path, db, app, threshold=THRESHOLD):
    """Deteksi dan kenali semua wajah dalam gambar."""
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"❌ Tidak bisa baca: {img_path}")
        return None, []

    faces = app.get(img)
    results = []

    for face in faces:
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        query_emb = face.embedding / np.linalg.norm(face.embedding)

        # Cosine similarity terhadap semua identitas
        best_name, best_sim = "Unknown", -1.0
        for name, info in db.items():
            ref_emb = info["embedding"] if isinstance(info, dict) else info
            sim = float(np.dot(query_emb, ref_emb))
            if sim > best_sim:
                best_sim, best_name = sim, name

        if best_sim < threshold:
            label = f"Unknown ({best_sim:.2f})"
            color = (0, 0, 220)  # merah
        else:
            label = f"{best_name} ({best_sim:.2f})"
            color = (0, 200, 0)  # hijau

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        results.append((best_name, best_sim))

    return img, results

# ============================================================
# LIVE WEBCAM
# ============================================================
def live_recognition(db, app, threshold=THRESHOLD):
    """Jalankan face recognition real-time dari webcam."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Tidak bisa membuka kamera!")
        return

    print("📹 Webcam aktif. Tekan 'q' untuk keluar, 'r' untuk rebuild database.")
    fps_time = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Deteksi setiap 3 frame untuk performa
        if frame_count % 3 == 0:
            faces = app.get(frame)
            for face in faces:
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                query_emb = face.embedding / np.linalg.norm(face.embedding)

                best_name, best_sim = "Unknown", -1.0
                for name, info in db.items():
                    ref_emb = info["embedding"] if isinstance(info, dict) else info
                    sim = float(np.dot(query_emb, ref_emb))
                    if sim > best_sim:
                        best_sim, best_name = sim, name

                if best_sim < threshold:
                    label = f"Unknown ({best_sim:.2f})"
                    color = (0, 0, 220)
                else:
                    label = f"{best_name} ({best_sim:.2f})"
                    color = (0, 200, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # FPS counter
        frame_count += 1
        if frame_count % 30 == 0:
            fps = 30 / (time.time() - fps_time)
            fps_time = time.time()
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Threshold: {threshold:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Face Recognition (q=quit, r=rebuild)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            print("🔄 Membangun ulang database...")
            db = build_database(app)

    cap.release()
    cv2.destroyAllWindows()

# ============================================================
# FA1: THRESHOLD SENSITIVITY ANALYSIS
# ============================================================
def analyze_threshold_sensitivity(db, app, test_dir=TEST_IMAGES_DIR):
    """
    Plot distribusi cosine similarity untuk:
    - Genuine pairs (orang sama)
    - Impostor pairs (orang berbeda)
    """
    print("\n" + "="*55)
    print("FA1: THRESHOLD SENSITIVITY ANALYSIS")
    print("="*55)

    if not test_dir.exists() or len(list(test_dir.glob("*.jpg"))) == 0:
        print(f"⚠️  Folder '{test_dir}' kosong atau tidak ada.")
        print("   Menggunakan embeddings dari database untuk simulasi...")

        # Simulasi dari database embeddings
        genuine_sims = []
        impostor_sims = []

        names = list(db.keys())
        for name, info in db.items():
            all_embs = info.get("all_embeddings", [info["embedding"]])
            # Genuine pairs: antara semua foto orang yang sama
            if len(all_embs) >= 2:
                normalized = [e / np.linalg.norm(e) for e in all_embs]
                for i, j in combinations(range(len(normalized)), 2):
                    sim = float(np.dot(normalized[i], normalized[j]))
                    genuine_sims.append(sim)

        # Impostor pairs: antara embedding mean orang berbeda
        name_list = list(db.keys())
        for i, j in combinations(range(len(name_list)), 2):
            emb_i = db[name_list[i]]["embedding"]
            emb_j = db[name_list[j]]["embedding"]
            sim = float(np.dot(emb_i, emb_j))
            impostor_sims.append(sim)

        if not genuine_sims:
            print("❌ Tidak cukup data untuk analisis. Butuh minimal 2 foto per orang.")
            return

    # Plot distribusi
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("FA1: Distribusi Cosine Similarity\n(Genuine vs Impostor Pairs)",
                 fontsize=14, fontweight="bold")

    # Histogram
    axes[0].hist(genuine_sims, bins=20, alpha=0.7, color="#2196F3",
                 label=f"Genuine ({len(genuine_sims)} pairs)", density=True)
    axes[0].hist(impostor_sims, bins=20, alpha=0.7, color="#F44336",
                 label=f"Impostor ({len(impostor_sims)} pairs)", density=True)
    axes[0].axvline(x=THRESHOLD, color="green", linestyle="--", linewidth=2,
                   label=f"Default τ = {THRESHOLD}")
    axes[0].set_xlabel("Cosine Similarity")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Distribusi Similarity")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ROC curve
    thresholds = np.linspace(0, 1, 100)
    tars, fars = [], []
    for tau in thresholds:
        tar = sum(1 for s in genuine_sims if s >= tau) / max(len(genuine_sims), 1)  # True Accept Rate
        far = sum(1 for s in impostor_sims if s >= tau) / max(len(impostor_sims), 1)  # False Accept Rate
        tars.append(tar)
        fars.append(far)

    axes[1].plot(fars, tars, "b-", linewidth=2, label="ROC Curve")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    axes[1].fill_between(fars, tars, alpha=0.1)
    axes[1].set_xlabel("False Accept Rate (FAR)")
    axes[1].set_ylabel("True Accept Rate (TAR)")
    axes[1].set_title("ROC Curve (gaya sederhana)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("FA1_threshold_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Plot disimpan: FA1_threshold_sensitivity.png")

    # Statistik
    if genuine_sims:
        print(f"\n📊 Genuine pairs   : mean={np.mean(genuine_sims):.3f}, std={np.std(genuine_sims):.3f}")
    if impostor_sims:
        print(f"📊 Impostor pairs  : mean={np.mean(impostor_sims):.3f}, std={np.std(impostor_sims):.3f}")


# ============================================================
# FA2: ENROLLMENT SIZE VS ACCURACY
# ============================================================
def analyze_enrollment_size(db, app):
    """
    Uji pengaruh jumlah foto enrollment terhadap akurasi.
    """
    print("\n" + "="*55)
    print("FA2: ENROLLMENT SIZE VS ACCURACY")
    print("="*55)

    enrollment_sizes = [1, 3, 5, 10]
    results = {}

    for name, info in db.items():
        all_embs = info.get("all_embeddings", [])
        if len(all_embs) < 5:
            print(f"⚠️  {name}: hanya {len(all_embs)} foto, minimal butuh 5 untuk analisis penuh")
            continue

        normalized = [e / np.linalg.norm(e) for e in all_embs]
        n = len(normalized)
        results[name] = {}

        for k in enrollment_sizes:
            if k >= n:
                break
            # Gunakan k foto pertama sebagai enrollment
            enroll_embs = normalized[:k]
            # Sisa foto sebagai test
            test_embs = normalized[k:min(k + 5, n)]  # max 5 test foto

            # Mean embedding dari enrollment
            mean_enroll = np.mean(enroll_embs, axis=0)
            mean_enroll /= np.linalg.norm(mean_enroll)

            # Hitung similarity
            sims = [float(np.dot(te, mean_enroll)) for te in test_embs]
            avg_sim = np.mean(sims) if sims else 0.0
            results[name][k] = avg_sim

    # Plot
    if not results:
        print("❌ Tidak cukup data untuk analisis.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    fig.suptitle("FA2: Enrollment Size vs Recognition Accuracy",
                 fontsize=14, fontweight="bold")

    for name, data in results.items():
        sizes = sorted(data.keys())
        sims = [data[k] for k in sizes]
        ax.plot(sizes, sims, "o-", linewidth=2, markersize=8, label=name)

    ax.axhline(y=THRESHOLD, color="red", linestyle="--",
               label=f"Threshold τ = {THRESHOLD}")
    ax.set_xlabel("Jumlah Foto Enrollment")
    ax.set_ylabel("Rata-rata Cosine Similarity")
    ax.set_title("Pengaruh Jumlah Foto Enrollment terhadap Similarity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(enrollment_sizes)

    plt.tight_layout()
    plt.savefig("FA2_enrollment_size.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Plot disimpan: FA2_enrollment_size.png")

    # Print tabel
    print("\n📊 Rata-rata Cosine Similarity per Enrollment Size:")
    print(f"{'Nama':<20}", end="")
    for k in enrollment_sizes:
        print(f"  {k} foto", end="")
    print()
    print("-" * 60)
    for name, data in results.items():
        print(f"{name:<20}", end="")
        for k in enrollment_sizes:
            val = data.get(k, "-")
            print(f"  {val:.3f}" if isinstance(val, float) else f"  {val:>6}", end="")
        print()


# ============================================================
# THRESHOLD TUNING (Lab 3 Step 3)
# ============================================================
def threshold_tuning(db, app, test_images_list=None):
    """
    Uji berbagai threshold dan plot TAR vs FAR (gaya ROC).
    """
    print("\n" + "="*55)
    print("LAB 3 STEP 3: THRESHOLD TUNING")
    print("="*55)

    thresholds_to_test = [0.3, 0.4, 0.5, 0.6]
    results_table = []

    if test_images_list is None:
        print("ℹ️  Tidak ada test images. Menggunakan simulasi dari database.")
        # Gunakan semua embeddings yang ada
        all_sims_genuine = []
        all_sims_impostor = []

        names = list(db.keys())
        for name, info in db.items():
            all_embs = info.get("all_embeddings", [info["embedding"]])
            normalized = [e / np.linalg.norm(e) for e in all_embs]
            if len(normalized) >= 2:
                for i, j in combinations(range(len(normalized)), 2):
                    sim = float(np.dot(normalized[i], normalized[j]))
                    all_sims_genuine.append((sim, True))

        for i, j in combinations(range(len(names)), 2):
            emb_i = db[names[i]]["embedding"]
            emb_j = db[names[j]]["embedding"]
            sim = float(np.dot(emb_i, emb_j))
            all_sims_impostor.append((sim, False))

        all_sims = all_sims_genuine + all_sims_impostor

        print(f"\n{'Threshold':>12} {'TAR':>8} {'FAR':>8} {'Keterangan'}")
        print("-" * 50)

        for tau in thresholds_to_test:
            tar = sum(1 for sim, genuine in all_sims_genuine if sim >= tau) / max(len(all_sims_genuine), 1)
            far = sum(1 for sim, genuine in all_sims_impostor if sim >= tau) / max(len(all_sims_impostor), 1)
            note = "Ketat" if tau < 0.4 else ("Longgar" if tau > 0.5 else "Seimbang")
            print(f"{tau:>12.1f} {tar:>8.3f} {far:>8.3f} {note}")
            results_table.append({"threshold": tau, "TAR": tar, "FAR": far})

    return results_table


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("  LAB 3: FACE RECOGNITION LOKAL — InsightFace")
    print("=" * 60)

    if not INSIGHTFACE_AVAILABLE:
        print("\n❌ InsightFace belum terinstall!")
        print("   Install dulu: pip install insightface onnxruntime opencv-python numpy")
        sys.exit(1)

    # Init model
    app = init_model()

    # Load atau build database
    if os.path.exists(DB_PATH):
        print(f"\n📂 Memuat database dari '{DB_PATH}'...")
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
        print(f"   Dimuat {len(db)} identitas: {list(db.keys())}")
    else:
        print(f"\n🏗️  Membangun database baru dari '{KNOWN_FACES_DIR}'...")
        db = build_database(app)

    if not db:
        print("\n⚠️  Database kosong! Isi folder 'known_faces/' dulu.")
        print("   Struktur: known_faces/NamaOrang/foto1.jpg, foto2.jpg, ...")
        return

    # Menu
    while True:
        print("\n" + "="*45)
        print("PILIH MODE:")
        print("  1 - Uji gambar tunggal")
        print("  2 - Live webcam recognition")
        print("  3 - Rebuild database")
        print("  4 - FA1: Threshold sensitivity analysis")
        print("  5 - FA2: Enrollment size vs accuracy")
        print("  6 - Lab3 Step3: Threshold tuning")
        print("  0 - Keluar")
        print("="*45)
        mode = input("Pilih (0-6): ").strip()

        if mode == "1":
            img_path = input("Path gambar: ").strip()
            result_img, results = recognize_image(img_path, db, app, THRESHOLD)
            if result_img is not None:
                print(f"\nHasil: {results}")
                cv2.imshow("Hasil Recognition", result_img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        elif mode == "2":
            live_recognition(db, app, THRESHOLD)

        elif mode == "3":
            db = build_database(app)

        elif mode == "4":
            analyze_threshold_sensitivity(db, app)

        elif mode == "5":
            analyze_enrollment_size(db, app)

        elif mode == "6":
            threshold_tuning(db, app)

        elif mode == "0":
            print("Keluar. Sampai jumpa!")
            break
        else:
            print("Pilihan tidak valid.")


if __name__ == "__main__":
    main()
