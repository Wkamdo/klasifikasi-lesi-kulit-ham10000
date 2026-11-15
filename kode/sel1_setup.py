# =============================================================================
#  SKRIPSI — KLASIFIKASI MULTI-KELAS LESI KULIT
#  EfficientNetB4 + Grad-CAM pada HAM10000
#  Desain faktorial 2x2 (class weight x focal loss) + 1 kontrol baseline
#
#  Cara pakai di Google Colab:
#    1. Runtime > Change runtime type > T4 GPU
#    2. Jalankan SEL 1 (setup) sampai selesai — akan minta otorisasi Drive
#    3. Jalankan SEL 2 (praproses) — SEKALI SAJA, ~10-15 menit, hasil di-cache
#    4. Jalankan SEL 3 (smoke test) — 1 run singkat untuk cek tidak ada bug
#    5. Kalau smoke test lolos, jalankan SEL 4 (45 run penuh)
#    6. Terakhir jalankan SEL 5 (analisis statistik)
#
#  Semua hasil disimpan ke Google Drive, jadi sesi Colab terputus tidak
#  menghilangkan pekerjaan — cukup jalankan ulang selnya.
#
#  SETIAP NILAI DI SKRIP INI DIAMBIL DARI PROPOSAL. Jangan ubah tanpa
#  mengubah proposal juga.
# =============================================================================


# =============================================================================
#  SEL 1 — SETUP
# =============================================================================
# @title SEL 1 — Setup (jalankan pertama)
# @markdown Menyiapkan GPU, mount Drive, cek dataset.

import os
import sys
import json
import time
import random
import hashlib
import subprocess
from datetime import datetime

IN_COLAB = "google.colab" in sys.modules

# --- 1.1 Cek GPU -------------------------------------------------------------
if IN_COLAB:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        print("GPU:", out.stdout.strip() or "(tidak terdeteksi)")
        if not out.stdout.strip():
            print("!! Aktifkan GPU: Runtime > Change runtime type > T4 GPU")
    except Exception as e:
        print("nvidia-smi gagal:", e)

import numpy as np
import tensorflow as tf

print("TensorFlow:", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPU terdeteksi:", [g.name for g in gpus])
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("Mixed precision float16: AKTIF (menghemat VRAM)")
else:
    print("!! TANPA GPU pelatihan akan sangat lambat. Aktifkan GPU dulu.")

# --- 1.2 Mount Google Drive --------------------------------------------------
if IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive", force_remount=True)
    except Exception as e:
        print("drive.mount gagal:", type(e).__name__,
              "-> klik ikon Drive di panel kiri, pilih Mount Drive")
    if not os.path.ismount("/content/drive"):
        raise SystemExit(
            "Drive BELUM ter-mount. Klik ikon Drive di panel kiri Colab -> "
            "Mount Drive -> izinkan, lalu jalankan ulang sel ini.")
    DRIVE_ROOT = "/content/drive/MyDrive/SKRIPSI_LESI_KULIT"
else:
    DRIVE_ROOT = os.path.expanduser("~/SKRIPSI_LESI_KULIT")

DIR_CACHE = os.path.join(DRIVE_ROOT, "cache")
DIR_RESULTS = os.path.join(DRIVE_ROOT, "results")
DIR_MODELS = os.path.join(DRIVE_ROOT, "models")
DIR_FIGS = os.path.join(DRIVE_ROOT, "figures")
for d in (DIR_CACHE, DIR_RESULTS, DIR_MODELS, DIR_FIGS):
    os.makedirs(d, exist_ok=True)
print("Folder kerja:", DRIVE_ROOT)

# --- 1.3 Cek dataset ---------------------------------------------------------
# @markdown Isi `DATASET_DIR` dengan folder yang berisi:
# @markdown `HAM10000_metadata.csv`, `HAM10000_images_part_1/`, `HAM10000_images_part_2/`
# @markdown (atau satu folder `HAM10000_images/` berisi semua .jpg)
DATASET_DIR = os.path.join(DRIVE_ROOT, "dataset")

def find_dataset(root):
    """Cari HAM10000_metadata.csv dan folder citra di bawah root."""
    meta = img_dirs = None
    for dirpath, dirnames, filenames in os.walk(root):
        for f in filenames:
            if f.lower() == "ham10000_metadata.csv" and meta is None:
                meta = os.path.join(dirpath, f)
        base = os.path.basename(dirpath).lower()
        if base.startswith("ham10000_images") and not dirnames:
            img_dirs = img_dirs or []
            img_dirs.append(dirpath)
    return meta, img_dirs or []

META_CSV, IMG_DIRS = find_dataset(DATASET_DIR)
print("metadata :", META_CSV)
print("folder citra:", IMG_DIRS)

if not META_CSV or not IMG_DIRS:
    print("\n!! Dataset belum ada. Upload ke Drive pada folder:")
    print("   ", DATASET_DIR)
    print("   Struktur yang diharapkan:")
    print("     dataset/HAM10000_metadata.csv")
    print("     dataset/HAM10000_images_part_1/  (berisi .jpg, boleh bersubfolder kelas)")
    print("     dataset/HAM10000_images_part_2/")
    raise SystemExit("Dataset belum siap.")

# --- 1.4 Cek split_seed42 ----------------------------------------------------
# @markdown Upload 3 file ini dari komputer ke `DRIVE_ROOT/split_seed42/`:
# @markdown `train.txt`, `val.txt`, `test.txt` (daftar lesion_id hasil seed 42).
SPLIT_DIR = os.path.join(DRIVE_ROOT, "split_seed42")
SPLIT_FILES = {k: os.path.join(SPLIT_DIR, f"{k}.txt")
               for k in ("train", "val", "test")}
missing = [k for k, v in SPLIT_FILES.items() if not os.path.exists(v)]
if missing:
    print("\n!! File split belum ada:", missing)
    print("   Upload train.txt, val.txt, test.txt ke:", SPLIT_DIR)
    raise SystemExit("Split belum siap.")

SPLIT_IDS = {}
for k, p in SPLIT_FILES.items():
    SPLIT_IDS[k] = [x.strip() for x in open(p) if x.strip()]
print("\nSplit seed 42 (level lesion_id):")
for k in ("train", "val", "test"):
    print(f"   {k:6s} {len(SPLIT_IDS[k]):5d} lesion_id")
print(f"   total  {sum(len(v) for v in SPLIT_IDS.values()):5d}")
print("   -> proposal Tabel 3.2: 5973 / 743 / 754 lesi")

# --- 1.5 Konstanta (SEMUA dari proposal) -------------------------------------
IMG_SIZE = 224                 # proposal: 224 x 224
BATCH_SIZE = 32                # proposal: batch size 32 (251 langkah/epoch)
EPOCHS = 50                    # proposal: maksimal 50 epoch
LEARNING_RATE = 1e-4           # proposal Tabel 3.10: 1 x 10^-4
DROPOUT_RATE = 0.5             # proposal Tabel 3.10: 0.5
ES_PATIENCE = 10               # proposal Tabel 3.10: EarlyStopping patience 10
RLR_FACTOR = 0.5               # proposal Tabel 3.10: ReduceLROnPlateau factor 0.5
RLR_PATIENCE = 5               # proposal Tabel 3.10: patience 5
RLR_MIN_LR = 1e-6              # proposal Tabel 3.10: min_lr 1e-6
FOCAL_GAMMA = 2.0              # proposal: gamma 2,0 (Khalid 2026; Zhao 2025)
FOCAL_ALPHA = 1.0              # proposal: alpha 1,0 (hindari pembobotan ganda)
MIXUP_LAMBDA = 0.2             # proposal: MixUp lambda 0,2
CW_MIN, CW_MAX = 1.0, 20.0     # proposal: wc = clamp(Ntotal/(K*Nc), 1,0 ; 20,0)

SEEDS = [20261014, 42, 1337, 7919, 20250101, 314159, 271828, 424242, 8675309]
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Skenario: desain faktorial 2x2 (class weight x focal loss) + baseline S1.
# data-level = augmentasi + oversampling MixUp (selalu bersama, sesuai proposal)
SCENARIOS = {
    "S1": dict(data=False, cw=False, focal=False,
               nama="Baseline EfficientNetB4 (tanpa penanganan imbalance)"),
    "S2": dict(data=True,  cw=False, focal=False,
               nama="+ Augmentasi + Oversampling (data-level)"),
    "S3": dict(data=True,  cw=True,  focal=False,
               nama="+ Class Weight"),
    "S4": dict(data=True,  cw=False, focal=True,
               nama="+ Focal Loss"),
    "S5": dict(data=True,  cw=True,  focal=True,
               nama="+ Class Weight + Focal Loss (utama)"),
}

print("\n" + "=" * 70)
print("KONFIGURASI (dari proposal)")
print("=" * 70)
print(f"  citra        : {IMG_SIZE}x{IMG_SIZE}, batch {BATCH_SIZE}, maks {EPOCHS} epoch")
print(f"  optimizer    : Adam lr {LEARNING_RATE}, dropout {DROPOUT_RATE}")
print(f"  focal loss   : gamma {FOCAL_GAMMA}, alpha {FOCAL_ALPHA}")
print(f"  MixUp        : lambda {MIXUP_LAMBDA} (kelas minoritas, on-the-fly)")
print(f"  class weight : clamp(Ntotal/(K*Nc), {CW_MIN} ; {CW_MAX})")
print(f"  seed         : {len(SEEDS)} buah -> {len(SCENARIOS)} skenario x {len(SEEDS)} = "
      f"{len(SCENARIOS)*len(SEEDS)} run")
print("=" * 70)
print("SEL 1 SELESAI. Lanjut ke SEL 2 (praproses).")
