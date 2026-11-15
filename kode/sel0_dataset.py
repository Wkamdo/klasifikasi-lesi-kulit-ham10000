# =============================================================================
#  SEL 0 — AMBIL DATASET (jalankan sekali, SEBELUM SEL 1)
# =============================================================================
# @title SEL 0 — Unduh HAM10000 (sekali saja, ~2-3 GB)
# @markdown Kalau dataset HAM10000 belum ada di Drive, jalankan sel ini untuk
# @markdown mengunduhnya otomatis. Kalau sudah ada, sel ini langsung selesai.
# @markdown
# @markdown Butuh akun Kaggle: unduh `kaggle.json` dari
# @markdown kaggle.com > Settings > API > Create New Token, lalu upload saat diminta.

import os
import sys
import json
import shutil

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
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

DATASET_DIR = os.path.join(DRIVE_ROOT, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

META = os.path.join(DATASET_DIR, "HAM10000_metadata.csv")
P1 = os.path.join(DATASET_DIR, "HAM10000_images_part_1")
P2 = os.path.join(DATASET_DIR, "HAM10000_images_part_2")

sudah_ada = (os.path.exists(META)
             and os.path.isdir(P1) and len(os.listdir(P1)) > 0
             and os.path.isdir(P2) and len(os.listdir(P2)) > 0)

if sudah_ada:
    n1 = sum(len(f) for _, _, f in os.walk(P1))
    n2 = sum(len(f) for _, _, f in os.walk(P2))
    print("Dataset sudah ada di Drive.")
    print(f"  HAM10000_images_part_1: {n1} file")
    print(f"  HAM10000_images_part_2: {n2} file")
    print(f"  total: {n1+n2} (seharusnya 10.015)")
    print("\nTidak perlu unduh. Lanjut ke SEL 1.")
    raise SystemExit(0)

print("Dataset belum ada. Mulai proses unduh...")

# --- 1. Pasang kaggle CLI ----------------------------------------------------
if IN_COLAB:
    os.system("pip -q install -U kaggle")

# --- 2. Siapkan kredensial ---------------------------------------------------
KAGGLE_DIR = os.path.expanduser("~/.kaggle")
os.makedirs(KAGGLE_DIR, exist_ok=True)
KJ = os.path.join(KAGGLE_DIR, "kaggle.json")

if not os.path.exists(KJ):
    # coba ambil dari Drive dulu (kalau pernah disimpan)
    kj_drive = os.path.join(DRIVE_ROOT, "kaggle.json")
    if os.path.exists(kj_drive):
        shutil.copy(kj_drive, KJ)
        print("kaggle.json diambil dari Drive.")
    elif IN_COLAB:
        from google.colab import files
        print("\nUpload file kaggle.json (dari kaggle.com > Settings > API):")
        up = files.upload()
        if not up:
            raise SystemExit("kaggle.json tidak diupload.")
        nama = next(iter(up))
        shutil.copy(nama, KJ)
        shutil.copy(KJ, kj_drive)   # simpan ke Drive untuk lain kali
        print("kaggle.json disimpan (juga ke Drive).")
    else:
        raise SystemExit("Letakkan kaggle.json di " + KJ)

os.chmod(KJ, 0o600)

# Token format baru Kaggle (KGAT_...) dibaca CLI dari variabel lingkungan,
# bukan dari kaggle.json.
try:
    _k = json.load(open(KJ)).get("key", "")
except Exception:
    _k = ""
if _k.startswith("KGAT_"):
    os.environ["KAGGLE_API_TOKEN"] = _k
    print("Token Kaggle format baru terdeteksi (KGAT_).")

# --- 3. Unduh -----------------------------------------------------------------
print("\nMengunduh dataset HAM10000 dari Kaggle (~2-3 GB)...")
print("Dataset: kmader/skin-cancer-mnist-ham10000")
kode = os.system(
    f'kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 '
    f'-p "{DATASET_DIR}" --unzip'
)
if kode != 0:
    raise SystemExit("Unduhan gagal. Cek kaggle.json dan koneksi.")

# --- 4. Rapikan struktur ------------------------------------------------------
print("\nMerapikan struktur folder...")
# Kaggle menyimpan dalam berbagai bentuk; normalkan ke:
#   dataset/HAM10000_metadata.csv
#   dataset/HAM10000_images_part_1/*.jpg (atau bersubfolder kelas)
#   dataset/HAM10000_images_part_2/*.jpg
for dirpath, dirnames, filenames in os.walk(DATASET_DIR):
    for f in filenames:
        if f.lower() == "ham10000_metadata.csv":
            if dirpath != DATASET_DIR:
                shutil.move(os.path.join(dirpath, f), META)
    # folder citra part_1 / part_2
    for d in list(dirnames):
        low = d.lower()
        if "part_1" in low or "part1" in low:
            if os.path.abspath(os.path.join(dirpath, d)) != os.path.abspath(P1):
                if not os.path.exists(P1):
                    shutil.move(os.path.join(dirpath, d), P1)
        if "part_2" in low or "part2" in low:
            if os.path.abspath(os.path.join(dirpath, d)) != os.path.abspath(P2):
                if not os.path.exists(P2):
                    shutil.move(os.path.join(dirpath, d), P2)

# --- 5. Verifikasi ------------------------------------------------------------
print("\n" + "=" * 70)
print("VERIFIKASI DATASET")
print("=" * 70)
print("  metadata :", "ADA" if os.path.exists(META) else "TIDAK ADA", META)
for label, p in [("part_1", P1), ("part_2", P2)]:
    if os.path.isdir(p):
        n = sum(len(f) for _, _, f in os.walk(p))
        print(f"  {label}   : {n} file citra")
    else:
        print(f"  {label}   : TIDAK ADA")

# fallback: cari semua jpg kalau part_1/part_2 tidak terbentuk
if not (os.path.isdir(P1) and os.path.isdir(P2)):
    semua = []
    for dirpath, _, filenames in os.walk(DATASET_DIR):
        semua += [f for f in filenames if f.lower().endswith(".jpg")]
    print(f"\n  (fallback) total .jpg ditemukan: {len(semua)}")
    if len(semua) >= 10000:
        print("  Citra lengkap, tapi strukturnya belum part_1/part_2.")
        print("  SEL 1 sudah bisa menemukan citra lewat penelusuran rekursif —")
        print("  jadi lanjut saja ke SEL 1.")

print("\nSEL 0 SELESAI. Lanjut ke SEL 1.")
