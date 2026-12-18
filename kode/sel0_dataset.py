# =============================================================================
#  SEL 0 — AMBIL DATASET (jalankan sekali, SEBELUM SEL 1)
# =============================================================================
# @title SEL 0 — Unduh HAM10000 dari Harvard Dataverse (sekali saja, ~2-3 GB)
# @markdown Kalau dataset HAM10000 belum ada di Drive, jalankan sel ini untuk
# @markdown mengunduhnya otomatis dari repositori publik Harvard Dataverse
# @markdown (DOI: 10.7910/DVN/DBW86T). Kalau sudah ada, sel ini langsung selesai.

import os
import sys
import json
import shutil
import zipfile
import urllib.request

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

print("Dataset belum ada. Mengunduh dari Harvard Dataverse (DOI: 10.7910/DVN/DBW86T)...")

DATASET_DOI = "doi:10.7910/DVN/DBW86T"
API = "https://dataverse.harvard.edu/api"

# --- 1. Ambil daftar berkas dari API Dataverse -------------------------------
url_meta = f"{API}/datasets/:persistentId/?persistentId={DATASET_DOI}"
with urllib.request.urlopen(url_meta, timeout=120) as r:
    info = json.load(r)
files = info["data"]["latestVersion"]["files"]
by_name = {f["dataFile"]["filename"]: f["dataFile"]["id"] for f in files}
print("Jumlah berkas di Dataverse:", len(by_name))

def cari(pola):
    for nama in by_name:
        if pola in nama.lower():
            return nama
    return None

nama_meta = cari("metadata")
nama_p1 = cari("part_1") or cari("part1")
nama_p2 = cari("part_2") or cari("part2")
print("  metadata :", nama_meta)
print("  part 1   :", nama_p1)
print("  part 2   :", nama_p2)
if not (nama_meta and nama_p1 and nama_p2):
    raise SystemExit("Berkas HAM10000 tidak lengkap di Dataverse: " + str(sorted(by_name)))

# --- 2. Unduh berkas ----------------------------------------------------------
def unduh(nama, tujuan):
    fid = by_name[nama]
    url = f"{API}/access/datafile/{fid}?gbrecs=true"
    print("  mengunduh", nama, "->", tujuan)
    urllib.request.urlretrieve(url, tujuan)

unduh(nama_meta, META)
for nama_zip, folder in [(nama_p1, P1), (nama_p2, P2)]:
    zpath = os.path.join(DATASET_DIR, nama_zip)
    unduh(nama_zip, zpath)
    print("  mengekstrak", nama_zip)
    os.makedirs(folder, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(folder)
    os.remove(zpath)
    # ratakan bila di dalam zip masih ada subfolder
    for root, _, fs in os.walk(folder):
        for f in fs:
            if f.lower().endswith(".jpg"):
                src = os.path.join(root, f)
                dst = os.path.join(folder, f)
                if os.path.abspath(src) != os.path.abspath(dst):
                    shutil.move(src, dst)

# --- 3. Verifikasi ------------------------------------------------------------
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
