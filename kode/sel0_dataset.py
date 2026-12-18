# =============================================================================
#  SEL 0 — AMBIL DATASET (jalankan sekali, SEBELUM SEL 1)
# =============================================================================
# @title SEL 0 — Unduh HAM10000 dari Harvard Dataverse (sekali saja, ~2-3 GB)
# @markdown Kalau dataset HAM10000 belum ada di Drive, jalankan sel ini untuk
# @markdown mengunduhnya otomatis dari repositori publik Harvard Dataverse
# @markdown (DOI: 10.7910/DVN/DBW86T). Kalau sudah ada, sel ini langsung selesai.
#
# Catatan teknis:
#   - Dataverse menolak User-Agent bawaan Python-urllib (HTTP 403) -> dipakai
#     header User-Agent peramban pada setiap permintaan.
#   - Metadata aslinya HAM10000_metadata.tab (delimiter TAB) -> dikonversi ke
#     HAM10000_metadata.csv berkoma supaya SEL 2 bisa membacanya langsung.

import os
import sys
import csv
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
N_CITRA = 10015


def hitung_jpg(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(".jpg"))


n_ada = hitung_jpg(P1) + hitung_jpg(P2)
if os.path.exists(META) and n_ada == N_CITRA:
    print("Dataset sudah ada di Drive:", n_ada, "citra")
    print("  metadata:", META)
    print("\nTidak perlu unduh. Lanjut ke SEL 1.")
    raise SystemExit(0)

print("Dataset belum lengkap (%d/%d citra). Mengunduh dari Harvard Dataverse "
      "(DOI: 10.7910/DVN/DBW86T)..." % (n_ada, N_CITRA))

UA = {"User-Agent": "Mozilla/5.0 (kompatibel; sel0_dataset skripsi)"}
API = "https://dataverse.harvard.edu/api"


def dv_baca(url, timeout=900):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout)


# --- 1. Ambil daftar berkas dari API Dataverse -------------------------------
url_meta = API + "/datasets/:persistentId/?persistentId=doi:10.7910/DVN/DBW86T"
with dv_baca(url_meta, timeout=120) as r:
    info = json.load(r)
files = info["data"]["latestVersion"]["files"]
peta = {f["dataFile"]["filename"]: f["dataFile"]["id"] for f in files}
print("Jumlah berkas di Dataverse:", len(peta))


def cari(pola):
    for nama in peta:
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
    raise SystemExit("Berkas HAM10000 tidak lengkap di Dataverse: " + str(sorted(peta)))


# --- 2. Unduh (ke .part lalu rename supaya tidak pernah setengah jadi) -------
def unduh(nama, tujuan):
    tmp = tujuan + ".part"
    print("  mengunduh", nama, "->", tujuan)
    with dv_baca(API + "/access/datafile/" + str(peta[nama])) as r, \
            open(tmp, "wb") as f:
        while True:
            blok = r.read(1 << 20)
            if not blok:
                break
            f.write(blok)
    os.replace(tmp, tujuan)


# --- 3. Metadata: .tab (TAB) -> HAM10000_metadata.csv (koma) -----------------
tab_path = os.path.join(DATASET_DIR, nama_meta)
unduh(nama_meta, tab_path)
with open(tab_path, newline="", encoding="utf-8") as fi, \
        open(META, "w", newline="", encoding="utf-8") as fo:
    rd = csv.reader(fi, delimiter="\t")
    wr = csv.writer(fo)
    for baris in rd:
        wr.writerow(baris)
os.remove(tab_path)
print("  metadata ->", META)

# --- 4. Citra: dua arsip zip datar (5.000 + 5.015 jpg) -----------------------
for nama_zip, folder, target in ((nama_p1, P1, 5000), (nama_p2, P2, 5015)):
    if hitung_jpg(folder) >= target:
        print("  " + os.path.basename(folder) + " sudah ada -> dilewati")
        continue
    zpath = os.path.join(DATASET_DIR, nama_zip)
    unduh(nama_zip, zpath)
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
    print("  " + os.path.basename(folder) + ":", hitung_jpg(folder), "jpg")

# --- 5. Verifikasi ------------------------------------------------------------
print("\n" + "=" * 70)
print("VERIFIKASI DATASET")
print("=" * 70)
print("  metadata :", "ADA" if os.path.exists(META) else "TIDAK ADA", META)
print("  part_1   :", hitung_jpg(P1), "file citra")
print("  part_2   :", hitung_jpg(P2), "file citra")
n_total = hitung_jpg(P1) + hitung_jpg(P2)
assert n_total == N_CITRA, "jumlah citra %d != %d — ulangi SEL 0" % (n_total, N_CITRA)
print("  total    :", n_total, "(sesuai HAM10000: 5.000 + 5.015)")
print("\nSEL 0 SELESAI. Lanjut ke SEL 1.")
