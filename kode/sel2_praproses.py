# =============================================================================
#  SEL 2 — PRAPROSES & CACHE  (jalankan SEKALI SAJA)
# =============================================================================
# @title SEL 2 — Praproses & cache (sekali saja, ~10-15 menit)
# @markdown Membaca 10.015 citra, resize 224x224, CLAHE, lalu menyimpannya
# @markdown pada rentang [0,255] (pembagian 255 dilakukan di dalam model).
# @markdown Setelah ini, 45 run berikutnya tinggal membaca cache (cepat).

import os
import glob
import json
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf

# Sel 2 bergantung pada variabel dari SEL 1. Kalau kernel sempat restart,
# variabel itu hilang dan pesan NameError membingungkan. Berhenti jelas saja.
if "META_CSV" not in globals():
    raise SystemExit(
        "Variabel dari SEL 1 tidak ada (kernel sempat restart).\n"
        "Jalankan SEL 1 dulu, baru SEL 2.")

# --- 2.1 Baca metadata -------------------------------------------------------
# Dataverse menyimpan metadata berdelimiter TAB; berkas hasil SEL 0 sudah CSV.
with open(META_CSV, encoding="utf-8") as _mf:
    _sep = "\t" if "\t" in _mf.readline() else ","
meta = pd.read_csv(META_CSV, sep=_sep)
print("metadata:", meta.shape, "| kolom:", list(meta.columns))
meta["image_id"] = meta["image_id"].astype(str)
meta["lesion_id"] = meta["lesion_id"].astype(str)

# Peta image_id -> path file
IMG_INDEX = {}
for d in IMG_DIRS:
    for dirpath, _, filenames in os.walk(d):
        for f in filenames:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                IMG_INDEX[os.path.splitext(f)[0]] = os.path.join(dirpath, f)
print("file citra ditemukan:", len(IMG_INDEX))

n_meta = len(meta)
n_found = sum(1 for i in meta["image_id"] if i in IMG_INDEX)
print(f"citra metadata yang punya file: {n_found}/{n_meta}")
assert n_found >= 10000, "Terlalu banyak citra hilang — cek DATASET_DIR"

# --- 2.2 Verifikasi split level lesion_id ------------------------------------
# Setiap citra diberi subset berdasarkan lesion_id-nya.
les2sub = {}
for sub, ids in SPLIT_IDS.items():
    for lid in ids:
        assert lid not in les2sub, f"lesion_id {lid} muncul di >1 subset!"
        les2sub[lid] = sub
print("lesion_id terpetakan:", len(les2sub))

meta["subset"] = meta["lesion_id"].map(les2sub)
belum = int(meta["subset"].isna().sum())
print("citra tanpa subset:", belum)
assert belum == 0, "Ada lesion_id di metadata yang tidak ada di file split"

# --- 2.3 CLAHE + resize + normalisasi ---------------------------------------
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def praproses(path):
    """resize -> CLAHE. Keluaran tetap rentang [0,255].

    PENTING: pembagian 255 TIDAK dilakukan di sini. EfficientNetB4 dari
    tf.keras.applications sudah memuat pipeline praproses internal
    (rescaling 1/255 + normalisasi ImageNet). Kalau cache sudah dibagi 255,
    model akan membagi DUA KALI dan skala efektif input jatuh ~32x,
    sehingga bobot pra-latih ImageNet tidak lagi cocok.

    Tahap 'normalisasi' pada proposal tetap ada, tetapi dijalankan DI DALAM
    model (layer rescaling), bukan pada cache. Ini dicatat di Bab III.
    """
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return img.astype(np.float32)   # tetap 0..255

# --- 2.4 Bangun & simpan per subset -----------------------------------------
# hash mencakup rentang skala supaya cache lama (yang sudah dibagi 255)
# tidak terpakai lagi secara tidak sengaja
HASH = hashlib.md5(("v2_rentang0255|%d|%s" % (IMG_SIZE, META_CSV)).encode()).hexdigest()[:8]
print("cache tag:", HASH)

for sub in ("train", "val", "test"):
    Xp = os.path.join(DIR_CACHE, f"X_{sub}_{HASH}.npy")
    yp = os.path.join(DIR_CACHE, f"y_{sub}_{HASH}.npy")
    if os.path.exists(Xp) and os.path.exists(yp):
        print(f"  {sub:6s} sudah ada di cache — dilewati")
        continue

    rows = meta[meta["subset"] == sub]
    n = len(rows)
    print(f"  {sub:6s} memproses {n} citra ...")

    # Tulis LANGSUNG ke disk (memmap), bukan ke list di RAM.
    # List 8.018 citra 224x224x3 float32 = ~4,8 GB, dan np.stack() menduplikasinya
    # jadi ~9,7 GB sesaat -> kernel Colab gratis (~12,7 GB) restart.
    # Dengan memmap, pemakaian RAM tetap beberapa ratus MB.
    Xtmp = Xp + ".tmp.npy"
    Xmm = np.lib.format.open_memmap(
        Xtmp, mode="w+", dtype=np.float32, shape=(n, IMG_SIZE, IMG_SIZE, 3))
    y = np.zeros(n, dtype=np.int64)

    i, gagal = 0, 0
    t0 = time.time()
    for k, r in enumerate(rows.itertuples(index=False)):
        p = IMG_INDEX.get(r.image_id)
        arr = praproses(p) if p else None
        if arr is None:
            gagal += 1
            continue
        Xmm[i] = arr
        y[i] = CLASSES.index(r.dx)
        i += 1
        if (k + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"      {k+1}/{n}  ({el:.0f}s, {el/(k+1)*1000:.0f} ms/citra)")
    Xmm.flush()
    del Xmm

    if gagal:
        print(f"      !! {gagal} citra gagal dibaca — cache dipotong ke {i} citra")
        Xf = np.load(Xtmp, mmap_mode="r")[:i]
        np.save(Xp, Xf)
        del Xf
        os.remove(Xtmp)
        y = y[:i]   # WAJIB: kalau tidak, panjang y != X dan SEL 3 rusak
    else:
        os.replace(Xtmp, Xp)   # atomik: .npy hanya ada kalau sudah utuh

    np.save(yp, y)
    print(f"      tersimpan: X{(i, IMG_SIZE, IMG_SIZE, 3)} y{y.shape} | gagal={gagal} "
          f"| {time.time()-t0:.0f}s")

# --- 2.5 Verifikasi hasil cache ----------------------------------------------
print("\n" + "=" * 70)
print("VERIFIKASI CACHE — cocokkan dengan Tabel 3.2 proposal")
print("=" * 70)
target = {"train": 8018, "val": 983, "test": 1014}
ok = True
for sub in ("train", "val", "test"):
    X = np.load(os.path.join(DIR_CACHE, f"X_{sub}_{HASH}.npy"), mmap_mode="r")
    y = np.load(os.path.join(DIR_CACHE, f"y_{sub}_{HASH}.npy"))
    tanda = "OK " if X.shape[0] == target[sub] else "!! "
    if X.shape[0] != target[sub]:
        ok = False
    rentang_ok = (X.min() >= 0.0) and (X.max() <= 255.0) and (X.max() > 1.5)
    print(f"  {tanda}{sub:6s} {X.shape[0]:5d} citra "
          f"(proposal: {target[sub]}) | rentang {X.min():.1f}-{X.max():.1f} "
          f"| skala {'OK (0-255)' if rentang_ok else '!! SALAH (harus 0-255)'}")
    if not rentang_ok:
        print("        !! cache tidak pada rentang 0-255 — hapus folder cache "
              "dan jalankan SEL 2 ulang")
    print(f"        distribusi kelas: {np.bincount(y, minlength=7).tolist()}")

print()
if ok:
    print("CACHE SIAP. Angka cocok dengan proposal Tabel 3.2.")
    print("Lanjut ke SEL 3 (smoke test).")
else:
    print("!! Angka TIDAK cocok dengan proposal. Jangan lanjut — periksa dulu.")
    print("   Kemungkinan: file split berbeda, atau ada citra gagal dibaca.")
