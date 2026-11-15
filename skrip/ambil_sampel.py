#!/usr/bin/env python3
"""Ambil sampel citra dari HAM10000 untuk galeri demo di repositori ini.

Pemilihan bersifat deterministik: untuk setiap kelas diambil 4 citra pertama
(urut image_id) yang lesinya berada di TESTING set, sehingga citra contoh yang
disertakan adalah citra yang tidak pernah dipakai melatih model.

Sekaligus menulis sampel/MANIFEST.csv (asal-usul tiap citra) dan
sampel/SHA256SUMS (sidik jari berkas, untuk membuktikan tidak ada yang diganti).

Contoh pakai:
    python3 skrip/ambil_sampel.py \
        --dataset "/path/ke/HAM10000" \
        --split split \
        --out sampel --per-kelas 4

Struktur dataset yang diharapkan: folder berisi HAM10000_metadata.csv dan
folder citra (nama file <image_id>.jpg), boleh bersarang di subfolder kelas.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys

KELAS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def indeks_citra(akar):
    """image_id -> path file, tanpa menebak nama folder."""
    idx = {}
    for dirpath, _, files in os.walk(akar):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                idx.setdefault(os.path.splitext(f)[0], os.path.join(dirpath, f))
    return idx


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blok in iter(lambda: fh.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="akar folder dataset HAM10000")
    ap.add_argument("--split", default="split", help="folder berisi test.txt (level lesion_id)")
    ap.add_argument("--out", default="sampel")
    ap.add_argument("--per-kelas", type=int, default=4)
    a = ap.parse_args()

    meta_path = None
    for dirpath, _, files in os.walk(a.dataset):
        for f in files:
            if f.lower() == "ham10000_metadata.csv":
                meta_path = os.path.join(dirpath, f)
                break
        if meta_path:
            break
    if not meta_path:
        sys.exit("HAM10000_metadata.csv tidak ditemukan di " + a.dataset)

    test_txt = os.path.join(a.split, "test.txt")
    if not os.path.exists(test_txt):
        sys.exit("berkas " + test_txt + " tidak ditemukan")
    test_ids = {x.strip() for x in open(test_txt) if x.strip()}

    idx = indeks_citra(a.dataset)
    baris_meta = list(csv.DictReader(open(meta_path, encoding="utf-8")))

    terpilih = []
    for kelas in KELAS:
        kandidat = sorted(
            (r for r in baris_meta
             if r["dx"] == kelas and r["lesion_id"] in test_ids and r["image_id"] in idx),
            key=lambda r: r["image_id"])
        if len(kandidat) < a.per_kelas:
            sys.exit(f"kelas {kelas}: hanya {len(kandidat)} kandidat di testing set")
        terpilih += kandidat[:a.per_kelas]

    shutil.rmtree(a.out, ignore_errors=True)
    catatan = []
    for i, r in enumerate(terpilih, start=1):
        kelas = r["dx"]
        tujuan_dir = os.path.join(a.out, kelas)
        os.makedirs(tujuan_dir, exist_ok=True)
        nama = f"{kelas}_{(i - 1) % a.per_kelas + 1}_{r['image_id']}.jpg"
        tujuan = os.path.join(tujuan_dir, nama)
        shutil.copy2(idx[r["image_id"]], tujuan)
        catatan.append({
            "berkas": os.path.relpath(tujuan, a.out).replace(os.sep, "/"),
            "kelas": kelas,
            "image_id": r["image_id"],
            "lesion_id": r["lesion_id"],
            "dx_type": r["dx_type"],
            "age": r.get("age", ""),
            "sex": r.get("sex", ""),
            "localisasi": r.get("localization", ""),
            "subset": "test",
            "sha256": sha256(tujuan),
        })

    with open(os.path.join(a.out, "MANIFEST.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(catatan[0]))
        w.writeheader()
        w.writerows(catatan)

    with open(os.path.join(a.out, "SHA256SUMS"), "w") as fh:
        for c in catatan:
            fh.write(f"{c['sha256']}  {c['berkas']}\n")

    print(f"{len(catatan)} citra disalin ke {a.out}/ ({a.per_kelas} per kelas)")
    for kelas in KELAS:
        n = sum(1 for c in catatan if c["kelas"] == kelas)
        print(f"  {kelas:6s} {n} citra (semua dari testing set)")


if __name__ == "__main__":
    main()
