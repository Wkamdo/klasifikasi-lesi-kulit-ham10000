#!/usr/bin/env python3
"""Uji piksel: apakah titik-titik di animasi benar-benar duduk di nilai run-nya?

Menjawab pertanyaan yang paling sering muncul: "titiknya tidak melenceng kan?".
Skrip ini mengambil bingkai terakhir dari figur/animasi_hasil.mp4 (lewat ffmpeg),
menghitung sendiri posisi setiap titik dari nilai macro F1 tiap run memakai
geometri yang diimpor dari skrip/buat_animasi.py (jadi rumusnya tidak mungkin
berbeda), lalu memeriksa piksel:

  1. setiap nilai run (45 titik) harus punya piksel titik di posisinya;
  2. tidak boleh ada piksel titik di ketinggian lain di dalam kolom batang
     (di luar pita label, garis simpangan baku, dan sekitar titik yang sah).

Ambang terang 200: titik digambar hampir putih (~236), sedangkan isi batang paling
terang ~152 dan sudut batang yang ter-antialias ~171 — jadi 200 memisahkan titik
dari batang dengan aman.

Jalankan:  python3 skrip/verifikasi_piksel_figur.py   (exit 1 kalau ada selisih)
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile

from PIL import Image

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MP4 = os.path.join(AKAR, "figur", "animasi_hasil.mp4")
AMBANG = 200


def geometri():
    spec = importlib.util.spec_from_file_location("ba", os.path.join(AKAR, "skrip", "buat_animasi.py"))
    ba = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ba)
    return ba


def main():
    mp4 = sys.argv[1] if len(sys.argv) > 1 else MP4
    if not os.path.exists(mp4):
        print("TIDAK ADA", mp4, "— jalankan skrip/buat_animasi.py dulu")
        return 1
    ba = geometri()

    data = {}
    for p in sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json"))):
        d = json.load(open(p))
        data.setdefault(d["skenario"], []).append(d["test_macro_f1"])
    if sum(len(v) for v in data.values()) != 45:
        print("jumlah run bukan 45 — uji dibatalkan")
        return 1
    urut = sorted(data)

    with tempfile.TemporaryDirectory(prefix="hermes-piksel-") as td:
        bingkai = os.path.join(td, "last.png")
        subprocess.run(["ffmpeg", "-v", "error", "-sseof", "-0.05", "-i", mp4,
                        "-vframes", "1", "-y", bingkai], check=True)
        im = Image.open(bingkai).convert("RGB")
    px = im.load()

    tinggi = ba.BAWAH - ba.ATAS
    lebar_slot = (ba.KANAN_PLOT - ba.KIRI) / len(urut)
    lebar_bar = lebar_slot * 0.44

    def Y(nilai):
        return ba.BAWAH - (nilai - ba.Y0) / (ba.Y1 - ba.Y0) * tinggi

    def terang(x, y):
        return sum(px[int(x), int(y)]) / 3

    def ada(x, y, r=3):
        return any(terang(x + dx, y + dy) > AMBANG
                   for dx in range(-r, r + 1) for dy in range(-r, r + 1))

    kena = total = 0
    hilang = []
    posisi = {}
    for i, s in enumerate(urut):
        v = sorted(data[s])
        cx = ba.KIRI + lebar_slot * (i + 0.5)
        posisi[s] = (cx, [])
        for j, nilai in enumerate(v):
            x = cx + (j - (len(v) - 1) / 2) * (lebar_bar * 0.12)
            total += 1
            if ada(x, Y(nilai)):
                kena += 1
            else:
                hilang.append(f"{s} {nilai:.4f} di ({x:.0f},{Y(nilai):.0f})")
            posisi[s][1].append((x, Y(nilai)))

    palsu = []
    for i, s in enumerate(urut):
        cx, titik = posisi[s]
        v = data[s]
        rerata, sd = statistics.mean(v), statistics.stdev(v)
        ya, yb = Y(rerata + sd), Y(rerata - sd)
        ytop = Y(rerata)
        for y in range(ba.ATAS + 6, ba.BAWAH - 6, 2):
            if ytop - 46 <= y <= ytop - 18:                       # pita label nilai
                continue
            for x in range(int(cx - lebar_bar / 2) + 4, int(cx + lebar_bar / 2) - 3, 3):
                if abs(x - cx) <= 3 and ya - 3 <= y <= yb + 3:     # garis simpangan baku
                    continue
                if abs(x - cx) <= 16 and (abs(y - ya) <= 5 or abs(y - yb) <= 5):  # tutupnya
                    continue
                if any(abs(y - ty) <= 8 for _, ty in titik):       # sekitar titik yang sah
                    continue
                if ada(x, y, r=1):
                    palsu.append((s, x, y, ba.Y0 + (ba.BAWAH - y) / tinggi * (ba.Y1 - ba.Y0)))
                    break

    print(f"titik pada posisi nilainya : {kena}/{total}")
    for h in hilang:
        print("  HILANG", h)
    print(f"titik di ketinggian tanpa data: {len(palsu)} (harus 0)")
    for s, x, y, nilai in palsu[:8]:
        print(f"  PALSU {s} x={x} y={y} (nilai {nilai:.4f})")

    if kena == total and not palsu:
        print("KESIMPULAN: setiap titik duduk tepat di nilai run-nya; tidak ada titik melayang.")
        return 0
    print("KESIMPULAN: ADA KETIDAKSESUAIAN — jangan pakai gambar ini sebelum diperbaiki.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
