#!/usr/bin/env python3
"""Membuat animasi GIF hasil eksperimen dari 45 berkas hasil.json.

Tanpa data palsu: setiap angka diambil dari y_true/y_pred yang tersimpan,
jadi GIF ini ikut salah kalau datanya salah.

Jalankan:  python3 skrip/buat_animasi.py
Keluaran:  figur/animasi_hasil.gif  (+ figur/animasi_hasil.png sebagai bingkai akhir)
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics
from PIL import Image, ImageDraw, ImageFont

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1000, 560
BG = (13, 17, 23)
FG = (230, 237, 243)
DIM = (125, 133, 144)
GRID = (48, 54, 61)
AKSEN = (88, 166, 255)      # S5 (usulan)
BASELINE = (240, 180, 41)   # S1 (baseline, tertinggi)
LAIN = (72, 96, 128)
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

F_BAR = 14          # frame pertumbuhan batang
F_DOT = 8           # frame kemunculan titik run
F_TAHAN = 6         # frame diam di akhir
FRAMES = F_BAR + F_DOT + F_TAHAN
Y0, Y1 = 0.55, 0.72  # rentang sumbu y


def muat():
    data = {}
    for p in sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json"))):
        d = json.load(open(p))
        data.setdefault(d["skenario"], []).append(d["test_macro_f1"])
    return data


def ease_out(t):
    return 1 - (1 - t) ** 3


def bingkai(data, skenario, f):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im, "RGBA")

    f_judul = ImageFont.truetype(FONT_B, 26)
    f_sub = ImageFont.truetype(FONT_R, 16)
    f_ang = ImageFont.truetype(FONT_B, 21)
    f_kec = ImageFont.truetype(FONT_R, 16)
    f_sum = ImageFont.truetype(FONT_M, 14)

    dr.text((44, 34), "Macro F1 pada data uji", font=f_judul, fill=FG)
    dr.text((44, 70), "45 run · 5 skenario × 9 seed · batang = rerata, titik = tiap run",
            font=f_sub, fill=DIM)

    kiri, kanan, atas, bawah = 90, W - 60, 130, H - 96
    tinggi = bawah - atas

    # --- sumbu + kisi ---
    for v in (0.55, 0.58, 0.61, 0.64, 0.67, 0.70):
        y = bawah - (v - Y0) / (Y1 - Y0) * tinggi
        dr.line([kiri - 10, y, kanan, y], fill=GRID)
        dr.text((kiri - 62, y - 9), f"{v:.2f}", font=f_kec, fill=DIM)

    # --- progress animasi ---
    t_bar = min(1.0, f / F_BAR) if F_BAR else 1.0
    t_dot = max(0.0, min(1.0, (f - F_BAR) / F_DOT)) if F_DOT else 1.0
    g = ease_out(t_bar)

    lebar_slot = (kanan - kiri) / len(skenario)
    lebar_bar = lebar_slot * 0.46

    for i, s in enumerate(skenario):
        v = data[s]
        rerata = statistics.mean(v)
        sd = statistics.stdev(v)
        warna = BASELINE if s == "S1" else (AKSEN if s == "S5" else LAIN)

        cx = kiri + lebar_slot * (i + 0.5)
        x0, x1 = cx - lebar_bar / 2, cx + lebar_bar / 2

        nilai = Y0 + (rerata - Y0) * g
        y = bawah - (nilai - Y0) / (Y1 - Y0) * tinggi
        dr.rounded_rectangle([x0, y, x1, bawah], radius=6, fill=warna)

        # garis error (SD) muncul setelah batang selesai
        if t_bar >= 1.0:
            sd_a = int(255 * min(1.0, (f - F_BAR - 2) / 4)) if f >= F_BAR + 2 else 0
            if sd_a > 0:
                ya = bawah - (min(Y1, rerata + sd) - Y0) / (Y1 - Y0) * tinggi
                yb = bawah - (max(Y0, rerata - sd) - Y0) / (Y1 - Y0) * tinggi
                dr.line([cx, ya, cx, yb], fill=(230, 237, 243, sd_a), width=2)
                dr.line([cx - 9, ya, cx + 9, ya], fill=(230, 237, 243, sd_a), width=2)
                dr.line([cx - 9, yb, cx + 9, yb], fill=(230, 237, 243, sd_a), width=2)

        # titik tiap run
        if t_dot > 0:
            muncul = int(round(t_dot * len(v)))
            for j, nilai_run in enumerate(sorted(v)[:muncul]):
                yj = bawah - (nilai_run - Y0) / (Y1 - Y0) * tinggi
                geser = (j - (len(v) - 1) / 2) * (lebar_bar * 0.11)
                r = 3.2
                dr.ellipse([cx + geser - r, yj - r, cx + geser + r, yj + r],
                           fill=(230, 237, 243, 200), outline=BG)

        # label skenario + angka
        dr.text((cx - 16, bawah + 14), s, font=f_ang, fill=FG)
        if t_bar >= 1.0:
            teks = f"{rerata:.4f}".replace(".", ",")
            dr.text((cx - 34, y - 30), teks, font=f_kec, fill=FG)
            dr.text((cx - 30, bawah + 40), f"± {sd:.4f}".replace(".", ","), font=f_kec, fill=DIM)

    # --- keterangan ---
    dr.line([kiri, bawah + 2, kanan, bawah + 2], fill=GRID)
    bob = int(2 * math.sin(f / FRAMES * 2 * math.pi))   # napas halus agar tak ada frame identik
    dr.text((44, H - 26 + bob), "S1 = baseline · S5 = usulan · angka dari 45 berkas hasil.json",
            font=f_sum, fill=DIM)
    dr.text((W - 300, H - 26 + bob), "Sumber: hasil/results/", font=f_sum, fill=DIM)
    return im


def main():
    data = muat()
    if len(data) != 5:
        raise SystemExit(f"harus ada 5 skenario, ditemukan: {sorted(data)}")
    skenario = sorted(data)
    total = sum(len(v) for v in data.values())
    if total != 45:
        raise SystemExit(f"harus ada 45 run, ditemukan: {total}")

    frames = [bingkai(data, skenario, f) for f in range(FRAMES)]
    keluar = os.path.join(AKAR, "figur")
    os.makedirs(keluar, exist_ok=True)
    gif = os.path.join(keluar, "animasi_hasil.gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100,
                   loop=0, optimize=True, colors=64)
    frames[-1].save(os.path.join(keluar, "animasi_hasil.png"), optimize=True)
    for s in skenario:
        v = data[s]
        print(f"{s}: n={len(v)} rerata {statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}")
    print(f"{os.path.relpath(gif, AKAR)}  {os.path.getsize(gif)/1024:.0f} KB  ({FRAMES} frame)")


if __name__ == "__main__":
    main()
