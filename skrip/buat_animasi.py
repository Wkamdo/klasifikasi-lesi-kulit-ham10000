#!/usr/bin/env python3
"""Membuat animasi hasil eksperimen: GIF (inline di README) + MP4 (versi halus, 12 s).

Semua angka diambil dari hasil/results/**/hasil.json — tidak ada nilai yang
ditulis tangan. Skrip juga menulis figur/animasi_angka.json: daftar angka yang
benar-benar digambar, supaya bisa dibandingkan ulang oleh
skrip/verifikasi_angka_figur.py (jalur hitung yang terpisah).

Jalankan:  python3 skrip/buat_animasi.py
Keluaran:  figur/animasi_hasil.gif · figur/animasi_hasil.mp4 · figur/animasi_angka.json
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import subprocess
from PIL import Image, ImageDraw, ImageFont

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(AKAR, "figur")

W, H = 1280, 720
FPS = 30
BG = (13, 17, 23)
FG = (230, 237, 243)
DIM = (125, 133, 144)
GRID = (48, 54, 61)
AKSEN = (88, 166, 255)      # S5 (usulan)
BASELINE = (240, 180, 41)   # S1 (baseline, tertinggi)
LAIN = (72, 96, 128)
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
Y0, Y1 = 0.55, 0.72

# geometri plot — dipakai juga oleh skrip/verifikasi_angka_figur.py dan uji piksel,
# supaya posisi titik tidak pernah dihitung dengan rumus yang berbeda.
KIRI, KANAN_PLOT = 110, 860      # kanan ditarik masuk: panel peringkat dapat margin sendiri
ATAS, BAWAH = 150, 720 - 150
PANEL_X = 890                    # panel peringkat di margin kanan, tidak menutup data
PANEL_Y = 34

# 360 frame @30 fps = 12 detik
F_AWAL = 20        # judul muncul
F_BAR = 100        # batang tumbuh        (0,67 -> 4,00 s)
F_DOT = 75         # titik tiap run       (4,00 -> 6,50 s)
F_SD = 20          # garis simpangan baku (6,50 -> 7,17 s)
F_LAB = 45         # label angka          (7,17 -> 8,67 s)
F_TABEL = 55       # panel peringkat      (8,67 -> 10,50 s)
F_AKHIR = 45       # kartu penutup        (10,50 -> 12,00 s)
FRAMES = F_AWAL + F_BAR + F_DOT + F_SD + F_LAB + F_TABEL + F_AKHIR


def muat():
    data, sumber = {}, []
    for p in sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json"))):
        d = json.load(open(p))
        data.setdefault(d["skenario"], []).append(d["test_macro_f1"])
        sumber.append(os.path.relpath(p, AKAR))
    return data, sumber


def total_komputasi():
    jam = 0.0
    epoch = 0
    for p in glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json")):
        d = json.load(open(p))
        jam += d.get("durasi_detik", 0.0) / 3600
        epoch += d.get("epoch_dijalankan", 0)
    return jam, epoch


def ease_out(t):
    return 1 - (1 - t) ** 3


def potong(t, mulai, durasi):
    """0 -> 1 halus selama `durasi` frame, dimulai pada frame `mulai`."""
    return max(0.0, min(1.0, (t - mulai) / durasi))


def bingkai(data, urut, t, jam, epoch):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im, "RGBA")
    f_judul = ImageFont.truetype(FONT_B, 34)
    f_sub = ImageFont.truetype(FONT_R, 19)
    f_ang = ImageFont.truetype(FONT_B, 26)
    f_kec = ImageFont.truetype(FONT_R, 20)
    f_sum = ImageFont.truetype(FONT_M, 17)

    a_judul = int(255 * potong(t, 0, F_AWAL))
    dr.text((56, 40), "Macro F1 pada data uji", font=f_judul, fill=FG + (a_judul,))
    dr.text((56, 84), "45 run · 5 skenario × 9 seed · batang = rerata, titik = tiap run",
            font=f_sub, fill=DIM + (a_judul,))

    kiri, kanan, atas, bawah = KIRI, KANAN_PLOT, ATAS, BAWAH
    tinggi = bawah - atas
    for v in (0.55, 0.58, 0.61, 0.64, 0.67, 0.70):
        y = bawah - (v - Y0) / (Y1 - Y0) * tinggi
        dr.line([kiri - 12, y, kanan, y], fill=GRID)
        dr.text((kiri - 72, y - 11), f"{v:.2f}", font=f_kec, fill=DIM)

    g = ease_out(potong(t, F_AWAL, F_BAR))
    t_dot = potong(t, F_AWAL + F_BAR, F_DOT)
    t_sd = potong(t, F_AWAL + F_BAR + F_DOT, F_SD)
    t_lab = potong(t, F_AWAL + F_BAR + F_DOT + F_SD, F_LAB)
    t_tab = potong(t, F_AWAL + F_BAR + F_DOT + F_SD + F_LAB, F_TABEL)
    t_akh = potong(t, F_AWAL + F_BAR + F_DOT + F_SD + F_LAB + F_TABEL, F_AKHIR)

    lebar_slot = (kanan - kiri) / len(urut)
    lebar_bar = lebar_slot * 0.44

    for i, s in enumerate(urut):
        v = data[s]
        rerata, sd = statistics.mean(v), statistics.stdev(v)
        warna = BASELINE if s == "S1" else (AKSEN if s == "S5" else LAIN)
        cx = kiri + lebar_slot * (i + 0.5)
        x0, x1 = cx - lebar_bar / 2, cx + lebar_bar / 2

        nilai = Y0 + (rerata - Y0) * g
        y = bawah - (nilai - Y0) / (Y1 - Y0) * tinggi
        dr.rounded_rectangle([x0, y, x1, bawah], radius=7, fill=warna)

        if t_sd > 0:
            al = int(255 * t_sd)
            ya = bawah - (min(Y1, rerata + sd) - Y0) / (Y1 - Y0) * tinggi
            yb = bawah - (max(Y0, rerata - sd) - Y0) / (Y1 - Y0) * tinggi
            dr.line([cx, ya, cx, yb], fill=(230, 237, 243, al), width=3)
            dr.line([cx - 14, ya, cx + 14, ya], fill=(230, 237, 243, al), width=3)
            dr.line([cx - 14, yb, cx + 14, yb], fill=(230, 237, 243, al), width=3)

        if t_dot > 0:
            urut_run = sorted(v)
            muncul = t_dot * len(urut_run)
            for j, nilai_run in enumerate(urut_run):
                porsi = max(0.0, min(1.0, muncul - j))
                if porsi <= 0:
                    continue
                yj = bawah - (nilai_run - Y0) / (Y1 - Y0) * tinggi
                geser = (j - (len(urut_run) - 1) / 2) * (lebar_bar * 0.12)
                r = 4.6 * porsi
                dr.ellipse([cx + geser - r, yj - r, cx + geser + r, yj + r],
                           fill=(230, 237, 243, int(220 * porsi)), outline=BG)

        dr.text((cx - 21, bawah + 16), s, font=f_ang, fill=FG)
        if t_lab > 0:
            al = int(255 * t_lab)
            dr.text((cx - 46, y - 40), f"{rerata:.4f}".replace(".", ","), font=f_kec, fill=FG + (al,))
            dr.text((cx - 40, bawah + 56), f"± {sd:.4f}".replace(".", ","), font=f_kec, fill=DIM + (al,))

    dr.line([kiri, bawah + 2, kanan, bawah + 2], fill=GRID)

    # --- panel peringkat (kanan atas) ---
    if t_tab > 0:
        al = int(255 * t_tab)
        px = PANEL_X
        pb = PANEL_Y + 48 + 27 * len(urut)
        dr.rounded_rectangle([px, PANEL_Y, W - 60, pb], radius=10,
                             fill=(22, 27, 34, int(235 * t_tab)), outline=GRID + (al,))
        dr.text((px + 18, PANEL_Y + 14), "Peringkat macro F1", font=f_sum, fill=FG + (al,))
        for k, s in enumerate(sorted(urut, key=lambda x: -statistics.mean(data[x]))):
            m = statistics.mean(data[s])
            dr.text((px + 18, PANEL_Y + 48 + k * 27), f"{k + 1}. {s}", font=f_sum, fill=FG + (al,))
            dr.text((px + 250, PANEL_Y + 48 + k * 27), f"{m:.4f}".replace(".", ","), font=f_sum, fill=DIM + (al,))

    # --- kartu penutup ---
    if t_akh > 0:
        al = int(255 * t_akh)
        dr.rectangle([0, H - 92, W, H], fill=(9, 12, 16, int(235 * t_akh)))
        dr.text((56, H - 60), f"45 run · {jam:.1f} jam GPU · {epoch} epoch · "
                              "semua angka dihitung dari hasil/results/",
                font=f_sum, fill=FG + (al,))
    return im


def tulis_gif(frames, tujuan):
    pilih = frames[::2]                     # 15 fps, cukup mulus untuk loop README
    pilih[0].save(tujuan, save_all=True, append_images=pilih[1:], duration=67,
                  loop=0, optimize=True, colors=64)
    return len(pilih)


def tulis_mp4(frames, tujuan):
    tmp = os.path.join(FIG, "_tmp_video")
    os.makedirs(tmp, exist_ok=True)
    for i, fr in enumerate(frames):
        fr.save(os.path.join(tmp, f"f{i:04d}.png"))
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-framerate", str(FPS),
        "-i", os.path.join(tmp, "f%04d.png"),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", tujuan,
    ], check=True)
    for f in glob.glob(os.path.join(tmp, "*.png")):
        os.remove(f)
    os.rmdir(tmp)


def main():
    data, sumber = muat()
    if sorted(data) != ["S1", "S2", "S3", "S4", "S5"]:
        raise SystemExit(f"harus ada 5 skenario, ditemukan: {sorted(data)}")
    total = sum(len(v) for v in data.values())
    if total != 45:
        raise SystemExit(f"harus ada 45 run, ditemukan: {total}")
    jam, epoch = total_komputasi()

    urut = sorted(data)
    frames = [bingkai(data, urut, t, jam, epoch) for t in range(FRAMES)]
    os.makedirs(FIG, exist_ok=True)

    gif = os.path.join(FIG, "animasi_hasil.gif")
    mp4 = os.path.join(FIG, "animasi_hasil.mp4")
    n_gif = tulis_gif(frames, gif)
    tulis_mp4(frames, mp4)

    catatan = {
        "peringkat": [s for s in sorted(urut, key=lambda x: -statistics.mean(data[x]))],
        "skenario": {
            s: {
                "n": len(data[s]),
                "rerata": statistics.mean(data[s]),
                "sd": statistics.stdev(data[s]),
                "rerata_tampil": f"{statistics.mean(data[s]):.4f}".replace(".", ","),
                "sd_tampil": f"± {statistics.stdev(data[s]):.4f}".replace(".", ","),
                "nilai_per_run": sorted(data[s]),
            } for s in urut
        },
        "total_jam": round(jam, 1),
        "total_epoch": epoch,
        "berkas_hasil": len(sumber),
        "frames": FRAMES,
        "fps": FPS,
        "durasi_detik": round(FRAMES / FPS, 2),
        "gif_frames": n_gif,
    }
    with open(os.path.join(FIG, "animasi_angka.json"), "w") as fh:
        json.dump(catatan, fh, indent=1)

    for s in urut:
        print(f"{s}: n={len(data[s])} rerata {statistics.mean(data[s]):.4f} ± {statistics.stdev(data[s]):.4f}")
    print(f"{os.path.relpath(gif, AKAR)}  {os.path.getsize(gif)/1024:.0f} KB ({n_gif} frame)")
    print(f"{os.path.relpath(mp4, AKAR)}  {os.path.getsize(mp4)/1024:.0f} KB "
          f"({FRAMES} frame, {FRAMES/FPS:.1f} s)")
    print(f"total {jam:.1f} jam · {epoch} epoch · {len(sumber)} berkas hasil.json")


if __name__ == "__main__":
    main()
