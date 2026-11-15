#!/usr/bin/env python3
"""Verifikasi angka yang DIGAMBAR di animasi terhadap data mentah.

Jalur hitungnya terpisah dari skrip gambar: di sini macro F1 tiap run dihitung
ulang dari y_true_test/y_pred_test (implementasi sendiri, tanpa sklearn), lalu
dibandingkan dengan figur/animasi_angka.json — daftar angka yang benar-benar
dicetak ke gambar, termasuk string yang tampil (4 desimal, koma desimal).

Juga memeriksa berkas video/gif benar-benar ada dan sesuai klaim sidecar
(durasi, fps, jumlah frame) lewat ffprobe.

Jalankan:  python3 skrip/verifikasi_angka_figur.py   (exit 1 kalau ada selisih)
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import subprocess
import sys

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def macro_f1_dari_prediksi(y_true, y_pred, n_kelas=7):
    """Hitung macro F1 langsung dari label — tidak membaca metrik tersimpan."""
    f1 = []
    for c in range(n_kelas):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1) / len(f1)


def main():
    catatan_path = os.path.join(AKAR, "figur", "animasi_angka.json")
    if not os.path.exists(catatan_path):
        print("TIDAK ADA", catatan_path, "— jalankan skrip/buat_animasi.py dulu")
        return 1
    catatan = json.load(open(catatan_path))

    # --- hitung ulang dari prediksi mentah ---
    ulang = {}
    jam = 0.0
    epoch = 0
    n_berkas = 0
    for p in sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json"))):
        d = json.load(open(p))
        s = d["skenario"]
        ulang.setdefault(s, []).append(macro_f1_dari_prediksi(d["y_true_test"], d["y_pred_test"]))
        jam += d.get("durasi_detik", 0.0) / 3600
        epoch += d.get("epoch_dijalankan", 0)
        n_berkas += 1

    masalah = []

    def banding(nama, harap, ada, tol=1e-12):
        if isinstance(harap, (list, tuple)) and isinstance(ada, (list, tuple)):
            if len(harap) != len(ada):
                ok = False
            elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in harap):
                ok = all(abs(a - b) <= tol for a, b in zip(harap, ada))
            else:
                ok = list(harap) == list(ada)
        elif isinstance(harap, float):
            ok = abs(harap - ada) <= tol
        else:
            ok = harap == ada
        if not ok:
            masalah.append(f"{nama}: gambar={ada!r} vs hitung ulang={harap!r}")
        return ok

    print(f"{'Skenario':9s} {'n':>2s} {'rerata (data mentah)':>21s} {'di gambar':>10s} "
          f"{'SD (data mentah)':>18s} {'di gambar':>10s}")
    for s in sorted(ulang):
        v = ulang[s]
        rerata, sd = statistics.mean(v), statistics.stdev(v)
        c = catatan["skenario"].get(s)
        if not c:
            masalah.append(f"skenario {s} tidak ada di sidecar")
            continue
        banding(f"{s}.n", len(v), c["n"])
        banding(f"{s}.rerata", rerata, c["rerata"])
        banding(f"{s}.sd", sd, c["sd"])
        # string yang benar-benar digambar harus sama dengan pembulatan yang benar
        banding(f"{s}.rerata_tampil", f"{rerata:.4f}".replace(".", ","), c["rerata_tampil"])
        banding(f"{s}.sd_tampil", f"± {sd:.4f}".replace(".", ","), c["sd_tampil"])
        banding(f"{s}.nilai_per_run", sorted(v), c["nilai_per_run"])
        print(f"{s:9s} {len(v):2d} {rerata:21.10f} {c['rerata_tampil']:>10s} "
              f"{sd:18.10f} {c['sd_tampil']:>10s}")

    peringkat = [s for s in sorted(ulang, key=lambda x: -statistics.mean(ulang[x]))]
    banding("peringkat", peringkat, catatan["peringkat"])
    banding("total_jam", round(jam, 1), catatan["total_jam"], tol=0)
    banding("total_epoch", epoch, catatan["total_epoch"])
    banding("berkas_hasil", n_berkas, catatan["berkas_hasil"])
    banding("jumlah run", 45, sum(len(v) for v in ulang.values()))
    print(f"\nperingkat   : {' > '.join(peringkat)}")
    print(f"total       : {jam:.1f} jam · {epoch} epoch · {n_berkas} berkas hasil.json")

    # --- berkas gambar: ada dan sesuai klaim sidecar ---
    gif = os.path.join(AKAR, "figur", "animasi_hasil.gif")
    mp4 = os.path.join(AKAR, "figur", "animasi_hasil.mp4")
    for berkas, label in ((gif, "animasi_hasil.gif"), (mp4, "animasi_hasil.mp4")):
        if os.path.exists(berkas):
            print(f"{label:20s} {os.path.getsize(berkas) / 1024:6.0f} KB  ADA")
        else:
            masalah.append(f"berkas hilang: {label}")

    if os.path.exists(mp4):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=r_frame_rate,nb_frames,width,height",
                              "-show_entries", "format=duration",
                              "-of", "json", mp4], capture_output=True, text=True, check=True)
        info = json.loads(out.stdout)
        st = info["streams"][0]
        fps = eval(st["r_frame_rate"])          # "30/1" -> 30.0
        durasi = float(info["format"]["duration"])
        banding("mp4.fps", float(catatan["fps"]), fps)
        banding("mp4.frames", catatan["frames"], int(st["nb_frames"]))
        banding("mp4.resolusi", "1280x720", f"{st['width']}x{st['height']}")
        banding("mp4.durasi", catatan["durasi_detik"], round(durasi, 2))
        print(f"mp4         : {st['width']}x{st['height']} {fps:g} fps {st['nb_frames']} frame "
              f"{durasi:.2f} s")

    if masalah:
        print(f"\nGAGAL — {len(masalah)} ketidaksesuaian:")
        for m in masalah:
            print("  -", m)
        return 1
    print("\nKESIMPULAN: semua angka di animasi == hitungan ulang dari prediksi mentah "
          "(rerata, SD, tiap nilai run, peringkat, total jam/epoch).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
