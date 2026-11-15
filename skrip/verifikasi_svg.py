#!/usr/bin/env python3
"""Verifikasi figur SVG: angka, posisi titik, dan aturan geraknya.

Tiga hal yang diperiksa:
  1. ANGKA   — setiap label & nilai di panel sama dengan hitungan ulang dari
               y_true/y_pred (implementasi sendiri, bukan metrik tersimpan).
  2. GEOMETRI— posisi titik (cy) persis nilai tiap run, dan tinggi tiap batang
               persis reratanya menurut geometri skrip gambar.
  3. GERAK   — durasi sesuai klaim, ada masa diam minimal 1,5 s sebelum pudar,
               tiap keyframes kembali ke keadaan awal (loop rapat), dan tidak ada
               gerakan idle (bob/pulse/float).

Jalankan:  python3 skrip/verifikasi_svg.py      (exit 1 kalau ada selisih)
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SVG_PATH = os.path.join(AKAR, "figur", "animasi_hasil.svg")


def modul():
    spec = importlib.util.spec_from_file_location("sv", os.path.join(AKAR, "skrip", "buat_figur_svg.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def macro_f1(y_true, y_pred, n_kelas=7):
    f1 = []
    for c in range(n_kelas):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f1) / len(f1)


def main():
    if not os.path.exists(SVG_PATH):
        print("TIDAK ADA", SVG_PATH)
        return 1
    svg = open(SVG_PATH, encoding="utf-8").read()
    akar = ET.fromstring(svg)               # gagal kalau XML tidak valid
    sv = modul()

    data = {}
    for p in sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json"))):
        d = json.load(open(p))
        data.setdefault(d["skenario"], []).append(macro_f1(d["y_true_test"], d["y_pred_test"]))
    urut = sorted(data)
    if urut != ["S1", "S2", "S3", "S4", "S5"] or sum(len(v) for v in data.values()) != 45:
        print("data tidak lengkap")
        return 1

    masalah = []
    def cek(nama, syarat, info=""):
        if not syarat:
            masalah.append(f"{nama} {info}".strip())

    tinggi = sv.BAWAH - sv.ATAS
    slot = (sv.KANAN - sv.KIRI) / len(urut)
    y_harap = lambda nilai: sv.BAWAH - (nilai - sv.Y0) / (sv.Y1 - sv.Y0) * tinggi
    nilai_dari_y = lambda py: sv.Y0 + (sv.BAWAH - py) / tinggi * (sv.Y1 - sv.Y0)

    # --- 1. angka: label + panel ---
    teks = [t.text or "" for t in akar.iter("{http://www.w3.org/2000/svg}text")]
    gabung = " ".join(teks)
    for s in urut:
        v = data[s]
        m, sd = statistics.mean(v), statistics.stdev(v)
        cek(f"angka {s}", f"{m:.4f}".replace(".", ",") in gabung and f"± {sd:.4f}".replace(".", ",") in gabung)
    baris_harap = [f"{k+1}. {s}" for k, s in enumerate(sorted(urut, key=lambda x: -statistics.mean(data[x])))]
    for b in baris_harap:
        cek(f"baris peringkat {b}", b in gabung)
    cek("judul baris peringkat", "peringkat macro f1" in gabung.lower())

    # --- 2. geometri: batang & titik ---
    bar = [r for r in akar.iter("{http://www.w3.org/2000/svg}rect")
           if "bar" in (r.get("class") or "").split()]
    cek("jumlah batang", len(bar) == 5, f"({len(bar)})")
    for i, s in enumerate(urut):
        if i >= len(bar):
            break
        m = statistics.mean(data[s])
        y_atas = float(bar[i].get("y"))
        h = float(bar[i].get("height"))
        cek(f"batang {s}", abs(y_atas - y_harap(m)) < 0.6 and abs(h - (sv.BAWAH - y_harap(m))) < 0.6,
            f"(y={y_atas:.1f} vs {y_harap(m):.1f})")

    titik = [c for c in akar.iter("{http://www.w3.org/2000/svg}circle")]
    cek("jumlah titik", len(titik) == 45, f"({len(titik)})")
    nilai_semua = []
    for s in urut:
        for nilai in sorted(data[s]):
            nilai_semua.append(round(y_harap(nilai), 1))
    cy_tergambar = sorted(round(float(c.get("cy")), 1) for c in titik)
    nilai_semua.sort()
    salah = [(a, b) for a, b in zip(cy_tergambar, nilai_semua) if abs(a - b) > 0.6]
    cek("posisi 45 titik", not salah, f"({len(salah)} menyimpang, mis. {salah[:2]})")

    # titik harus tetap di dalam kolom batangnya
    for i, s in enumerate(urut):
        cx = sv.KIRI + slot * (i + 0.5)
        kolom = [c for c in titik if abs(float(c.get("cx")) - cx) <= slot / 2]
        cek(f"titik kolom {s}", len(kolom) == 9, f"({len(kolom)})")

    # --- 3. gerak ---
    durasi = sorted({float(x) for x in re.findall(r"animation-duration:([0-9.]+)s", svg)})
    cek("durasi tunggal & sesuai klaim", durasi == [sv.DURASI], f"({durasi})")
    cek("durasi 15-30 detik", 15 <= sv.DURASI <= 30, f"({sv.DURASI})")

    gaya = re.search(r"<style>(.*?)</style>", svg, re.S)
    blok = [b for b in (gaya.group(1) if gaya else "").split("@keyframes") if b.strip()]
    keyframes = []
    for b in blok:
        nama = b.strip().split("{")[0].strip()
        isi = b.split("{", 1)[1] if "{" in b else ""
        keyframes.append((nama, isi))
    cek("jumlah keyframes", len(keyframes) >= 20, f"({len(keyframes)})")
    for nama, isi in keyframes:
        awal = re.search(r"0%\{(.*?)\}", isi)
        akhir = re.search(r"100%\{(.*?)\}", isi)
        cek(f"loop rapat {nama}", bool(awal and akhir and awal.group(1) == akhir.group(1)),
            f"({awal.group(1) if awal else '?'} vs {akhir.group(1) if akhir else '?'})")

    # masa diam: keyframes dibuat dengan pola [0, mulai, selesai, mulai_pudar, 100]
    akhir_kemunculan, awal_pudar = 0.0, 100.0
    for nama, isi in keyframes:
        stop = sorted(float(x) for x in re.findall(r"([0-9.]+)%\{", isi))
        if len(stop) < 4:
            continue
        akhir_kemunculan = max(akhir_kemunculan, stop[2])
        awal_pudar = min(awal_pudar, stop[3])
    diam_detik = max(0.0, (awal_pudar - akhir_kemunculan) / 100 * sv.DURASI)
    cek("masa diam >= 1,5 s sebelum pudar", diam_detik >= 1.5,
        f"({diam_detik:.1f} s; muncul selesai {akhir_kemunculan:.0f}%, pudar mulai {awal_pudar:.0f}%)")
    for kata in ("bob", "pulse", "float", "blink", "shake"):
        cek(f"tidak ada gerak idle '{kata}'", kata not in svg)
    cek("menghormati prefers-reduced-motion", "prefers-reduced-motion" in svg)

    # --- 2b. tata letak: simetri & tabrakan teks (lebar diperkirakan) ---
    cek("margin kiri = margin kanan", sv.KIRI == sv.W - sv.KANAN,
        f"(kiri {sv.KIRI}, kanan {sv.W - sv.KANAN})")
    cek("plot memakai lebar penuh", (sv.KANAN - sv.KIRI) >= sv.W - 2 * sv.KIRI)

    lebar = lambda teks, ukuran, mono=True: len(teks) * ukuran * (0.60 if mono else 0.54)
    # sel peringkat: 5 sel sama lebar, teksnya harus masuk ke selnya
    sel = (sv.KANAN - sv.KIRI) / 5
    for k, b in enumerate(baris_harap):
        nilai_teks = f"{statistics.mean(data[b.split('. ')[1]]):.4f}".replace(".", ",")
        cek(f"sel {b} muat", max(lebar(b, 18), lebar(nilai_teks, 18)) < sel - 10,
            f"(teks {max(lebar(b, 18), lebar(nilai_teks, 18)):.0f} px, sel {sel:.0f} px)")
    # judul, subjudul, catatan kaki harus muat di kanvas
    for teks_panjang, ukuran, mono in (("Macro F1 pada data uji", 36, False),
                                       ("45 run · 5 skenario × 9 seed · batang = rerata, titik = tiap run", 20, False),
                                       ("45 run · 84.0 jam GPU · 1155 epoch · angka dihitung dari hasil/results/", 16, True)):
        cek(f"teks muat di kanvas: {teks_panjang[:24]}…", lebar(teks_panjang, ukuran, mono) < sv.W - 80,
            f"({lebar(teks_panjang, ukuran, mono):.0f} px)")
    # urutan vertikal tidak boleh bertumpuk
    cek("subjudul di atas area plot", 102 + 20 < sv.ATAS, f"(subjudul 122 vs plot {sv.ATAS})")
    cek("label skenario & SD punya napas", sv.SKEN_Y > sv.BAWAH + 20 and sv.SD_Y > sv.SKEN_Y + 16,
        f"(skenario {sv.SKEN_Y}, SD {sv.SD_Y}, chart bawah {sv.BAWAH})")
    cek("label sumbu tidak sesak dengan baris peringkat", sv.SD_Y + 30 < sv.BARIS_Y - 38,
        f"(SD {sv.SD_Y} vs judul peringkat {sv.BARIS_Y - 38})")
    cek("baris peringkat di atas catatan kaki", sv.BARIS_Y + 26 + 10 < sv.FOOTER_Y,
        f"({sv.BARIS_Y + 36} vs {sv.FOOTER_Y})")
    cek("catatan kaki muat di kanvas", sv.FOOTER_Y < sv.H - 10, f"({sv.FOOTER_Y} vs {sv.H})")

    # --- laporan ---
    print(f"SVG          : {os.path.getsize(SVG_PATH)/1024:.1f} KB · {len(titik)} titik · "
          f"{len(bar)} batang · {len(keyframes)} keyframes · {sv.DURASI:.0f} s")
    print(f"masa diam    : {diam_detik:.1f} s sebelum pudar keluar")
    print("angka & posisi diperiksa terhadap hitungan ulang dari prediksi mentah")
    if masalah:
        print(f"\nGAGAL — {len(masalah)} ketidaksesuaian:")
        for m in masalah[:12]:
            print("  -", m)
        return 1
    print("\nKESIMPULAN: angka, posisi titik, dan aturan gerak SVG semuanya sesuai.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
