#!/usr/bin/env python3
"""Figur hasil sebagai SVG beranimasi CSS 20 detik — aman untuk GitHub README.

Kenapa SVG: GitHub menjalankan CSS @keyframes di dalam SVG (JavaScript, font
eksternal, dan aset eksternal ditolak). Hasilnya tajam di semua ukuran dan hanya
belasan kilobyte, bukan megabyte seperti GIF.

Alur gerak 20 detik (semua ease-out, tanpa pantulan, tanpa goyangan idle):
    0,0–1,0 s   judul + subjudul muncul
    1,0–3,2 s   lima batang tumbuh (berurutan)
    3,2–5,6 s   titik run muncul satu per satu (per skenario) 
    5,6–7,0 s   garis simpangan baku muncul
    7,0–9,0 s   label rerata ± SD muncul
    9,0–12,6 s  panel peringkat muncul baris demi baris
   12,6–15,0 s  sorotan: S1 (baseline) dan S5 (usulan) ditegaskan
   15,0–17,4 s  catatan kaki (jam GPU, epoch) muncul
   17,4–19,4 s  diam 2 detik (frame mendarat)
   19,4–20,0 s  pudar keluar → frame awal = frame akhir (loop rapat)

Keadaan dasar tanpa CSS = grafik yang sudah selesai, jadi tetap benar kalau
animasi tidak dijalankan. prefers-reduced-motion juga dihormati.

Semua angka dibaca dari hasil/results/**/hasil.json.

Jalankan:  python3 skrip/buat_figur_svg.py
Keluaran:  figur/animasi_hasil.svg
"""
from __future__ import annotations

import glob
import json
import os
import statistics

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KELUAR = os.path.join(AKAR, "figur", "animasi_hasil.svg")

W, H = 1200, 820
KIRI, KANAN, ATAS, BAWAH = 90, 1110, 180, 560   # margin kiri = kanan (simetris)
SKEN_Y, SD_Y = 592, 618                         # label skenario & simpangan baku
BARIS_Y, FOOTER_Y = 712, 786                    # baris peringkat di BAWAH chart
Y0, Y1 = 0.55, 0.72
DURASI = 20.0
BG = "#0d1117"
FG = "#e6edf3"
DIM = "#7d8590"
GRID = "#30363d"
BIRU = "#58a6ff"
AMBER = "#f0b429"
ABU = "#486080"
FONT = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', "
        "Arial, sans-serif")
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"


def muat():
    data, jam, epoch = {}, 0.0, 0
    for p in sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json"))):
        d = json.load(open(p))
        data.setdefault(d["skenario"], []).append(d["test_macro_f1"])
        jam += d.get("durasi_detik", 0.0) / 3600
        epoch += d.get("epoch_dijalankan", 0)
    return data, jam, epoch


def y_dari(nilai):
    """Nilai metrik -> koordinat y di dalam area plot."""
    return BAWAH - (nilai - Y0) / (Y1 - Y0) * (BAWAH - ATAS)


def kf(nama, mulai, selesai, properti, nilai_awal, nilai_akhir, keluar_mulai=97.0):
    """Keyframes: properti berubah dari nilai_awal->nilai_akhir pada jendela %,
    tetap sampai keluar_mulai, lalu kembali ke nilai_awal (loop rapat)."""
    m, s, km = round(mulai, 2), round(selesai, 2), round(keluar_mulai, 2)
    return (f"@keyframes {nama}{{0%{{{properti}:{nilai_awal}}} {m}%{{{properti}:{nilai_awal}}} "
            f"{s}%{{{properti}:{nilai_akhir}}} {km}%{{{properti}:{nilai_akhir}}} "
            f"100%{{{properti}:{nilai_awal}}}}}")


def main():
    data, jam, epoch = muat()
    urut = sorted(data)
    if urut != ["S1", "S2", "S3", "S4", "S5"] or sum(len(v) for v in data.values()) != 45:
        raise SystemExit("data tidak lengkap: butuh 5 skenario x 9 seed")

    slot = (KANAN - KIRI) / len(urut)          # 204 px
    lebar_bar = slot * 0.44                    # 90 px
    geser_titik = lebar_bar * 0.10             # +-26 px dari pusat kolom


    # --- CSS: semua jendela waktu dihitung dari timeline 20 s ---
    css = []
    css.append(kf("judulIn", 0, 5, "opacity", 0, 1, 96))
    css.append(kf("axisIn", 0, 4, "opacity", 0, 1, 96))
    for i in range(5):                                  # batang: 1,0 -> 3,2 s
        m = 5.0 + i * 0.7
        css.append(kf(f"bar{i}", m, m + 5.0, "transform", "scaleY(0)", "scaleY(1)", 97))
    for j in range(9):                                  # titik: 3,2 -> 5,6 s
        m = 16.0 + j * 1.2
        css.append(kf(f"dot{j}", m, m + 3.0, "opacity", 0, 1, 97))
    css.append(kf("sdIn", 28, 35, "opacity", 0, 1, 96))
    css.append(kf("labIn", 35, 45, "opacity", 0, 1, 96))
    for k in range(5):                                  # panel: 9,0 -> 12,6 s
        m = 45.0 + k * 1.8
        css.append(kf(f"row{k}", m, m + 3.0, "opacity", 0, 1, 96))
    css.append(kf("sorotIn", 63, 75, "opacity", 0, 1, 96))     # sorotan S1 & S5
    css.append(kf("footIn", 75, 87, "opacity", 0, 1, 96))      # catatan kaki

    aturan = [
        f".anim{{animation-duration:{DURASI}s;animation-timing-function:ease-out;"
        f"animation-iteration-count:infinite;}}",
        ".bar{transform-box:fill-box;transform-origin:50% 100%;"
        "animation-timing-function:cubic-bezier(.22,.61,.36,1);}",
        ".judulIn{animation-name:judulIn}",
        ".axisIn{animation-name:axisIn}",
        ".sdIn{animation-name:sdIn}",
        ".labIn{animation-name:labIn}",
        ".sorotIn{animation-name:sorotIn}",
        ".footIn{animation-name:footIn}",
        *[f".bar{i}{{animation-name:bar{i}}}" for i in range(5)],
        *[f".dot{j}{{animation-name:dot{j}}}" for j in range(9)],
        *[f".row{k}{{animation-name:row{k}}}" for k in range(5)],
        "@media (prefers-reduced-motion: reduce){*{animation:none !important;}}",
    ]
    gaya = "<style>\n" + "\n".join(css + aturan) + "\n</style>"

    bagian = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
              f'height="{H}" role="img" aria-label="Rerata macro F1 per skenario beserta '
              f'sebaran 45 run">',
              gaya,
              f'<rect width="{W}" height="{H}" fill="{BG}"/>',
              f'<g class="anim judulIn">'
              f'<text x="{W / 2}" y="64" text-anchor="middle" font-family="{FONT}" '
              f'font-size="36" font-weight="700" fill="{FG}">Macro F1 pada data uji</text>'
              f'<text x="{W / 2}" y="102" text-anchor="middle" font-family="{FONT}" '
              f'font-size="20" fill="{DIM}">'
              f'45 run · 5 skenario × 9 seed · batang = rerata, titik = tiap run</text></g>']

    # sumbu + kisi
    sumbu = ['<g class="anim axisIn">']
    for v in (0.55, 0.58, 0.61, 0.64, 0.67, 0.70):
        sumbu.append(f'<line x1="{KIRI - 12}" y1="{y_dari(v):.1f}" x2="{KANAN}" y2="{y_dari(v):.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        sumbu.append(f'<text x="{KIRI - 22}" y="{y_dari(v) + 6:.1f}" text-anchor="end" '
                     f'font-family="{MONO}" font-size="17" fill="{DIM}">{v:.2f}</text>')
    sumbu.append(f'<line x1="{KIRI}" y1="{BAWAH + 2}" x2="{KANAN}" y2="{BAWAH + 2}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
    sumbu.append("</g>")
    bagian += sumbu

    ringkasan = {}
    for i, s in enumerate(urut):
        v = sorted(data[s])
        rerata, sd = statistics.mean(v), statistics.stdev(v)
        ringkasan[s] = (rerata, sd)
        cx = KIRI + slot * (i + 0.5)
        x0 = cx - lebar_bar / 2
        yt = y_dari(rerata)
        warna = AMBER if s == "S1" else (BIRU if s == "S5" else ABU)

        bagian.append(f'<rect class="anim bar bar{i}" x="{x0:.1f}" y="{yt:.1f}" '
                      f'width="{lebar_bar:.1f}" height="{BAWAH - yt:.1f}" rx="6" fill="{warna}"/>')

        ya, yb = y_dari(min(Y1, rerata + sd)), y_dari(max(Y0, rerata - sd))
        bagian.append(f'<g class="anim sdIn">'
                      f'<line x1="{cx:.1f}" y1="{ya:.1f}" x2="{cx:.1f}" y2="{yb:.1f}" '
                      f'stroke="{FG}" stroke-width="2"/>'
                      f'<line x1="{cx - 13:.1f}" y1="{ya:.1f}" x2="{cx + 13:.1f}" y2="{ya:.1f}" '
                      f'stroke="{FG}" stroke-width="2"/>'
                      f'<line x1="{cx - 13:.1f}" y1="{yb:.1f}" x2="{cx + 13:.1f}" y2="{yb:.1f}" '
                      f'stroke="{FG}" stroke-width="2"/></g>')

        for j, nilai in enumerate(v):
            gx = cx + (j - (len(v) - 1) / 2) * geser_titik
            bagian.append(f'<circle class="anim dot{j}" cx="{gx:.1f}" cy="{y_dari(nilai):.1f}" r="4.6" '
                          f'fill="{FG}" stroke="{BG}" stroke-width="1.2"/>')

        # label: di atas tutup simpangan baku, dijamin tidak menabrak
        y_lab = ya - 16
        assert y_lab > ATAS + 6, f"label {s} keluar dari area plot"
        bagian.append(f'<g class="anim labIn">'
                      f'<text x="{cx:.1f}" y="{y_lab:.1f}" text-anchor="middle" '
                      f'font-family="{MONO}" font-size="20" fill="{FG}">'
                      f'{f"{rerata:.4f}".replace(".", ",")}</text>'
                      f'<text x="{cx:.1f}" y="{SKEN_Y}" text-anchor="middle" '
                      f'font-family="{FONT}" font-size="22" font-weight="700" fill="{FG}">{s}</text>'
                      f'<text x="{cx:.1f}" y="{SD_Y}" text-anchor="middle" '
                      f'font-family="{MONO}" font-size="17" fill="{DIM}">'
                      f'± {f"{sd:.4f}".replace(".", ",")}</text></g>')

    # sorotan S1 (baseline) & S5 (usulan): cincin tipis, tanpa gerak
    for i, s in enumerate(urut):
        if s not in ("S1", "S5"):
            continue
        cx = KIRI + slot * (i + 0.5)
        warna = AMBER if s == "S1" else BIRU
        bagian.append(f'<rect class="sorot" x="{cx - lebar_bar / 2 - 5:.1f}" y="{ATAS + 4}" '
                      f'width="{lebar_bar + 10:.1f}" height="{BAWAH - ATAS - 8}" rx="10" '
                      f'fill="none" stroke="{warna}" stroke-opacity="0.55" stroke-width="2"/>')
        bagian.append(f'<text class="sorot" x="{cx:.1f}" y="{ATAS - 6}" text-anchor="middle" '
                      f'font-family="{FONT}" font-size="17" fill="{warna}">'
                      f'{"baseline" if s == "S1" else "usulan"}</text>')

    # baris peringkat: satu baris penuh di bawah chart, sel simetris
    baris = sorted(urut, key=lambda x: -statistics.mean(data[x]))
    sel = (KANAN - KIRI) / len(baris)
    bagian.append(f'<g class="anim rowHead">'
                  f'<line x1="{KIRI}" y1="{BARIS_Y - 24}" x2="{KANAN}" y2="{BARIS_Y - 24}" '
                  f'stroke="{GRID}" stroke-width="1"/>'
                  f'<text x="{W / 2}" y="{BARIS_Y - 38}" text-anchor="middle" '
                  f'font-family="{MONO}" font-size="16" fill="{DIM}">'
                  f'per\u00adangkat macro F1</text></g>'.replace("per\u00adangkat", "peringkat"))
    for k, s_ in enumerate(baris):
        m = statistics.mean(data[s_])
        cxk = KIRI + sel * (k + 0.5)
        warna = AMBER if s_ == "S1" else (BIRU if s_ == "S5" else FG)
        bagian.append(f'<g class="anim row{k}">'
                      f'<text x="{cxk:.1f}" y="{BARIS_Y}" text-anchor="middle" '
                      f'font-family="{MONO}" font-size="18" font-weight="700" fill="{warna}">'
                      f'{k + 1}. {s_}</text>'
                      f'<text x="{cxk:.1f}" y="{BARIS_Y + 26}" text-anchor="middle" '
                      f'font-family="{MONO}" font-size="18" fill="{DIM}">'
                      f'{f"{m:.4f}".replace(".", ",")}</text></g>')

    bagian.append(f'<g class="anim footIn">'
                  f'<text x="{W / 2}" y="{FOOTER_Y}" text-anchor="middle" '
                  f'font-family="{MONO}" font-size="16" fill="{DIM}">'
                  f'45 run · {jam:.1f} jam GPU · {epoch} epoch · '
                  f'angka dihitung dari hasil/results/</text></g>')
    bagian.append("</svg>\n")

    # --- penjaga tata letak ---
    assert KIRI == W - KANAN, "margin kiri dan kanan tidak simetris"
    assert geser_titik * 4 + 4.6 < (KANAN - KIRI) / len(urut) / 2, "titik melebar keluar kolom"
    assert SKEN_Y > BAWAH + 20 and SD_Y > SKEN_Y + 16, "label sumbu terlalu dekat dengan chart"
    assert BARIS_Y - 38 > SD_Y + 30, "judul baris peringkat terlalu dekat dengan label sumbu"
    assert FOOTER_Y > BARIS_Y + 26 + 30 and FOOTER_Y < H - 20, "catatan kaki bertabrakan"

    os.makedirs(os.path.dirname(KELUAR), exist_ok=True)
    with open(KELUAR, "w", encoding="utf-8") as fh:
        fh.write("\n".join(bagian))

    for s in urut:
        m, sd = ringkasan[s]
        print(f"{s}: n={len(data[s])} rerata {m:.4f} ± {sd:.4f}")
    print(f"{os.path.relpath(KELUAR, AKAR)}  {os.path.getsize(KELUAR) / 1024:.1f} KB  "
          f"({DURASI:.0f} s, 45 titik, 5 batang)")


if __name__ == "__main__":
    main()
