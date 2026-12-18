<div align="center">

<img src="figur/animasi_hasil.svg" width="820" alt="Animasi hasil: batang rerata macro F1 per skenario, titik menandakan tiap run">


# Klasifikasi 7 Kelas Lesi Kulit

**EfficientNetB4 · HAM10000 · desain faktorial class weight × focal loss**

[![Lisensi](https://img.shields.io/badge/lisensi-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00.svg?logo=tensorflow&logoColor=white)](requirements.txt)
[![Run](https://img.shields.io/badge/run-45%2F45%20selesai-success.svg)](#hasil-testing-n--9-seed-rata-rata--simpangan-baku)
[![Verifikasi](https://img.shields.io/badge/verifikasi%20metrik-45%2F45%20lulus-brightgreen.svg)](#verifikasi-tanpa-melatih-ulang)
[![Dataset](https://img.shields.io/badge/dataset-HAM10000-informational.svg)](https://doi.org/10.7910/DVN/DBW86T)

<p>
<a href="#dataset"><b>Dataset</b></a> ·
<a href="#sampel-citra"><b>Sampel</b></a> ·
<a href="#hasil-testing-n--9-seed-rata-rata--simpangan-baku"><b>Hasil</b></a> ·
<a href="#uji-statistik"><b>Statistik</b></a> ·
<a href="#struktur-repositori"><b>Struktur</b></a> ·
<a href="#verifikasi-tanpa-melatih-ulang"><b>Verifikasi</b></a>
</p>

</div>

Kode, split beku, dan **45 luaran run** (5 skenario × 9 seed) dari skripsi klasifikasi
multi-kelas lesi kulit. Setiap angka di bawah dapat dihitung ulang dari berkas di
repositori ini **tanpa melatih ulang model** — prediksi mentah ikut disertakan.

> **Demo web & bobot model.** Aplikasi demo (Streamlit + Grad-CAM) ada di repositori terpisah
> `demo-lesi-kulit`. Bobot skenario usulan tersedia di Hugging Face Hub
> [`wkamdo/efficientnetb4-lesi-kulit-ham10000`](https://huggingface.co/wkamdo/efficientnetb4-lesi-kulit-ham10000)
> (lisensi `cc-by-nc-4.0`) — yang dipublikasikan hanya S5, bobot S1 hanya lokal.

> **Temuan utama.** Baseline S1 justru tertinggi pada macro F1 (0,6768 ± 0,0111),
> sementara skenario usulan S5 berada di peringkat ketiga (0,6558 ± 0,0335).
> Uji lanjut menunjukkan **class weight** berpengaruh signifikan (p = 0,0039),
> sedangkan **focal loss** murni tidak (p = 0,25) — hasil negatif yang dilaporkan apa adanya.

## Dataset

10.015 citra dermoskopi 600 × 450 RGB dari **7.470 lesi**, tujuh kelas:

| nv | mel | bkl | bcc | akiec | vasc | df |
|:--:|:--:|:--:|:--:|:-----:|:----:|:--:|
| 6.705 | 1.113 | 1.099 | 514 | 327 | 142 | 115 |

Rasio nv : df = 58 : 1, sehingga **macro F1** dipakai sebagai metrik utama, bukan accuracy.
Dataset tidak disertakan (kecuali 28 citra contoh) — sumber: Tschandl dkk. (2018), Harvard Dataverse.

## Pembagian data

Level `lesion_id` (seluruh citra satu lesi masuk subset yang sama), stratified, seed 42, dibekukan.

| Subset | Lesi | Citra | % citra |
|---|--:|--:|--:|
| Training | 5.973 | 8.018 | 80,06 |
| Validation | 743 | 983 | 9,82 |
| Testing | 754 | 1.014 | 10,12 |

Irisan antar subset = **0**. `kode/split_lesi.py --seed 42` menghasilkan split yang identik isi dan urutan dengan folder `split/`.

## Konfigurasi pelatihan

| | |
|---|---|
| Model | EfficientNetB4 pra-latih ImageNet, masukan 224 × 224, fine-tuning penuh |
| Optimasi | Adam lr 1 × 10⁻⁴, dropout 0,5, batch 32, maks 50 epoch |
| Callback | EarlyStopping patience 10 · ReduceLROnPlateau (factor 0,5 / patience 5) |
| Imbalance | class weight `clip(N/(K·N_c), 1 ; 20)` · focal loss γ = 2,0 · MixUp λ = 0,2 |
| Praproses | resize INTER_AREA 224 · CLAHE `clipLimit 2,0`, `tileSize 8×8` · cache `uint8` 0–255 |
| Lingkungan | Google Colab · GPU T4 · mixed precision float16 · TensorFlow 2.21.0 / Keras 3.13.2 |

Skenario: **S1** baseline · **S2** +data (augmentasi & MixUp) · **S3** +class weight · **S4** +focal loss · **S5** +keduanya (usulan).
Desain faktorial 2 × 2 dengan S2 sebagai acuan.

## Hasil testing (n = 9 seed, rata-rata ± simpangan baku)

| Skenario | Macro F1 | Accuracy | Macro F1 validasi | ROC-AUC |
|---|--:|--:|--:|--:|
| S1 · baseline | **0,6768 ± 0,0111** | 0,8233 ± 0,0110 | 0,6820 ± 0,0176 | 0,9553 |
| S2 · +data | 0,6135 ± 0,0271 | 0,8134 ± 0,0099 | 0,6697 ± 0,0172 | 0,9556 |
| S3 · +class weight | 0,6634 ± 0,0227 | 0,8140 ± 0,0088 | 0,6966 ± 0,0146 | 0,9565 |
| S4 · +focal loss | 0,6252 ± 0,0203 | 0,8211 ± 0,0055 | 0,6771 ± 0,0213 | 0,9574 |
| S5 · +keduanya | 0,6558 ± 0,0335 | 0,8133 ± 0,0113 | 0,6778 ± 0,0109 | **0,9582 ± 0,0022** |

Biaya komputasi **84,0 jam** GPU, **1.155 epoch** (25,7 per run dari maksimum 50).
Accuracy kelima skenario hanya bergerak 1,00 poin persen sementara macro F1 bergerak 6,34 poin
persen — testing set didominasi nv (684 dari 1.014 citra), jadi accuracy bukan dasar pembanding yang sah.

## Uji statistik

- **Friedman**: χ² = 19,9111 (df 4; p = 0,00052; p permutasi 10.000 = 0,00010)
- **Wilcoxon + Holm** vs S1: S2 (p = 0,0039) dan S4 (p = 0,0039) signifikan menurun · S3 (p = 0,129) dan S5 (p = 0,164) tidak signifikan
- **Efek faktorial**: class weight S3 − S2 (p = 0,0039, +0,0379) signifikan · focal loss S4 − S2 (p = 0,25) · interaksi (p = 0,570) tidak signifikan

## Struktur repositori

```
kode/      notebook Google Colab SEL 0-9 · skripsi_run.py (worker) · split_lesi.py (pembuat split)
           sel0_dataset.py (pengunduh dataset, logika sama dengan blok SEL 0 notebook)
split/     train.txt · val.txt · test.txt · split.json          (split beku level lesi)
sampel/    28 citra contoh (4 per kelas, dari testing set) + MANIFEST.csv + SHA256SUMS
hasil/     results/S1..S5/seed_*/hasil.json + history.csv · hasil_statistik.json · auc_per_skenario.json
figur/     animasi_hasil.svg (figur utama) · .gif/.mp4 (cadangan) · confusion matrix · kurva · Grad-CAM
skrip/     verifikasi_metrik.py · ringkas_hasil.py · ambil_sampel.py
```

## Cara pakai

1. Salin tiga berkas split dari folder `split/` ke `MyDrive/SKRIPSI_LESI_KULIT/split_seed42/`
   (`train.txt`, `val.txt`, `test.txt`; sha256-nya diperiksa di SEL 0).
2. Buka `kode/SKRIPSI_pelatihan.ipynb` di Google Colab, runtime GPU T4.
3. Jalankan SEL 0 → 9 berurutan. SEL 0 me-mount Drive, memverifikasi split, memulihkan hasil
   sesi sebelumnya, lalu — bila `dataset/` di Drive belum lengkap — mengunduh HAM10000 dari
   Harvard Dataverse (DOI 10.7910/DVN/DBW86T) dan mengonversi metadata `.tab` menjadi
   `HAM10000_metadata.csv`. SEL 1 setup & cek dataset, SEL 2 praproses + cache, SEL 3 smoke
   test, SEL 4 pelatihan 45 run, SEL 5–9 statistik, Grad-CAM, visualisasi, AUC, pengemasan.

## Verifikasi tanpa melatih ulang

Hanya butuh pustaka standar Python 3:

```bash
make test                            # menjalankan ketiga pemeriksaan di bawah sekaligus
python3 skrip/verifikasi_metrik.py   # hitung ulang macro F1 & accuracy dari label prediksi → 45/45 lulus
python3 skrip/ringkas_hasil.py       # reproduksi tabel agregat di atas
python3 skrip/verifikasi_angka_figur.py  # cek tiap angka di animasi == hitung ulang dari prediksi mentah
python3 skrip/verifikasi_piksel_figur.py # cek posisi setiap titik di GIF == nilai run-nya (piksel)
python3 skrip/verifikasi_svg.py       # cek angka, posisi titik, dan aturan gerak figur SVG
python3 skrip/buat_animasi.py        # membuat ulang figur/animasi_hasil.gif + .mp4 dari 45 berkas hasil.json
```

`verifikasi_metrik.py` menghitung sendiri metrik dari `y_true_test` / `y_pred_test`, lalu
membandingkan dengan nilai tersimpan di `hasil.json`. Bila ada satu angka tidak konsisten,
skrip keluar dengan kode 1 — jadi "45/45 lulus" bukan klaim kosong.

## Sampel citra

`sampel/` memuat 28 citra (4 per kelas) yang **semuanya dari testing set**, agar pipeline bisa
langsung dicoba tanpa mengunduh dataset penuh. Asal-usul tiap berkas ada di `sampel/MANIFEST.csv`,
sidik jari SHA-256 di `sampel/SHA256SUMS`. Ambil ulang persis berkas yang sama:
`python3 skrip/ambil_sampel.py --dataset /path/ke/HAM10000 --split split --out sampel`.

## Lisensi dan catatan

Kode berlisensi **MIT** ([LICENSE](LICENSE)); versi paket inti di `requirements.txt`.
Citra sampel tetap milik HAM10000 dengan lisensi **CC BY-NC 4.0** (atribusi wajib, non-komersial).

Penelitian ini memakai citra dermoskopi terkontrol, subjek mayoritas Eropa/Australia, dan jaminan
bebas kebocoran hanya pada level lesi. Keluarannya **bukan diagnosis medis**.
