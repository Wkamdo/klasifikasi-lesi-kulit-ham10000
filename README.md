# Klasifikasi 7 Kelas Lesi Kulit — EfficientNetB4 pada HAM10000

Kode, split beku, dan 45 luaran run (5 skenario × 9 seed) dari skripsi klasifikasi
multi-kelas lesi kulit. Semua angka di bawah dapat dihitung ulang dari berkas di
repositori ini tanpa melatih ulang model.

## Isi repositori

| Folder | Isi |
|---|---|
| `kode/` | Notebook Colab 9 sel (SEL 0–8) + `skripsi_run.py` (worker) + `split_lesi.py` (pembuat split) |
| `split/` | `train.txt`, `val.txt`, `test.txt`, `split.json` — split beku level lesi (seed 42) |
| `sampel/` | 28 citra contoh (4 per kelas, semuanya dari testing set) + `MANIFEST.csv` |
| `hasil/` | 45 × `hasil.json` (metrik + label prediksi) dan `history.csv`; `hasil_statistik.json`; `auc_per_skenario.json` |
| `figur/` | Confusion matrix, kurva pelatihan, Grad-CAM, perbandingan literatur |
| `skrip/` | `verifikasi_metrik.py`, `ringkas_hasil.py`, `ambil_sampel.py` |

## Dataset (HAM10000)

10.015 citra dermoskopi 600 × 450 RGB dari **7.470 lesi**, tujuh kelas:

| nv | mel | bkl | bcc | akiec | vasc | df |
|---|---|---|---|---|---|---|
| 6.705 | 1.113 | 1.099 | 514 | 327 | 142 | 115 |

Rasio nv : df = 58 : 1, sehingga **macro F1** dipakai sebagai metrik utama.
Dataset tidak disertakan (kecuali 28 citra contoh) — unduh dari Harvard Dataverse (Tschandl dkk., 2018).

## Pembagian data

Level `lesion_id` (semua citra satu lesi masuk subset yang sama), stratified, seed 42, dibekukan.

| Subset | Lesi | Citra | % citra |
|---|---|---|---|
| Training | 5.973 | 8.018 | 80,06 |
| Validation | 743 | 983 | 9,82 |
| Testing | 754 | 1.014 | 10,12 |

Irisan antar subset = 0. `kode/split_lesi.py --seed 42` menghasilkan split yang identik isi dan urutan dengan folder `split/`.

## Konfigurasi pelatihan

- EfficientNetB4 pra-latih ImageNet, masukan 224 × 224, fine-tuning penuh
- Adam lr 1 × 10⁻⁴, dropout 0,5, batch 32, maks 50 epoch, EarlyStopping patience 10, ReduceLROnPlateau (0,5 / 5)
- Focal loss γ = 2,0; MixUp λ = 0,2 (6 kelas minoritas); class weight `clip(N_total/(K·N_c), 1 ; 20)`
- Praproses: resize INTER_AREA 224, CLAHE `clipLimit=2,0` `tileGridSize=(8,8)`, cache `uint8` skala 0–255 (normalisasi dilakukan di dalam model)
- Augmentasi + MixUp hanya pada training set
- Lingkungan: Google Colab, GPU T4, presisi campuran float16, TensorFlow 2.21.0, Keras 3.13.2

Skenario: S1 baseline · S2 +data (augmentasi & MixUp) · S3 +class weight · S4 +focal loss · S5 +keduanya (usulan).
Desain faktorial 2 × 2 dengan S2 sebagai acuan.

## Hasil testing (n = 9 seed, rata-rata ± simpangan baku)

| Skenario | Macro F1 | Accuracy | Macro F1 validasi | ROC-AUC |
|---|---|---|---|---|
| S1 | 0,6768 ± 0,0111 | 0,8233 ± 0,0110 | 0,6820 ± 0,0176 | 0,9553 |
| S2 | 0,6135 ± 0,0271 | 0,8134 ± 0,0099 | 0,6697 ± 0,0172 | 0,9556 |
| S3 | 0,6634 ± 0,0227 | 0,8140 ± 0,0088 | 0,6966 ± 0,0146 | 0,9565 |
| S4 | 0,6252 ± 0,0203 | 0,8211 ± 0,0055 | 0,6771 ± 0,0213 | 0,9574 |
| S5 | 0,6558 ± 0,0335 | 0,8133 ± 0,0113 | 0,6778 ± 0,0109 | 0,9582 ± 0,0022 |

Biaya komputasi: 84,0 jam GPU, 1.155 epoch dijalankan (25,7 per run).

Uji statistik: Friedman χ² = 19,9111 (df 4; p = 0,00052; p permutasi 10.000 = 0,00010).
Wilcoxon + Holm: S2 vs S1 (p = 0,0039) dan S4 vs S1 (p = 0,0039) signifikan menurun; S3 dan S5 tidak berbeda signifikan dari S1.
Efek faktorial: class weight (S3 − S2) p = 0,0039 signifikan; focal loss (S4 − S2) p = 0,25; interaksi p = 0,570.

Accuracy kelima skenario hanya bergerak 1,00 poin persen (81,33–82,33%) sementara macro F1 bergerak 6,34 poin
persen — testing set didominasi kelas nv (684 dari 1.014 citra), sehingga accuracy bukan dasar pembanding yang sah.

## Cara memakai

1. Unduh HAM10000 dari Harvard Dataverse (`HAM10000_metadata.csv` + folder citra). Notebook SEL 0 menyediakan jalur otomatis.
2. Buka `kode/SKRIPSI_pelatihan.ipynb` di Colab, runtime GPU T4.
3. Jalankan berurutan: SEL 0 (dataset) → SEL 1 (setup) → SEL 2 (praproses + cache, sekali saja) → SEL 3 (smoke test) → SEL 4 (45 run, bisa dilanjut) → SEL 5 (statistik) → SEL 6 (Grad-CAM) → SEL 7 (visualisasi).
4. Verifikasi angka tanpa melatih ulang — hanya pustaka standar Python:

```bash
python3 skrip/verifikasi_metrik.py   # hitung ulang macro F1 & accuracy dari label prediksi: 45/45 lulus
python3 skrip/ringkas_hasil.py       # reproduksi tabel agregat di atas
```

`skrip/verifikasi_metrik.py` membandingkan metrik hitungan sendiri dengan nilai tersimpan di
`hasil.json`; kalau ada satu angka yang tidak konsisten, skrip keluar dengan kode 1.

## Sampel citra

`sampel/` berisi 28 citra (4 per kelas) yang **semuanya berasal dari testing set**, agar pipeline
bisa langsung dicoba tanpa mengunduh dataset. Asal-usul tiap berkas ada di `sampel/MANIFEST.csv`,
sidik jari SHA-256 di `sampel/SHA256SUMS`. Citra sampel tetap milik HAM10000 dengan lisensi
**CC BY-NC 4.0** (atribusi wajib, non-komersial) — lisensi MIT di bawah hanya berlaku untuk kode.

## Lisensi dan catatan

Kode: MIT (lihat `LICENSE`). Versi paket inti: `requirements.txt`; arsip `pip freeze` utuh sesi
eksperimen: `arsip-pip-freeze-sesi-pelatihan.txt` (untuk arsip, bukan untuk instalasi lokal).

Penelitian ini memakai citra dermoskopi terkontrol, subjek mayoritas Eropa/Australia, dan jaminan
bebas kebocoran hanya pada level lesi. Keluarannya **bukan diagnosis medis**.
